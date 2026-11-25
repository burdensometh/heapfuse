use std::collections::VecDeque;

use crate::{Allocation, Error, Handle, Result, Runtime};

use super::{AllocationOutcome, CollectionKind, CollectionOptions, CollectionReport};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ControllerConfig {
    pub nursery_min: usize,
    pub nursery_max: usize,
    pub old_limit: usize,
    pub old_hysteresis: usize,
    pub low_survival_percent: u8,
    pub high_survival_percent: u8,
    pub max_young_cycles: usize,
    pub history_limit: usize,
    pub compact_full: bool,
}

impl ControllerConfig {
    pub fn for_capacity(capacity: usize) -> Self {
        Self {
            nursery_min: (capacity / 32).max(1),
            nursery_max: (capacity / 4).max(1),
            old_limit: capacity.saturating_sub(capacity / 4),
            old_hysteresis: capacity / 8,
            low_survival_percent: 20,
            high_survival_percent: 75,
            max_young_cycles: 8,
            history_limit: 32,
            compact_full: true,
        }
    }

    fn validate(self, capacity: usize) -> Result<Self> {
        if self.nursery_min == 0 || self.nursery_min > self.nursery_max || self.nursery_max > capacity {
            return Err(Error::InvalidConfig("controller nursery limits are invalid"));
        }
        if self.old_limit == 0 || self.old_limit > capacity || self.old_hysteresis >= self.old_limit {
            return Err(Error::InvalidConfig("controller old-space limits are invalid"));
        }
        if self.low_survival_percent >= self.high_survival_percent || self.high_survival_percent > 100 {
            return Err(Error::InvalidConfig("controller survival thresholds are invalid"));
        }
        if self.max_young_cycles == 0 {
            return Err(Error::InvalidConfig("controller young cycle limit must be positive"));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Trigger {
    Nursery,
    OldPressure,
    PromotionCadence,
    HostRequest,
    AllocationRetry,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Recommendation {
    pub kind: CollectionKind,
    pub trigger: Trigger,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CycleSample {
    pub collection: u64,
    pub trigger: Trigger,
    pub kind: CollectionKind,
    pub before_young: usize,
    pub survived_young: usize,
    pub after_old: usize,
    pub reclaimed: usize,
    pub promoted: usize,
    pub moved: usize,
    pub nursery_before: usize,
    pub nursery_after: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ControllerStats {
    pub nursery_target: usize,
    pub young_since_full: usize,
    pub old_pressure_armed: bool,
    pub young_cycles: u64,
    pub full_cycles: u64,
    pub reclaimed_bytes: u128,
    pub controlled_allocations: u64,
}

pub struct Controller {
    runtime: Runtime,
    config: ControllerConfig,
    stats: ControllerStats,
    recent: VecDeque<CycleSample>,
}

impl Controller {
    pub fn new(runtime: Runtime, config: ControllerConfig) -> Result<Self> {
        let config = config.validate(runtime.config().capacity)?;
        Ok(Self {
            runtime,
            config,
            stats: ControllerStats {
                nursery_target: config.nursery_min,
                young_since_full: 0,
                old_pressure_armed: true,
                young_cycles: 0,
                full_cycles: 0,
                reclaimed_bytes: 0,
                controlled_allocations: 0,
            },
            recent: VecDeque::new(),
        })
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Host mutations and roots go through the underlying runtime. Direct
    /// collections here bypass controller history and scheduling counters.
    pub fn runtime_mut(&mut self) -> &mut Runtime {
        &mut self.runtime
    }

    pub fn into_runtime(self) -> Runtime {
        self.runtime
    }

    pub fn stats(&self) -> ControllerStats {
        self.stats
    }

    pub fn history(&self) -> impl Iterator<Item = CycleSample> + '_ {
        self.recent.iter().copied()
    }

    pub fn set_config(&mut self, config: ControllerConfig) -> Result<()> {
        self.config = config.validate(self.runtime.config().capacity)?;
        self.stats.nursery_target = self.stats.nursery_target.clamp(config.nursery_min, config.nursery_max);
        self.stats.old_pressure_armed = true;
        while self.recent.len() > config.history_limit {
            self.recent.pop_front();
        }
        Ok(())
    }

    pub fn recommend(&self) -> Option<Recommendation> {
        let space = self.runtime.space();
        if self.stats.old_pressure_armed && space.old_bytes >= self.config.old_limit {
            return Some(Recommendation { kind: CollectionKind::Full, trigger: Trigger::OldPressure });
        }
        if self.stats.young_since_full >= self.config.max_young_cycles {
            return Some(Recommendation { kind: CollectionKind::Full, trigger: Trigger::PromotionCadence });
        }
        (space.young_bytes >= self.stats.nursery_target)
            .then_some(Recommendation { kind: CollectionKind::Young, trigger: Trigger::Nursery })
    }

    pub fn safepoint(&mut self) -> Result<Option<CollectionReport>> {
        let Some(recommendation) = self.recommend() else {
            return Ok(None);
        };
        self.run(recommendation.kind, recommendation.trigger).map(Some)
    }

    pub fn collect(&mut self, kind: CollectionKind) -> Result<CollectionReport> {
        self.run(kind, Trigger::HostRequest)
    }

    fn run(&mut self, kind: CollectionKind, trigger: Trigger) -> Result<CollectionReport> {
        let options = match kind {
            CollectionKind::Young => CollectionOptions::young(),
            CollectionKind::Full if self.config.compact_full => CollectionOptions::full().compact(),
            CollectionKind::Full => CollectionOptions::full(),
        };
        let report = self.runtime.collect(options)?;
        self.record(&report, trigger);
        Ok(report)
    }

    fn record(&mut self, report: &CollectionReport, trigger: Trigger) {
        let prior_target = self.stats.nursery_target;
        let promoted_bytes: usize = report.promoted.iter().map(|&handle| {
            self.runtime.object(handle).expect("promoted object survives").location.size
        }).sum();
        let survived_young = report.after.young_bytes + promoted_bytes;
        match report.kind {
            CollectionKind::Young => {
                self.stats.young_cycles += 1;
                self.stats.young_since_full = self.stats.young_since_full.saturating_add(1);
                self.adjust_nursery(report.before.young_bytes, survived_young);
            }
            CollectionKind::Full => {
                self.stats.full_cycles += 1;
                self.stats.young_since_full = 0;
                self.stats.old_pressure_armed = report.after.old_bytes < self.config.old_limit;
            }
        }
        if report.after.old_bytes <= self.config.old_limit - self.config.old_hysteresis
            && report.after.old_bytes < self.config.old_limit
        {
            self.stats.old_pressure_armed = true;
        }
        self.stats.reclaimed_bytes += report.reclaimed_bytes() as u128;
        if self.config.history_limit == 0 {
            return;
        }
        if self.recent.len() == self.config.history_limit {
            self.recent.pop_front();
        }
        self.recent.push_back(CycleSample {
            collection: report.collection,
            trigger,
            kind: report.kind,
            before_young: report.before.young_bytes,
            survived_young,
            after_old: report.after.old_bytes,
            reclaimed: report.reclaimed_bytes(),
            promoted: report.promoted.len(),
            moved: report.relocation.as_ref().map_or(0, |report| report.moved.len()),
            nursery_before: prior_target,
            nursery_after: self.stats.nursery_target,
        });
    }

    fn adjust_nursery(&mut self, before: usize, survived: usize) {
        if before == 0 {
            return;
        }
        let scaled = (survived as u128) * 100;
        let high = (before as u128) * (self.config.high_survival_percent as u128);
        let low = (before as u128) * (self.config.low_survival_percent as u128);
        if scaled >= high {
            // Avoid repeatedly scanning the same highly persistent nursery.
            self.stats.nursery_target = self.stats.nursery_target.saturating_mul(2).min(self.config.nursery_max);
        } else if scaled <= low {
            self.stats.nursery_target = (self.stats.nursery_target / 2).max(self.config.nursery_min);
        }
    }

    pub fn allocate(&mut self, allocation: Allocation<'_>) -> Result<Handle> {
        let handle = self.runtime.allocate(allocation)?;
        self.stats.controlled_allocations += 1;
        Ok(handle)
    }

    pub fn allocate_at_safepoint(&mut self, allocation: Allocation<'_>) -> AllocationOutcome {
        let mut collections = Vec::new();
        let result = self.retry(allocation, &mut collections);
        AllocationOutcome { result, collections }
    }

    fn retry(&mut self, allocation: Allocation<'_>, collections: &mut Vec<CollectionReport>) -> Result<Handle> {
        let first = match self.allocate(allocation) {
            Err(error @ Error::OutOfSpace { .. }) if allocation.bytes.len() <= self.runtime.config().capacity => error,
            other => return other,
        };
        let had_young = self.runtime.space().young_bytes != 0;
        if had_young && self.recommend().is_none_or(|rec| rec.kind == CollectionKind::Young) {
            collections.push(self.run(CollectionKind::Young, Trigger::AllocationRetry)?);
            match self.allocate(allocation) {
                Err(Error::OutOfSpace { .. }) => {}
                other => return other,
            }
        } else if self.runtime.space().allocated == 0 {
            return Err(first);
        }
        collections.push(self.run(CollectionKind::Full, Trigger::AllocationRetry)?);
        self.allocate(allocation)
    }
}

