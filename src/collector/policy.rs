use crate::{Allocation, Error, Handle, Result, Runtime, SpaceStats};

use super::{CollectionOptions, CollectionReport};

/// Explicit allocation recovery policy. A normal allocation never triggers
/// collection. The host opts into this path at a safepoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollectionPolicy {
    pub young_trigger_bytes: usize,
    pub compact_on_fragmentation: bool,
    pub allow_full: bool,
}

impl Default for CollectionPolicy {
    fn default() -> Self {
        Self {
            young_trigger_bytes: 4096,
            compact_on_fragmentation: true,
            allow_full: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PressureDecision {
    Young,
    Full,
    FullCompact,
    Exhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationPressure {
    pub size: usize,
    pub before: SpaceStats,
    pub young_attempted: bool,
    pub full_attempted: bool,
}

impl CollectionPolicy {
    pub fn decide(self, pressure: AllocationPressure) -> PressureDecision {
        if pressure.size > pressure.before.capacity {
            PressureDecision::Exhausted
        } else if !pressure.young_attempted
            && pressure.before.young_bytes != 0
            && pressure.before.young_bytes >= self.young_trigger_bytes
        {
            PressureDecision::Young
        } else if self.allow_full && !pressure.full_attempted {
            if self.compact_on_fragmentation {
                // Retiring old objects can produce enough total free bytes but
                // leave them separated by live objects.
                PressureDecision::FullCompact
            } else {
                PressureDecision::Full
            }
        } else {
            PressureDecision::Exhausted
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllocationOutcome {
    pub result: Result<Handle>,
    pub collections: Vec<CollectionReport>,
}

impl Runtime {
    /// Preserve receipts for every collection that committed, including when
    /// all retries still fail to fit the request.
    pub fn allocate_with_policy(
        &mut self,
        allocation: Allocation<'_>,
        policy: CollectionPolicy,
    ) -> AllocationOutcome {
        let mut collections = Vec::new();
        let mut young_attempted = false;
        let mut full_attempted = false;
        let result = loop {
            match self.allocate(allocation) {
                Ok(handle) => break Ok(handle),
                Err(error @ Error::OutOfSpace { .. }) => {
                    if allocation.bytes.len() > self.config.capacity {
                        break Err(error);
                    }
                    let pressure = AllocationPressure {
                        size: allocation.bytes.len(),
                        before: self.space(),
                        young_attempted,
                        full_attempted,
                    };
                    let options = match policy.decide(pressure) {
                        PressureDecision::Young => {
                            young_attempted = true;
                            CollectionOptions::young()
                        }
                        PressureDecision::Full => {
                            full_attempted = true;
                            CollectionOptions::full()
                        }
                        PressureDecision::FullCompact => {
                            full_attempted = true;
                            CollectionOptions::full().compact()
                        }
                        PressureDecision::Exhausted => break Err(error),
                    };
                    match self.collect(options) {
                        Ok(report) => collections.push(report),
                        Err(interrupted) => break Err(interrupted),
                    }
                }
                Err(error) => break Err(error),
            }
        };
        AllocationOutcome { result, collections }
    }
}

