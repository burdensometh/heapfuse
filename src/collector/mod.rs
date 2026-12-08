mod controller;
mod marking;
mod policy;

use std::collections::BTreeSet;

use crate::{
    barrier::RememberedSet,
    finalizer::FinalizationReport,
    heap::Arena,
    Error, Generation, Handle, Location, Result, Runtime, SpaceStats, WeakClearReason, WeakEvent,
};

pub use controller::{Controller, ControllerConfig, ControllerStats, CycleSample, Recommendation, Trigger};
pub use marking::MarkWork;
pub use policy::{AllocationOutcome, AllocationPressure, CollectionPolicy, PressureDecision};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CollectionKind {
    Young,
    Full,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FaultPoint {
    AfterMark,
    AfterRetirement,
    AfterLayout,
    BeforePublish,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollectionOptions {
    pub kind: CollectionKind,
    pub compact: bool,
    pub fault: Option<FaultPoint>,
}

impl CollectionOptions {
    pub fn young() -> Self {
        Self { kind: CollectionKind::Young, compact: false, fault: None }
    }

    pub fn full() -> Self {
        Self { kind: CollectionKind::Full, compact: false, fault: None }
    }

    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }

    pub fn interrupted_at(mut self, point: FaultPoint) -> Self {
        self.fault = Some(point);
        self
    }

    fn checkpoint(self, point: FaultPoint) -> Result<()> {
        if self.fault == Some(point) {
            return Err(Error::Injected(point));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Move {
    pub handle: Handle,
    pub before: Location,
    pub after: Location,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelocationReport {
    pub before: SpaceStats,
    pub after: SpaceStats,
    pub from_revision: u64,
    pub to_revision: u64,
    pub moved: Vec<Move>,
    pub copied_bytes: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MovePlan {
    heap_id: u64,
    revision: u64,
    placements: Vec<(Handle, Location)>,
    moves: Vec<Move>,
}

impl MovePlan {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn moves(&self) -> &[Move] {
        &self.moves
    }

    pub fn placements(&self) -> &[(Handle, Location)] {
        &self.placements
    }

    fn packed(heap_id: u64, revision: u64, arena: &Arena, fixed: &BTreeSet<Handle>) -> Result<Self> {
        let placements = arena.packed_locations(fixed)?;
        let mut moves = Vec::new();
        for &(handle, after) in &placements {
            let before = arena.get(handle)?.location;
            if before != after {
                moves.push(Move { handle, before, after });
            }
        }
        Ok(Self { heap_id, revision, placements, moves })
    }

    /// Current mover rewrites the complete live byte image when anything moves.
    fn copied_bytes(&self) -> usize {
        if self.moves.is_empty() {
            return 0;
        }
        self.placements.iter().map(|(_, location)| location.size).sum()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CollectionReport {
    pub kind: CollectionKind,
    pub collection: u64,
    pub from_revision: u64,
    pub to_revision: u64,
    pub before: SpaceStats,
    pub after: SpaceStats,
    pub traced: Vec<Handle>,
    pub retired: Vec<Handle>,
    /// Handles that were in the unreachable set but survived because a
    /// finalizer re-rooted them or re-rooted a strong predecessor.
    pub resurrected: Vec<Handle>,
    pub promoted: Vec<Handle>,
    pub weak_cleared: Vec<WeakEvent>,
    /// One entry per one-shot finalizer invoked in this round, in execution order.
    pub finalizations: Vec<FinalizationReport>,
    pub relocation: Option<RelocationReport>,
    pub mark_work: MarkWork,
}

impl CollectionReport {
    pub fn reclaimed_bytes(&self) -> usize {
        self.before.allocated - self.after.allocated
    }
}

fn age_young(arena: &mut Arena, marked: &BTreeSet<Handle>, threshold: u32) -> Result<Vec<Handle>> {
    let mut promoted = Vec::new();
    for &handle in marked {
        let object = arena.get_mut(handle)?;
        if object.generation == Generation::Young {
            object.age = object.age.checked_add(1).ok_or(Error::IdExhausted("object age"))?;
            if object.age == threshold {
                object.generation = Generation::Old;
                promoted.push(handle);
            }
        }
    }
    Ok(promoted)
}

impl Runtime {
    pub fn plan_compaction(&self) -> Result<MovePlan> {
        MovePlan::packed(self.id, self.revision, &self.arena, &self.roots.fixed())
    }

    pub fn apply_compaction(&mut self, plan: &MovePlan) -> Result<RelocationReport> {
        if plan.heap_id != self.id || plan.revision != self.revision {
            return Err(Error::StalePlan);
        }
        let before = self.arena.stats();
        let from_revision = self.revision;
        if !plan.moves.is_empty() {
            let revision = self.next_revision()?;
            self.arena.apply_layout(&plan.placements)?;
            self.revision = revision;
        }
        Ok(RelocationReport {
            before,
            after: self.arena.stats(),
            from_revision,
            to_revision: self.revision,
            moved: plan.moves.clone(),
            copied_bytes: plan.copied_bytes(),
        })
    }

    pub fn compact(&mut self) -> Result<RelocationReport> {
        let plan = self.plan_compaction()?;
        self.apply_compaction(&plan)
    }

    /// A safepoint owns a transaction over arena, roots, remembered edges,
    /// weak events, and one-shot finalizers. Build all next-state components
    /// before replacing live state. A finalizer error aborts before publication
    /// so every observable state component stays as it was.
    pub fn collect(&mut self, options: CollectionOptions) -> Result<CollectionReport> {
        let revision = self.next_revision()?;
        let collection = self.collection.checked_add(1).ok_or(Error::IdExhausted("collection"))?;
        let before = self.arena.stats();
        let mark = marking::trace(&self.arena, &self.roots, &self.remembered, options.kind)?;
        options.checkpoint(FaultPoint::AfterMark)?;

        let major = options.kind == CollectionKind::Full;
        let retiring: BTreeSet<_> = self.arena.objects().filter_map(|object| {
            let collects_object = major || object.generation == Generation::Young;
            (collects_object && !mark.handles.contains(&object.handle)).then_some(object.handle)
        }).collect();

        // One-shot finalizers are a major-collection mechanism. Due invocations
        // are ordered by target handle so rounds are deterministic.
        let due = if major { self.finalizers.due(&retiring) } else { Vec::new() };
        let due_handles: BTreeSet<Handle> = due.iter().map(|(_, handle)| *handle).collect();

        // Stage every mutable component; publication happens only after the
        // whole round succeeds.
        let mut arena = self.arena.clone();
        let mut roots = self.roots.clone();
        let mut weak = self.weak.clone();

        // Weak slots of retiring targets are cleared before any finalizer
        // observes the heap. Finalizable targets are tagged Finalized; the
        // rest keep the ordinary retirement cause.
        let weak_cleared = weak.clear_targets(&retiring, collection, |handle| {
            if due_handles.contains(handle) {
                WeakClearReason::Finalized
            } else {
                WeakClearReason::Retired
            }
        });

        let mut finalizations = Vec::new();
        if !due.is_empty() {
            finalizations = self.finalizers.run_due(&due, &arena, &weak, &mut roots)?;
        }

        // A finalizer may have staged fresh roots. Re-trace the staged heap from
        // the complete root table so a re-rooted target and its strong
        // successors are excluded from retirement.
        let live_after_finalizers = if finalizations.iter().any(|report| !report.roots.is_empty()) {
            marking::trace(&arena, &roots, &RememberedSet::default(), CollectionKind::Full)?
                .handles
        } else {
            mark.handles.clone()
        };
        let mut final_retired = retiring.clone();
        final_retired.retain(|handle| !live_after_finalizers.contains(handle));

        for &handle in &final_retired {
            arena.retire(handle)?;
        }
        options.checkpoint(FaultPoint::AfterRetirement)?;
        let promoted = age_young(&mut arena, &mark.handles, self.config.promotion_age)?;
        let relocation = if options.compact {
            let before = arena.stats();
            let plan = MovePlan::packed(self.id, self.revision, &arena, &roots.fixed())?;
            arena.apply_layout(&plan.placements)?;
            Some(RelocationReport {
                before,
                after: arena.stats(),
                from_revision: self.revision,
                to_revision: revision,
                copied_bytes: plan.copied_bytes(),
                moved: plan.moves,
            })
        } else {
            None
        };
        options.checkpoint(FaultPoint::AfterLayout)?;

        let remembered = RememberedSet::rebuild(&arena);
        options.checkpoint(FaultPoint::BeforePublish)?;

        let resurrected: Vec<Handle> = retiring.difference(&final_retired).copied().collect();
        let report = CollectionReport {
            kind: options.kind,
            collection,
            from_revision: self.revision,
            to_revision: revision,
            before,
            after: arena.stats(),
            traced: mark.handles.into_iter().collect(),
            retired: final_retired.iter().copied().collect(),
            resurrected,
            promoted,
            weak_cleared,
            finalizations,
            relocation,
            mark_work: mark.work,
        };

        // Commit the transaction. Ran finalizers are consumed (one-shot);
        // registrations whose targets a young sweep retired are dropped with
        // their objects.
        if !due.is_empty() {
            self.finalizers.consume(due.iter().map(|(id, _)| *id));
        } else if !major {
            self.finalizers.remove_targets(&final_retired);
        }
        self.arena = arena;
        self.roots = roots;
        self.remembered = remembered;
        self.weak = weak;
        self.revision = revision;
        self.collection = collection;
        Ok(report)
    }
}

