mod controller;
mod marking;
mod policy;

use std::collections::BTreeSet;

use crate::{
    heap::Arena,
    Error, Generation, Handle, Location, Result, Runtime, SpaceStats, WeakEvent,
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
    pub promoted: Vec<Handle>,
    pub weak_cleared: Vec<WeakEvent>,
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

    /// A safepoint owns a transaction over arena, remembered edges, and weak
    /// events. Build all next-state components before replacing live state.
    pub fn collect(&mut self, options: CollectionOptions) -> Result<CollectionReport> {
        let revision = self.next_revision()?;
        let collection = self.collection.checked_add(1).ok_or(Error::IdExhausted("collection"))?;
        let before = self.arena.stats();
        let mut mark = marking::trace(
            &self.arena,
            &self.roots,
            &self.remembered,
            options.kind,
            &mut self.slot_meter,
        )?;
        options.checkpoint(FaultPoint::AfterMark)?;

        let retired: BTreeSet<_> = self.arena.objects().filter_map(|object| {
            let collects_object = options.kind == CollectionKind::Full || object.generation == Generation::Young;
            (collects_object && !mark.handles.contains(&object.handle)).then_some(object.handle)
        }).collect();

        let mut arena = self.arena.clone();
        for &handle in &retired {
            arena.retire(handle)?;
        }
        options.checkpoint(FaultPoint::AfterRetirement)?;
        let promoted = age_young(&mut arena, &mark.handles, self.config.promotion_age)?;
        let relocation = if options.compact {
            let before = arena.stats();
            let plan = MovePlan::packed(self.id, self.revision, &arena, &self.roots.fixed())?;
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

        // Advance the sparse index from the previous one plus this round's
        // retirement/promotion transitions. Only newly promoted sources are
        // scanned wholesale; the pre-collection index is cloned and the new
        // one is published only together with the arena and weak table.
        let (remembered, promotion_slot_reads) = self.remembered.clone().reconcile_after_collection(
            &arena,
            &retired,
            &promoted,
            &mut self.slot_meter,
        )?;
        mark.work.remembered_slots_examined += promotion_slot_reads;
        let mut weak = self.weak.clone();
        let weak_cleared = weak.clear_retired(&retired, collection);
        options.checkpoint(FaultPoint::BeforePublish)?;

        let report = CollectionReport {
            kind: options.kind,
            collection,
            from_revision: self.revision,
            to_revision: revision,
            before,
            after: arena.stats(),
            traced: mark.handles.into_iter().collect(),
            retired: retired.into_iter().collect(),
            promoted,
            weak_cleared,
            relocation,
            mark_work: mark.work,
        };
        self.arena = arena;
        self.remembered = remembered;
        self.weak = weak;
        self.revision = revision;
        self.collection = collection;
        Ok(report)
    }
}

