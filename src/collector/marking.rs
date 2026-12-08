use std::collections::{BTreeSet, VecDeque};

use crate::{
    barrier::RememberedSet,
    heap::Arena,
    references::ConditionalTable,
    roots::RootTable,
    CollectionKind, ConditionalId, Generation, Handle, Result,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MarkWork {
    pub roots_examined: usize,
    pub remembered_sources_examined: usize,
    pub remembered_slots_examined: usize,
    pub marked_objects: usize,
    pub traced_slots: usize,
    pub peak_pending: usize,
    /// Number of conditional slot eligibility evaluations performed.
    pub conditional_evaluations: usize,
    /// Number of conditional slots that fired and added their value.
    pub conditional_fired: usize,
}

pub(super) struct MarkResult {
    pub handles: BTreeSet<Handle>,
    pub work: MarkWork,
}

struct Marker<'a> {
    arena: &'a Arena,
    kind: CollectionKind,
    conditionals: &'a ConditionalTable,
    seen: BTreeSet<Handle>,
    pending: VecDeque<Handle>,
    /// Conditional ids already activated in this collection.
    fired: BTreeSet<ConditionalId>,
    work: MarkWork,
}

impl<'a> Marker<'a> {
    fn new(arena: &'a Arena, kind: CollectionKind, conditionals: &'a ConditionalTable) -> Self {
        Self {
            arena,
            kind,
            conditionals,
            seen: BTreeSet::new(),
            pending: VecDeque::new(),
            fired: BTreeSet::new(),
            work: MarkWork::default(),
        }
    }

    /// Liveness predicate used by conditional conditions. In a young
    /// collection every old object is part of the collection set and is
    /// retained by definition; in a full collection only marked objects are
    /// live, so an old key is never alive merely because of its generation.
    fn condition_alive(&self, handle: Handle) -> bool {
        match self.arena.get(handle) {
            Ok(object) => match self.kind {
                CollectionKind::Full => self.seen.contains(&handle),
                CollectionKind::Young => {
                    object.generation == Generation::Old || self.seen.contains(&handle)
                }
            },
            Err(_) => false,
        }
    }

    fn discover(&mut self, handle: Handle) -> Result<()> {
        let object = self.arena.get(handle)?;
        if self.kind == CollectionKind::Young && object.generation == Generation::Old {
            return Ok(());
        }
        if self.seen.insert(handle) {
            self.pending.push_back(handle);
            self.work.peak_pending = self.work.peak_pending.max(self.pending.len());
        }
        Ok(())
    }

    fn seed_roots(&mut self, roots: &RootTable) -> Result<()> {
        for handle in roots.strong_targets() {
            self.work.roots_examined += 1;
            self.discover(handle)?;
        }
        Ok(())
    }

    fn seed_remembered(&mut self, remembered: &RememberedSet) -> Result<()> {
        for source in remembered.source_handles() {
            let object = self.arena.get(source)?;
            self.work.remembered_sources_examined += 1;
            self.work.remembered_slots_examined += object.edges.len();
            for &target in object.edges.iter().flatten() {
                self.discover(target)?;
            }
        }
        Ok(())
    }

    /// Trace the strong closure of the current marks, then evaluate every
    /// conditional against the current liveness approximation. Each pass that
    /// fires a slot adds a conditional edge to its value, whose strong edges
    /// are traced on the next pass; the loop reaches the least fixed point in
    /// this single collection round.
    fn finish(mut self) -> Result<MarkResult> {
        loop {
            while let Some(handle) = self.pending.pop_front() {
                let object = self.arena.get(handle)?;
                self.work.traced_slots += object.edges.len();
                for &target in object.edges.iter().flatten() {
                    self.discover(target)?;
                }
            }

            let mut fired_any = false;
            // Snapshot the identity order so firing a slot can mutate marker
            // state without holding a borrow of the conditional table.
            let ids: Vec<ConditionalId> = self.conditionals.active_ids().collect();
            for id in ids {
                let Some(entry) = self.conditionals.entry(id) else { continue };
                let Some(value) = entry.value else { continue };
                if self.fired.contains(&id) {
                    continue;
                }
                self.work.conditional_evaluations += 1;
                if self.condition_alive(entry.holder) && self.condition_alive(entry.key) {
                    self.fired.insert(id);
                    fired_any = true;
                    self.work.conditional_fired += 1;
                    // The conditional contributes exactly one edge: to value.
                    // It never propagates to holder or key.
                    self.discover(value)?;
                }
            }

            if !fired_any {
                break;
            }
        }
        self.work.marked_objects = self.seen.len();
        Ok(MarkResult { handles: self.seen, work: self.work })
    }
}

pub(super) fn trace(
    arena: &Arena,
    roots: &RootTable,
    remembered: &RememberedSet,
    conditionals: &ConditionalTable,
    kind: CollectionKind,
) -> Result<MarkResult> {
    let mut marker = Marker::new(arena, kind, conditionals);
    marker.seed_roots(roots)?;
    if kind == CollectionKind::Young {
        marker.seed_remembered(remembered)?;
    }
    marker.finish()
}
