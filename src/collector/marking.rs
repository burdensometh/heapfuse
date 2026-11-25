use std::collections::{BTreeSet, VecDeque};

use crate::{
    barrier::RememberedSet,
    heap::Arena,
    roots::RootTable,
    Generation, Handle, Result,
};

use super::CollectionKind;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MarkWork {
    pub roots_examined: usize,
    pub remembered_sources_examined: usize,
    pub remembered_slots_examined: usize,
    pub marked_objects: usize,
    pub traced_slots: usize,
    pub peak_pending: usize,
}

pub(super) struct MarkResult {
    pub handles: BTreeSet<Handle>,
    pub work: MarkWork,
}

struct Marker<'a> {
    arena: &'a Arena,
    kind: CollectionKind,
    seen: BTreeSet<Handle>,
    pending: VecDeque<Handle>,
    work: MarkWork,
}

impl<'a> Marker<'a> {
    fn new(arena: &'a Arena, kind: CollectionKind) -> Self {
        Self {
            arena,
            kind,
            seen: BTreeSet::new(),
            pending: VecDeque::new(),
            work: MarkWork::default(),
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

    fn finish(mut self) -> Result<MarkResult> {
        while let Some(handle) = self.pending.pop_front() {
            let object = self.arena.get(handle)?;
            self.work.traced_slots += object.edges.len();
            for &target in object.edges.iter().flatten() {
                self.discover(target)?;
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
    kind: CollectionKind,
) -> Result<MarkResult> {
    let mut marker = Marker::new(arena, kind);
    marker.seed_roots(roots)?;
    if kind == CollectionKind::Young {
        marker.seed_remembered(remembered)?;
    }
    marker.finish()
}

