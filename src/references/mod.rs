pub mod conditional;
pub mod feed;

pub use conditional::{
    Conditional, ConditionalEvent, ConditionalHandle, ConditionalId, ConditionalInfo,
    ConditionalRefInfo, ConditionalReference, ConditionalRef, ConditionalRefId, ConditionalSlot,
    ConditionalSlotId, ConditionalSlotInfo,
};
pub(crate) use conditional::ConditionalTable;

use std::{collections::{BTreeMap, BTreeSet, VecDeque}, fmt};

use crate::{Error, Handle, Result, RootId, Runtime, ScopeId};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct WeakId(u64);

impl WeakId {
    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for WeakId {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, out)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeakInfo {
    pub id: WeakId,
    pub target: Option<Handle>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeakEvent {
    pub id: WeakId,
    pub former_target: Handle,
    pub collection: u64,
}

/// Observers remain registered after clearing. The inverse index lets
/// collection find observers from the exact set of retired handles.
#[derive(Clone, Default)]
pub(crate) struct WeakTable {
    entries: BTreeMap<WeakId, Option<Handle>>,
    by_target: BTreeMap<Handle, BTreeSet<WeakId>>,
    pending: VecDeque<WeakEvent>,
    next: u64,
}

impl WeakTable {
    fn register(&mut self, target: Handle) -> Result<WeakId> {
        self.next = self.next.checked_add(1).ok_or(Error::IdExhausted("weak reference"))?;
        let id = WeakId(self.next);
        self.entries.insert(id, Some(target));
        self.by_target.entry(target).or_default().insert(id);
        Ok(id)
    }

    fn target(&self, id: WeakId) -> Result<Option<Handle>> {
        self.entries.get(&id).copied().ok_or(Error::UnknownWeak(id))
    }

    fn unlink(&mut self, id: WeakId, target: Handle) {
        if let Some(ids) = self.by_target.get_mut(&target) {
            ids.remove(&id);
            if ids.is_empty() {
                self.by_target.remove(&target);
            }
        }
    }

    fn replace(&mut self, id: WeakId, next: Option<Handle>) -> Result<Option<Handle>> {
        let previous = self.target(id)?;
        if previous != next {
            if let Some(target) = previous {
                self.unlink(id, target);
            }
            if let Some(target) = next {
                self.by_target.entry(target).or_default().insert(id);
            }
            self.entries.insert(id, next);
        }
        Ok(previous)
    }

    fn remove(&mut self, id: WeakId) -> Result<Option<Handle>> {
        let previous = self.entries.remove(&id).ok_or(Error::UnknownWeak(id))?;
        if let Some(target) = previous {
            self.unlink(id, target);
        }
        Ok(previous)
    }

    pub(crate) fn clear_retired(
        &mut self,
        retired: &BTreeSet<Handle>,
        collection: u64,
    ) -> Vec<WeakEvent> {
        let mut cleared = Vec::new();
        for &target in retired {
            if let Some(ids) = self.by_target.remove(&target) {
                for id in ids {
                    self.entries.insert(id, None);
                    cleared.push(WeakEvent { id, former_target: target, collection });
                }
            }
        }
        cleared.sort_unstable_by_key(|event| event.id);
        self.pending.extend(cleared.iter().copied());
        cleared
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = WeakInfo> + '_ {
        self.entries.iter().map(|(&id, &target)| WeakInfo { id, target })
    }

    pub(crate) fn events(&self) -> impl Iterator<Item = WeakEvent> + '_ {
        self.pending.iter().copied()
    }

    fn drain(&mut self, limit: usize) -> Vec<WeakEvent> {
        let count = limit.min(self.pending.len());
        self.pending.drain(..count).collect()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let mut expected: BTreeMap<Handle, BTreeSet<WeakId>> = BTreeMap::new();
        for (&id, &target) in &self.entries {
            if let Some(target) = target {
                expected.entry(target).or_default().insert(id);
            }
        }
        if expected != self.by_target {
            return Err(Error::Invariant("weak inverse index differs from registered observers".into()));
        }
        Ok(())
    }
}

impl Runtime {
    pub fn downgrade(&mut self, target: Handle) -> Result<WeakId> {
        self.arena.get(target)?;
        let revision = self.next_revision()?;
        let id = self.weak.register(target)?;
        self.revision = revision;
        Ok(id)
    }

    pub fn weak_target(&self, weak: WeakId) -> Result<Option<Handle>> {
        let target = self.weak.target(weak)?;
        if let Some(handle) = target {
            self.arena.get(handle)?;
        }
        Ok(target)
    }

    pub fn retarget_weak(&mut self, weak: WeakId, target: Option<Handle>) -> Result<Option<Handle>> {
        if let Some(handle) = target {
            self.arena.get(handle)?;
        }
        let revision = self.next_revision()?;
        let previous = self.weak.replace(weak, target)?;
        self.revision = revision;
        Ok(previous)
    }

    /// Historical events remain consumable after removing an observer.
    pub fn remove_weak(&mut self, weak: WeakId) -> Result<Option<Handle>> {
        let revision = self.next_revision()?;
        let previous = self.weak.remove(weak)?;
        self.revision = revision;
        Ok(previous)
    }

    /// Install a root during the same exclusive operation that reads the weak slot.
    pub fn upgrade_weak(&mut self, weak: WeakId, scope: Option<ScopeId>) -> Result<Option<RootId>> {
        self.weak_target(weak)?.map(|handle| self.add_root(handle, scope)).transpose()
    }

    pub fn weak_entries(&self) -> impl Iterator<Item = WeakInfo> + '_ {
        self.weak.entries()
    }

    pub fn pending_weak_events(&self) -> impl Iterator<Item = WeakEvent> + '_ {
        self.weak.events()
    }

    pub fn drain_weak_events(&mut self, limit: usize) -> Result<Vec<WeakEvent>> {
        if limit == 0 || self.weak.events().next().is_none() {
            return Ok(Vec::new());
        }
        let revision = self.next_revision()?;
        let events = self.weak.drain(limit);
        self.revision = revision;
        Ok(events)
    }
}

