pub mod feed;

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
    /// Why the slot is currently empty. `None` means the observer is live and
    /// points at [`WeakInfo::target`].
    pub clear_reason: Option<WeakClearReason>,
}

/// Why a weak slot was cleared. The weak list uses this to separate
/// finalization-driven clearing from ordinary retirement and manual release.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum WeakClearReason {
    /// The exact target was retired by a collection without a finalizer
    /// resurrecting it.
    Retired,
    /// Cleared while a registered one-shot finalizer was observing, before the
    /// finalizer ran. Even if the finalizer re-roots the target, the slot
    /// stays empty and the clear event is published exactly once.
    Finalized,
    /// The host explicitly detached the observer by re-targeting it to `None`.
    Manual,
}

impl WeakClearReason {
    pub fn as_wire(self) -> &'static str {
        match self {
            Self::Retired => "retired",
            Self::Finalized => "finalized",
            Self::Manual => "manual",
        }
    }

    pub fn from_wire(token: &str) -> Option<Self> {
        match token {
            "retired" => Some(Self::Retired),
            "finalized" => Some(Self::Finalized),
            "manual" => Some(Self::Manual),
            _ => None,
        }
    }
}

impl fmt::Display for WeakClearReason {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.as_wire())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeakEvent {
    pub id: WeakId,
    pub former_target: Handle,
    pub collection: u64,
    /// Cause of this clear. Collection events never carry [`WeakClearReason::Manual`];
    /// manual detachment updates the weak list but emits no event.
    pub reason: WeakClearReason,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WeakBinding {
    pub target: Option<Handle>,
    pub reason: Option<WeakClearReason>,
}

/// Observers remain registered after clearing. The inverse index lets
/// collection find observers from the exact set of retired handles.
#[derive(Clone, Default)]
pub(crate) struct WeakTable {
    entries: BTreeMap<WeakId, WeakBinding>,
    by_target: BTreeMap<Handle, BTreeSet<WeakId>>,
    pending: VecDeque<WeakEvent>,
    next: u64,
}

impl WeakTable {
    fn register(&mut self, target: Handle) -> Result<WeakId> {
        self.next = self.next.checked_add(1).ok_or(Error::IdExhausted("weak reference"))?;
        let id = WeakId(self.next);
        self.entries.insert(id, WeakBinding { target: Some(target), reason: None });
        self.by_target.entry(target).or_default().insert(id);
        Ok(id)
    }

    pub(crate) fn target(&self, id: WeakId) -> Result<Option<Handle>> {
        self.entries.get(&id).map(|binding| binding.target).ok_or(Error::UnknownWeak(id))
    }

    pub(crate) fn clear_reason(&self, id: WeakId) -> Option<WeakClearReason> {
        self.entries.get(&id).and_then(|binding| binding.reason)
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
            // Explicitly re-targeting to no target is a manual release; binding
            // to a live handle clears any previous clear reason and shows the
            // new target again.
            let reason = match next {
                None => Some(WeakClearReason::Manual),
                Some(_) => None,
            };
            self.entries.insert(id, WeakBinding { target: next, reason });
        }
        Ok(previous)
    }

    fn remove(&mut self, id: WeakId) -> Result<Option<Handle>> {
        let binding = self.entries.remove(&id).ok_or(Error::UnknownWeak(id))?;
        if let Some(target) = binding.target {
            self.unlink(id, target);
        }
        Ok(binding.target)
    }

    /// Clear every observer bound to a handle in `targets`, tagging each clear
    /// with the reason supplied by the caller (finalization versus ordinary
    /// retirement). Events are sorted by weak identity and appended to the
    /// pending queue in that order so the event history stays ordered within a
    /// collection.
    pub(crate) fn clear_targets(
        &mut self,
        targets: &BTreeSet<Handle>,
        collection: u64,
        reason_for: impl Fn(&Handle) -> WeakClearReason,
    ) -> Vec<WeakEvent> {
        let mut cleared = Vec::new();
        for &target in targets {
            if let Some(ids) = self.by_target.remove(&target) {
                let reason = reason_for(&target);
                for id in ids {
                    self.entries.insert(id, WeakBinding { target: None, reason: Some(reason) });
                    cleared.push(WeakEvent { id, former_target: target, collection, reason });
                }
            }
        }
        cleared.sort_unstable_by_key(|event| event.id);
        self.pending.extend(cleared.iter().copied());
        cleared
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = WeakInfo> + '_ {
        self.entries.iter().map(|(&id, binding)| WeakInfo {
            id,
            target: binding.target,
            clear_reason: binding.reason,
        })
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
        for (&id, binding) in &self.entries {
            if let Some(target) = binding.target {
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

