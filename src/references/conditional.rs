//! Conditional references.
//!
//! A conditional slot records three identity-bearing handles:
//!
//! * `holder` — the object that owns the slot. The slot is eligible only while
//!   the holder is live;
//! * `key` — the designated key. The slot is eligible only while the key is
//!   live. The conditional never keeps the key (or the holder) alive itself;
//!   they are read-only conditions of the liveness fixed point;
//! * `value` — the payload the slot retains while both conditions hold. The
//!   slot acts as a conditional strong edge to the value.
//!
//! Collection evaluates all slots to a least fixed point: activating a slot
//! marks its value, and strong edges out of that value can make later slots
//! eligible within the same collection round. A cluster with no external seed
//! therefore never activates and is reclaimed.
//!
//! When a sweep retires any participant of an active slot, the slot is
//! invalidated: its value observation becomes `None` and a
//! [`ConditionalEvent`] is published. Handles carry a reuse stamp, so a slot
//! can never reactivate through a reused object slot unless the host
//! explicitly rebinds it with a fresh handle.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use crate::{Error, Handle, Result, Runtime};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConditionalId(u64);

impl ConditionalId {
    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for ConditionalId {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, out)
    }
}

/// Aliases for call sites that think of the identity as a reference or slot.
pub type Conditional = ConditionalId;
pub type ConditionalHandle = ConditionalId;
pub type ConditionalRef = ConditionalId;
pub type ConditionalReference = ConditionalId;
pub type ConditionalSlot = ConditionalId;
pub type ConditionalRefId = ConditionalId;
pub type ConditionalSlotId = ConditionalId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConditionalInfo {
    pub id: ConditionalId,
    pub holder: Handle,
    pub key: Handle,
    /// `Some(value)` while the slot is valid; `None` after sweep invalidated
    /// the slot because one of its participants was retired.
    pub value: Option<Handle>,
}

/// Vocabulary aliases for the observed slot state.
pub type ConditionalRefInfo = ConditionalInfo;
pub type ConditionalSlotInfo = ConditionalInfo;

/// A conditional slot invalidated by a collection. The event records the
/// former triple so observers can reconcile history and the independent
/// snapshot audit can reproduce the transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConditionalEvent {
    pub id: ConditionalId,
    pub collection: u64,
    pub holder: Handle,
    pub key: Handle,
    pub value: Handle,
}

impl ConditionalEvent {
    pub fn former_value(self) -> Handle {
        self.value
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ConditionalEntry {
    pub holder: Handle,
    pub key: Handle,
    pub value: Option<Handle>,
}

impl ConditionalEntry {
    fn info(&self, id: ConditionalId) -> ConditionalInfo {
        ConditionalInfo { id, holder: self.holder, key: self.key, value: self.value }
    }
}

/// Registry of conditional slots. The holder/key inverse indexes mirror the
/// entries for consistency validation and stamp-safe lookup; collection
/// evaluates slots in identity order to the liveness fixed point.
#[derive(Clone, Default)]
pub(crate) struct ConditionalTable {
    entries: BTreeMap<ConditionalId, ConditionalEntry>,
    by_holder: BTreeMap<Handle, BTreeSet<ConditionalId>>,
    by_key: BTreeMap<Handle, BTreeSet<ConditionalId>>,
    pending: VecDeque<ConditionalEvent>,
    next: u64,
}

impl ConditionalTable {
    fn next_id(&mut self) -> Result<ConditionalId> {
        self.next = self.next.checked_add(1).ok_or(Error::IdExhausted("conditional reference"))?;
        Ok(ConditionalId(self.next))
    }

    pub(crate) fn register(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        let id = self.next_id()?;
        self.entries.insert(id, ConditionalEntry { holder, key, value: Some(value) });
        self.by_holder.entry(holder).or_default().insert(id);
        self.by_key.entry(key).or_default().insert(id);
        Ok(id)
    }

    pub(crate) fn info(&self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.entries
            .get(&id)
            .map(|entry| entry.info(id))
            .ok_or(Error::UnknownConditional(id))
    }

    pub(crate) fn entry(&self, id: ConditionalId) -> Option<&ConditionalEntry> {
        self.entries.get(&id)
    }

    pub(crate) fn active_ids(&self) -> impl Iterator<Item = ConditionalId> + '_ {
        self.entries.iter().filter_map(|(&id, entry)| entry.value.map(|_| id))
    }

    fn unindex(&mut self, id: ConditionalId, entry: &ConditionalEntry) {
        if let Some(ids) = self.by_holder.get_mut(&entry.holder) {
            ids.remove(&id);
            if ids.is_empty() {
                self.by_holder.remove(&entry.holder);
            }
        }
        if let Some(ids) = self.by_key.get_mut(&entry.key) {
            ids.remove(&id);
            if ids.is_empty() {
                self.by_key.remove(&entry.key);
            }
        }
    }

    /// Replace the whole triple. An explicit rebind reactivates a slot that a
    /// previous sweep invalidated; every new handle has already been validated
    /// against the current arena by the runtime.
    pub(crate) fn replace(
        &mut self,
        id: ConditionalId,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalInfo> {
        let previous = self.entries.get(&id).ok_or(Error::UnknownConditional(id))?;
        let previous_info = previous.info(id);
        let previous_entry = previous.clone();
        self.unindex(id, &previous_entry);
        let entry = ConditionalEntry { holder, key, value: Some(value) };
        self.entries.insert(id, entry.clone());
        self.by_holder.entry(holder).or_default().insert(id);
        self.by_key.entry(key).or_default().insert(id);
        Ok(previous_info)
    }

    pub(crate) fn remove(&mut self, id: ConditionalId) -> Result<ConditionalInfo> {
        let entry = self.entries.remove(&id).ok_or(Error::UnknownConditional(id))?;
        self.unindex(id, &entry);
        Ok(entry.info(id))
    }

    /// Invalidate every active slot touching a retired handle. Iteration is in
    /// identity order so published events are deterministic.
    pub(crate) fn clear_retired(
        &mut self,
        retired: &BTreeSet<Handle>,
        collection: u64,
    ) -> Vec<ConditionalEvent> {
        let ids: Vec<ConditionalId> = self.entries.keys().copied().collect();
        let mut cleared = Vec::new();
        for id in ids {
            let Some(entry) = self.entries.get(&id) else { continue };
            let Some(value) = entry.value else { continue };
            let lost = retired.contains(&entry.holder)
                || retired.contains(&entry.key)
                || retired.contains(&value);
            if !lost {
                continue;
            }
            let event = ConditionalEvent {
                id,
                collection,
                holder: entry.holder,
                key: entry.key,
                value,
            };
            cleared.push(event);
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.value = None;
            }
            self.pending.push_back(event);
        }
        cleared.sort_unstable_by_key(|event| event.id);
        cleared
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = ConditionalInfo> + '_ {
        self.entries.iter().map(|(&id, entry)| entry.info(id))
    }

    pub(crate) fn events(&self) -> impl Iterator<Item = ConditionalEvent> + '_ {
        self.pending.iter().copied()
    }

    pub(crate) fn drain(&mut self, limit: usize) -> Vec<ConditionalEvent> {
        let count = limit.min(self.pending.len());
        self.pending.drain(..count).collect()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let mut expected_holder: BTreeMap<Handle, BTreeSet<ConditionalId>> = BTreeMap::new();
        let mut expected_key: BTreeMap<Handle, BTreeSet<ConditionalId>> = BTreeMap::new();
        for (&id, entry) in &self.entries {
            expected_holder.entry(entry.holder).or_default().insert(id);
            expected_key.entry(entry.key).or_default().insert(id);
        }
        if expected_holder != self.by_holder || expected_key != self.by_key {
            return Err(Error::Invariant(
                "conditional inverse indexes differ from registered slots".into(),
            ));
        }
        Ok(())
    }
}

impl Runtime {
    /// Install a conditional slot retaining `value` while both `holder` and
    /// `key` are live. None of the three handles may be stale.
    pub fn register_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.arena.get(holder)?;
        self.arena.get(key)?;
        self.arena.get(value)?;
        let revision = self.next_revision()?;
        let id = self.conditionals.register(holder, key, value)?;
        self.revision = revision;
        Ok(id)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn add_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn create_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn new_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn install_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`], using reference vocabulary.
    pub fn conditional_ref(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn register_conditional_ref(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn add_conditional_ref(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn define_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::register_conditional`].
    pub fn bind_conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Observe a conditional slot's current triple and validity state.
    pub fn conditional_info(&self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.conditionals.info(id)
    }

    /// Concise constructor for a conditional slot retaining `value` while
    /// `holder` and `key` are both live. Alias of
    /// [`Runtime::register_conditional`].
    pub fn conditional(
        &mut self,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalId> {
        self.register_conditional(holder, key, value)
    }

    /// Alias of [`Runtime::conditional_info`].
    pub fn get_conditional(&self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.conditional_info(id)
    }

    /// Alias of [`Runtime::conditional_info`].
    pub fn conditional_entry(&self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.conditional_info(id)
    }

    /// All registered conditional slots in identity order, including slots a
    /// sweep invalidated (their `value` is `None`).
    pub fn conditional_entries(&self) -> impl Iterator<Item = ConditionalInfo> + '_ {
        self.conditionals.entries()
    }

    /// Alias of [`Runtime::conditional_entries`].
    pub fn conditionals(&self) -> impl Iterator<Item = ConditionalInfo> + '_ {
        self.conditional_entries()
    }

    /// Alias of [`Runtime::conditional_entries`].
    pub fn list_conditionals(&self) -> impl Iterator<Item = ConditionalInfo> + '_ {
        self.conditional_entries()
    }

    /// The value currently bound to an active slot; `None` for an invalidated
    /// or unknown... unknown ids are an error.
    pub fn conditional_value(&self, id: ConditionalId) -> Result<Option<Handle>> {
        Ok(self.conditionals.info(id)?.value)
    }

    /// Reference-vocabulary alias for [`Runtime::conditional_value`].
    pub fn conditional_target(&self, id: ConditionalId) -> Result<Option<Handle>> {
        self.conditional_value(id)
    }

    /// Whether the slot is still active (its value has not been invalidated).
    pub fn conditional_active(&self, id: ConditionalId) -> Result<bool> {
        Ok(self.conditionals.info(id)?.value.is_some())
    }

    /// Rebind every role of a conditional slot. Used to reactivate a slot
    /// that a collection invalidated; the new handles must all be current.
    /// Returns the previous observation.
    pub fn retarget_conditional(
        &mut self,
        id: ConditionalId,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalInfo> {
        self.arena.get(holder)?;
        self.arena.get(key)?;
        self.arena.get(value)?;
        let revision = self.next_revision()?;
        let previous = self.conditionals.replace(id, holder, key, value)?;
        self.revision = revision;
        Ok(previous)
    }

    /// Alias of [`Runtime::retarget_conditional`].
    pub fn replace_conditional(
        &mut self,
        id: ConditionalId,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalInfo> {
        self.retarget_conditional(id, holder, key, value)
    }

    /// Alias of [`Runtime::retarget_conditional`].
    pub fn set_conditional(
        &mut self,
        id: ConditionalId,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalInfo> {
        self.retarget_conditional(id, holder, key, value)
    }

    /// Alias of [`Runtime::retarget_conditional`].
    pub fn update_conditional(
        &mut self,
        id: ConditionalId,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalInfo> {
        self.retarget_conditional(id, holder, key, value)
    }

    /// Alias of [`Runtime::retarget_conditional`].
    pub fn rebind_conditional(
        &mut self,
        id: ConditionalId,
        holder: Handle,
        key: Handle,
        value: Handle,
    ) -> Result<ConditionalInfo> {
        self.retarget_conditional(id, holder, key, value)
    }

    /// Remove a conditional slot entirely. Historical events remain queued.
    pub fn remove_conditional(&mut self, id: ConditionalId) -> Result<ConditionalInfo> {
        let revision = self.next_revision()?;
        let removed = self.conditionals.remove(id)?;
        self.revision = revision;
        Ok(removed)
    }

    /// Alias of [`Runtime::remove_conditional`].
    pub fn delete_conditional(&mut self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.remove_conditional(id)
    }

    /// Alias of [`Runtime::remove_conditional`].
    pub fn unregister_conditional(&mut self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.remove_conditional(id)
    }

    /// Alias of [`Runtime::remove_conditional`].
    pub fn drop_conditional(&mut self, id: ConditionalId) -> Result<ConditionalInfo> {
        self.remove_conditional(id)
    }

    /// Conditional invalidation events not yet drained by the host.
    pub fn pending_conditional_events(&self) -> impl Iterator<Item = ConditionalEvent> + '_ {
        self.conditionals.events()
    }

    /// Alias of [`Runtime::pending_conditional_events`].
    pub fn conditional_events(&self) -> impl Iterator<Item = ConditionalEvent> + '_ {
        self.pending_conditional_events()
    }

    pub fn drain_conditional_events(&mut self, limit: usize) -> Result<Vec<ConditionalEvent>> {
        if limit == 0 || self.conditionals.events().next().is_none() {
            return Ok(Vec::new());
        }
        let revision = self.next_revision()?;
        let events = self.conditionals.drain(limit);
        self.revision = revision;
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Allocation, Config};

    fn heap() -> Runtime {
        Runtime::new(Config { capacity: 256, promotion_age: 2, max_edge_slots: 16 }).unwrap()
    }

    fn object(h: &mut Runtime, bytes: &[u8], slots: usize) -> Handle {
        h.allocate(Allocation::new(bytes, slots)).unwrap()
    }

    #[test]
    fn registration_validates_all_handles_and_reports_identity() {
        let mut h = heap();
        let holder = object(&mut h, b"H", 0);
        let key = object(&mut h, b"K", 0);
        let value = object(&mut h, b"V", 0);
        let id = h.register_conditional(holder, key, value).unwrap();
        let info = h.conditional_info(id).unwrap();
        assert_eq!(info, ConditionalInfo { id, holder, key, value: Some(value) });
        assert!(h.conditional_active(id).unwrap());
        assert_eq!(h.conditional_value(id).unwrap(), Some(value));
        assert_eq!(h.conditional_entries().count(), 1);
        assert!(h.conditional_info(ConditionalId(id.value() + 1)).is_err());
        h.verify().unwrap();
    }
}
