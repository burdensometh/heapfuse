use std::{collections::{BTreeMap, BTreeSet}, ops::Range};

use crate::{Generation, Handle, Location};

use super::{EventImage, ObjectImage, PinImage, RootImage, ScopeImage, Snapshot, WeakImage};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValueChange<T> {
    pub before: Option<T>,
    pub after: Option<T>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ByteChange {
    pub offset: usize,
    pub bytes: ValueChange<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EdgeChange {
    pub slot: usize,
    /// Outer option denotes slot presence, inner option denotes its target.
    pub before: Option<Option<Handle>>,
    pub after: Option<Option<Handle>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObjectChange {
    pub handle: Handle,
    pub location: ValueChange<Location>,
    pub generation: ValueChange<Generation>,
    pub age: ValueChange<u32>,
    pub bytes: Vec<ByteChange>,
    pub edges: Vec<EdgeChange>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotReuse {
    pub previous: Handle,
    pub current: Handle,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotDelta {
    pub revisions: (u64, u64),
    pub collections: (u64, u64),
    pub added: Vec<Handle>,
    pub absent: Vec<Handle>,
    pub slot_reuse: Vec<SlotReuse>,
    pub objects: Vec<ObjectChange>,
    pub roots: BTreeMap<u64, ValueChange<RootImage>>,
    pub scopes: BTreeMap<u64, ValueChange<ScopeImage>>,
    pub pins: BTreeMap<u64, ValueChange<PinImage>>,
    pub weak: BTreeMap<u64, ValueChange<WeakImage>>,
    pub events_added: Vec<EventImage>,
    pub events_absent: Vec<EventImage>,
    pub free_before: Vec<Range<usize>>,
    pub free_after: Vec<Range<usize>>,
}

impl SnapshotDelta {
    pub fn total_payload_offsets_changed(&self) -> usize {
        self.objects.iter().flat_map(|object| &object.bytes).map(|span| {
            span.bytes.before.as_ref().map_or(0, Vec::len)
                .max(span.bytes.after.as_ref().map_or(0, Vec::len))
        }).sum()
    }

    pub fn moved(&self) -> impl Iterator<Item = &ObjectChange> {
        self.objects.iter().filter(|object| object.location.before != object.location.after)
    }
}

fn changes<T: Clone + PartialEq>(
    before: &[T],
    after: &[T],
    id: impl Fn(&T) -> u64,
) -> BTreeMap<u64, ValueChange<T>> {
    let left: BTreeMap<_, _> = before.iter().map(|item| (id(item), item)).collect();
    let right: BTreeMap<_, _> = after.iter().map(|item| (id(item), item)).collect();
    let ids: BTreeSet<_> = left.keys().chain(right.keys()).copied().collect();
    ids.into_iter().filter_map(|key| {
        let previous = left.get(&key).copied();
        let current = right.get(&key).copied();
        (previous != current).then(|| (key, ValueChange {
            before: previous.cloned(),
            after: current.cloned(),
        }))
    }).collect()
}

fn byte_changes(before: &[u8], after: &[u8]) -> Vec<ByteChange> {
    let mut spans = Vec::new();
    let limit = before.len().max(after.len());
    let mut offset = 0;
    while offset < limit {
        if before.get(offset) == after.get(offset) {
            offset += 1;
            continue;
        }
        let start = offset;
        let presence = (start < before.len(), start < after.len());
        while offset < limit
            && presence == (offset < before.len(), offset < after.len())
            && before.get(offset) != after.get(offset)
        {
            offset += 1;
        }
        spans.push(ByteChange {
            offset: start,
            bytes: ValueChange {
                before: presence.0.then(|| before[start..offset].to_vec()),
                after: presence.1.then(|| after[start..offset].to_vec()),
            },
        });
    }
    spans
}

fn object_change(handle: Handle, before: &ObjectImage, after: &ObjectImage) -> ObjectChange {
    let edges = (0..before.edges.len().max(after.edges.len())).filter_map(|slot| {
        let left = before.edges.get(slot).copied();
        let right = after.edges.get(slot).copied();
        (left != right).then_some(EdgeChange { slot, before: left, after: right })
    }).collect();
    ObjectChange {
        handle,
        location: ValueChange { before: Some(before.info.location), after: Some(after.info.location) },
        generation: ValueChange { before: Some(before.info.generation), after: Some(after.info.generation) },
        age: ValueChange { before: Some(before.info.age), after: Some(after.info.age) },
        bytes: byte_changes(&before.bytes, &after.bytes),
        edges,
    }
}

impl Snapshot {
    /// Compare two observations. Reuse of a slot contributes a disappearance
    /// and an addition, never a move or an edit to the retired object.
    pub fn delta(&self, after: &Self) -> SnapshotDelta {
        let added: Vec<_> = after.objects.keys().copied().filter(|handle| !self.objects.contains_key(handle)).collect();
        let absent: Vec<_> = self.objects.keys().copied().filter(|handle| !after.objects.contains_key(handle)).collect();
        let absent_by_slot: BTreeMap<_, _> = absent.iter().map(|&handle| (handle.slot(), handle)).collect();
        let slot_reuse = added.iter().filter_map(|&current| {
            let &previous = absent_by_slot.get(&current.slot())?;
            Some(SlotReuse { previous, current })
        }).collect();
        let objects = self.objects.iter().filter_map(|(&handle, before)| {
            let current = after.objects.get(&handle)?;
            (before != current).then(|| object_change(handle, before, current))
        }).collect();
        let previous_events: BTreeSet<_> = self.events.iter().copied().collect();
        let current_events: BTreeSet<_> = after.events.iter().copied().collect();
        SnapshotDelta {
            revisions: (self.revision, after.revision),
            collections: (self.collection, after.collection),
            added,
            absent,
            slot_reuse,
            objects,
            roots: changes(&self.roots, &after.roots, |item| item.id),
            scopes: changes(&self.scopes, &after.scopes, |item| item.id),
            pins: changes(&self.pins, &after.pins, |item| item.id),
            weak: changes(&self.weak, &after.weak, |item| item.id),
            events_added: after.events.iter().copied().filter(|event| !previous_events.contains(event)).collect(),
            events_absent: self.events.iter().copied().filter(|event| !current_events.contains(event)).collect(),
            free_before: self.free.clone(),
            free_after: after.free.clone(),
        }
    }
}

