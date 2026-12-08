mod forecast;
mod ranges;
pub mod records;
mod windows;

pub use forecast::{AllocationForecast, RegionAddresses, RegionFit};
pub use windows::{ByteWindow, PinIsland, PinPartition, WindowCell, WindowExtent};

use std::{collections::BTreeSet, fmt, ops::Range, str::FromStr};

use crate::{Error, Result};
use ranges::{align_up, FreeRanges};

/// A slot and reuse generation. Values are meaningful only in their runtime.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Handle {
    slot: u32,
    stamp: u32,
}

impl Handle {
    pub fn from_parts(slot: u32, stamp: u32) -> Self {
        Self { slot, stamp }
    }

    pub fn slot(self) -> u32 {
        self.slot
    }

    pub fn stamp(self) -> u32 {
        self.stamp
    }
}

impl fmt::Display for Handle {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}:{}", self.slot, self.stamp)
    }
}

impl FromStr for Handle {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        let (slot, stamp) = value.split_once(':').ok_or("expected slot:stamp")?;
        Ok(Self::from_parts(
            slot.parse().map_err(|_| "invalid slot")?,
            stamp.parse().map_err(|_| "invalid stamp")?,
        ))
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Generation {
    Young,
    Old,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Location {
    pub offset: usize,
    pub size: usize,
    pub alignment: usize,
}

impl Location {
    pub fn end(self) -> Option<usize> {
        self.offset.checked_add(self.size)
    }

    pub(crate) fn range(self) -> Range<usize> {
        self.offset..self.offset + self.size
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Allocation<'a> {
    pub bytes: &'a [u8],
    pub alignment: usize,
    pub edge_slots: usize,
}

impl<'a> Allocation<'a> {
    pub fn new(bytes: &'a [u8], edge_slots: usize) -> Self {
        Self { bytes, alignment: 1, edge_slots }
    }

    pub fn aligned(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectInfo {
    pub handle: Handle,
    pub location: Location,
    pub generation: Generation,
    pub age: u32,
    pub edge_slots: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SpaceStats {
    pub capacity: usize,
    pub allocated: usize,
    pub free: usize,
    pub largest_free: usize,
    pub free_ranges: usize,
    pub young_bytes: usize,
    pub old_bytes: usize,
    pub objects: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Object {
    pub handle: Handle,
    pub location: Location,
    pub generation: Generation,
    pub age: u32,
    pub edges: Vec<Option<Handle>>,
}

/// Instrumented count of old-object edge-slot cells actually inspected by
/// the sparse write barrier and young-collection remembered-set paths.
///
/// Every increment is backed by a real `edges[slot]` cell read or by a real
/// walk of a promoted object's slot table; the counter is never initialized
/// from an object's total slot count. Operations report deltas so a proof can
/// tie a receipt or mark-work figure to the same physical reads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct SlotReadMeter {
    old_edge_slot_reads: u64,
}

impl SlotReadMeter {
    pub(crate) fn record(&mut self, slots: u64) {
        self.old_edge_slot_reads = self.old_edge_slot_reads.saturating_add(slots);
    }

    pub(crate) fn count(&self) -> u64 {
        self.old_edge_slot_reads
    }

    pub(crate) fn reset(&mut self) {
        self.old_edge_slot_reads = 0;
    }
}

impl Object {
    pub fn info(&self) -> ObjectInfo {
        ObjectInfo {
            handle: self.handle,
            location: self.location,
            generation: self.generation,
            age: self.age,
            edge_slots: self.edges.len(),
        }
    }
}

#[derive(Clone, Debug)]
struct Slot {
    stamp: u32,
    object: Option<Object>,
}

#[derive(Clone)]
pub(crate) struct Arena {
    bytes: Vec<u8>,
    slots: Vec<Slot>,
    reusable: BTreeSet<u32>,
    free: FreeRanges,
}

impl Arena {
    pub fn new(capacity: usize) -> Result<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(capacity).map_err(|_| Error::OutOfSpace {
            size: capacity,
            alignment: 1,
            free: 0,
        })?;
        bytes.resize(capacity, 0);
        Ok(Self {
            bytes,
            slots: Vec::new(),
            reusable: BTreeSet::new(),
            free: FreeRanges::new(capacity),
        })
    }

    pub fn capacity(&self) -> usize {
        self.bytes.len()
    }

    pub fn allocate(&mut self, request: Allocation<'_>) -> Result<Handle> {
        let size = request.bytes.len();
        let alignment = request.alignment;
        if size == 0 {
            return Err(Error::InvalidSize(size));
        }
        if !alignment.is_power_of_two() {
            return Err(Error::InvalidAlignment(alignment));
        }
        let offset = self.free.find_fit(size, alignment).ok_or(Error::OutOfSpace {
            size,
            alignment,
            free: self.free.bytes(),
        })?;
        let reusable = self.reusable.first().copied();
        let slot = match reusable {
            Some(slot) => slot,
            None => u32::try_from(self.slots.len()).map_err(|_| Error::IdExhausted("object slot"))?,
        };
        let stamp = reusable.map_or(1, |slot| self.slots[slot as usize].stamp);
        let handle = Handle::from_parts(slot, stamp);
        let location = Location { offset, size, alignment };
        let object = Object {
            handle,
            location,
            generation: Generation::Young,
            age: 0,
            edges: vec![None; request.edge_slots],
        };

        self.free.occupy(location.range())?;
        self.bytes[location.range()].copy_from_slice(request.bytes);
        if reusable.is_some() {
            self.reusable.remove(&slot);
            self.slots[slot as usize].object = Some(object);
        } else {
            self.slots.push(Slot { stamp, object: Some(object) });
        }
        Ok(handle)
    }

    pub fn get(&self, handle: Handle) -> Result<&Object> {
        self.slots
            .get(handle.slot as usize)
            .filter(|slot| slot.stamp == handle.stamp)
            .and_then(|slot| slot.object.as_ref())
            .ok_or(Error::UnknownObject(handle))
    }

    pub fn get_mut(&mut self, handle: Handle) -> Result<&mut Object> {
        self.slots
            .get_mut(handle.slot as usize)
            .filter(|slot| slot.stamp == handle.stamp)
            .and_then(|slot| slot.object.as_mut())
            .ok_or(Error::UnknownObject(handle))
    }

    pub fn objects(&self) -> impl Iterator<Item = &Object> {
        self.slots.iter().filter_map(|slot| slot.object.as_ref())
    }

    pub fn payload(&self, handle: Handle) -> Result<&[u8]> {
        let location = self.get(handle)?.location;
        Ok(&self.bytes[location.range()])
    }

    pub fn byte_range(&self, handle: Handle, offset: usize, len: usize) -> Result<Range<usize>> {
        let location = self.get(handle)?.location;
        if !matches!(offset.checked_add(len), Some(end) if end <= location.size) {
            return Err(Error::BytesOutOfBounds {
                object: handle,
                offset,
                len,
                size: location.size,
            });
        }
        let start = location.offset + offset;
        Ok(start..start + len)
    }

    pub fn write_at(&mut self, range: Range<usize>, bytes: &[u8]) {
        self.bytes[range].copy_from_slice(bytes);
    }

    pub fn edge(&self, source: Handle, slot: usize) -> Result<Option<Handle>> {
        let object = self.get(source)?;
        object.edges.get(slot).copied().ok_or(Error::EdgeOutOfBounds {
            source,
            slot,
            len: object.edges.len(),
        })
    }

    /// Read one edge slot through the sparse barrier's accounting chokepoint.
    /// The inspection is counted only when the source is old, matching the
    /// "old edge slots examined" metric used by receipts and mark work.
    pub(crate) fn read_edge_slot(
        &self,
        source: Handle,
        slot: usize,
        meter: &mut SlotReadMeter,
    ) -> Result<Option<Handle>> {
        let object = self.get(source)?;
        let value = object.edges.get(slot).copied().ok_or(Error::EdgeOutOfBounds {
            source,
            slot,
            len: object.edges.len(),
        })?;
        if object.generation == Generation::Old {
            meter.record(1);
        }
        Ok(value)
    }

    pub fn retire(&mut self, handle: Handle) -> Result<()> {
        let location = self.get(handle)?.location;
        self.free.release(location.range())?;
        self.bytes[location.range()].fill(0);
        let slot = &mut self.slots[handle.slot as usize];
        slot.object = None;
        if let Some(next) = slot.stamp.checked_add(1) {
            slot.stamp = next;
            self.reusable.insert(handle.slot);
        }
        Ok(())
    }

    pub fn stats(&self) -> SpaceStats {
        let mut stats = SpaceStats {
            capacity: self.capacity(),
            free: self.free.bytes(),
            largest_free: self.free.largest(),
            free_ranges: self.free.iter().count(),
            ..SpaceStats::default()
        };
        for object in self.objects() {
            stats.objects += 1;
            stats.allocated += object.location.size;
            match object.generation {
                Generation::Young => stats.young_bytes += object.location.size,
                Generation::Old => stats.old_bytes += object.location.size,
            }
        }
        stats
    }

    pub fn free_ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.free.iter()
    }

    pub fn free_is_zeroed(&self) -> bool {
        self.free.iter().all(|range| self.bytes[range].iter().all(|byte| *byte == 0))
    }

    /// Pack in physical order without crossing a fixed object's extent.
    pub fn packed_locations(
        &self,
        fixed: &BTreeSet<Handle>,
    ) -> Result<Vec<(Handle, Location)>> {
        let mut objects: Vec<_> = self.objects().collect();
        objects.sort_unstable_by_key(|object| object.location.offset);
        let mut cursor = 0;
        let mut placements = Vec::with_capacity(objects.len());
        for object in objects {
            let old = object.location;
            let offset = if fixed.contains(&object.handle) {
                old.offset
            } else {
                align_up(cursor, old.alignment).ok_or_else(|| {
                    Error::Invariant("packed address overflow".into())
                })?
            };
            if offset < cursor || offset > old.offset {
                return Err(Error::Invariant(format!("cannot pack {}", object.handle)));
            }
            let location = Location { offset, ..old };
            cursor = location.end().ok_or_else(|| Error::Invariant("packed extent overflow".into()))?;
            placements.push((object.handle, location));
        }
        Ok(placements)
    }

    pub fn apply_layout(&mut self, placements: &[(Handle, Location)]) -> Result<()> {
        if placements.len() != self.objects().count() {
            return Err(Error::Invariant("layout must account for every object".into()));
        }
        let mut free = FreeRanges::new(self.capacity());
        let mut seen = BTreeSet::new();
        let mut moves = Vec::new();
        for &(handle, dest) in placements {
            let source = self.get(handle)?.location;
            if !seen.insert(handle)
                || dest.size != source.size
                || dest.alignment != source.alignment
                || dest.offset % dest.alignment != 0
                || !matches!(dest.end(), Some(end) if end <= self.capacity())
            {
                return Err(Error::Invariant(format!("invalid layout for {handle}")));
            }
            free.occupy(dest.range())?;
            if source != dest {
                moves.push((handle, source, dest));
            }
        }
        if moves.is_empty() {
            return Ok(());
        }

        // Read every source before replacing the backing store. Source and
        // destination intervals can overlap even for stable physical order.
        let mut bytes = vec![0; self.capacity()];
        for &(handle, dest) in placements {
            bytes[dest.range()].copy_from_slice(self.payload(handle)?);
        }
        for (handle, _, dest) in moves {
            self.slots[handle.slot as usize].object.as_mut().unwrap().location = dest;
        }
        self.bytes = bytes;
        self.free = free;
        Ok(())
    }
}

