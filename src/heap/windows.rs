use std::ops::Range;

use crate::{Error, Handle, Location, Result, Runtime, WindowId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowCell {
    Free,
    Movable(Handle),
    Pinned(Handle),
    /// Bytes held by an active window reservation. The span is neither free
    /// for ordinary allocation nor a live object.
    Reserved(WindowId),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WindowExtent {
    pub range: Range<usize>,
    pub cell: WindowCell,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ByteWindow {
    pub range: Range<usize>,
    pub extents: Vec<WindowExtent>,
    pub free_bytes: usize,
    pub movable_bytes: usize,
    pub pinned_bytes: usize,
    pub reserved_bytes: usize,
}

impl ByteWindow {
    pub fn occupied_bytes(&self) -> usize {
        self.movable_bytes + self.pinned_bytes
    }

    pub fn reserved_or_occupied_bytes(&self) -> usize {
        self.movable_bytes + self.pinned_bytes + self.reserved_bytes
    }

    pub fn occupancy_at(&self, offset: usize) -> Option<WindowCell> {
        let index = self.extents.partition_point(|extent| extent.range.end <= offset);
        self.extents.get(index).filter(|extent| extent.range.contains(&offset)).map(|extent| extent.cell)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PinIsland {
    pub target: Handle,
    pub location: Location,
    pub leases: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PinPartition {
    pub movable: Range<usize>,
    pub movable_bytes: usize,
    pub free_bytes: usize,
    pub right_pin: Option<PinIsland>,
}

impl Runtime {
    /// Physical ownership clipped to a caller-selected interval. The view
    /// includes alignment gaps, active reservations, and respects duplicate
    /// pin leases.
    pub fn byte_window(&self, range: Range<usize>) -> Result<ByteWindow> {
        if range.start > range.end || range.end > self.config.capacity {
            return Err(Error::Invariant(format!("invalid byte window {range:?}")));
        }
        let (mut extents, free_bytes, movable_bytes, pinned_bytes, reserved_bytes) =
            self.window_cells(&range);
        extents.sort_unstable_by_key(|extent| extent.range.start);
        Ok(ByteWindow {
            range,
            extents,
            free_bytes,
            movable_bytes,
            pinned_bytes,
            reserved_bytes,
        })
    }

    fn window_cells(
        &self,
        range: &Range<usize>,
    ) -> (Vec<WindowExtent>, usize, usize, usize, usize) {
        let fixed = self.roots.fixed();
        let mut extents = Vec::new();
        let mut free_bytes = 0;
        let mut movable_bytes = 0;
        let mut pinned_bytes = 0;
        let mut reserved_bytes = 0;
        for free in self.arena.free_ranges() {
            if let Some(inside) = intersect(range, &free) {
                free_bytes += inside.len();
                extents.push(WindowExtent { range: inside, cell: WindowCell::Free });
            }
        }
        for object in self.arena.objects() {
            if let Some(inside) = intersect(range, &object.location.range()) {
                let cell = if fixed.contains(&object.handle) {
                    pinned_bytes += inside.len();
                    WindowCell::Pinned(object.handle)
                } else {
                    movable_bytes += inside.len();
                    WindowCell::Movable(object.handle)
                };
                extents.push(WindowExtent { range: inside, cell });
            }
        }
        for lease in self.arena.window_leases() {
            if let Some(inside) = intersect(range, &lease.range) {
                reserved_bytes += inside.len();
                extents.push(WindowExtent {
                    range: inside,
                    cell: WindowCell::Reserved(lease.id),
                });
            }
        }
        (extents, free_bytes, movable_bytes, pinned_bytes, reserved_bytes)
    }

    /// Report the gaps between fixed objects in physical order, including
    /// zero-width partitions between adjacent pins.
    pub fn pin_partitions(&self) -> Vec<PinPartition> {
        let mut pins: Vec<_> = self.pin_entries().collect();
        pins.sort_unstable_by_key(|pin| (pin.location.offset, pin.id));
        let mut islands: Vec<PinIsland> = Vec::new();
        for pin in pins {
            if let Some(last) = islands.last_mut().filter(|last| last.target == pin.target) {
                last.leases += 1;
            } else {
                islands.push(PinIsland { target: pin.target, location: pin.location, leases: 1 });
            }
        }
        let fixed = self.roots.fixed();
        let mut movable: Vec<_> = self.arena.objects().filter(|object| !fixed.contains(&object.handle))
            .map(|object| object.location).collect();
        movable.sort_unstable_by_key(|location| location.offset);
        let mut movable = movable.into_iter().peekable();
        let mut output = Vec::new();
        let mut start = 0;
        for island in islands.into_iter().map(Some).chain(std::iter::once(None)) {
            let end = island.as_ref().map_or(self.config.capacity, |island| island.location.offset);
            let mut movable_bytes = 0;
            while let Some(location) = movable.next_if(|location| location.offset < end) {
                movable_bytes += location.size;
            }
            output.push(PinPartition {
                movable: start..end,
                movable_bytes,
                free_bytes: end - start - movable_bytes,
                right_pin: island.clone(),
            });
            if let Some(island) = island {
                start = island.location.end().expect("live pin extent fits heap");
            }
        }
        output
    }
}

fn intersect(left: &Range<usize>, right: &Range<usize>) -> Option<Range<usize>> {
    let start = left.start.max(right.start);
    let end = left.end.min(right.end);
    (start < end).then_some(start..end)
}

