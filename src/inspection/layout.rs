use std::{fmt, ops::Range};

use crate::{Generation, Handle, SpaceStats};

use super::Snapshot;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LayoutError {
    InvalidExtent(Handle),
    Overlap { earlier: Handle, later: Handle },
    FreeRangesMismatch,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent(handle) => write!(out, "object {handle} has an invalid extent"),
            Self::Overlap { earlier, later } => write!(out, "objects {earlier} and {later} overlap"),
            Self::FreeRangesMismatch => write!(out, "free ranges differ from the complement of occupied space"),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Fragmentation {
    pub stats: SpaceStats,
    pub holes: Vec<Range<usize>>,
    pub fixed_bytes: usize,
    /// Bytes held by active window reservations, excluded from `holes`.
    pub reserved_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fit {
    Fits { offset: usize },
    Fragmented { total_free: usize, largest_aligned: usize },
    Exhausted { total_free: usize },
    InvalidRequest,
}

fn align_start(start: usize, alignment: usize) -> Option<usize> {
    let remainder = start % alignment;
    if remainder == 0 {
        Some(start)
    } else {
        start.checked_add(alignment - remainder)
    }
}

impl Fragmentation {
    pub fn fit(&self, size: usize, alignment: usize) -> Fit {
        if size == 0 || !alignment.is_power_of_two() {
            return Fit::InvalidRequest;
        }
        if self.stats.free < size {
            return Fit::Exhausted { total_free: self.stats.free };
        }
        let mut largest_aligned = 0;
        for gap in &self.holes {
            if let Some(offset) = align_start(gap.start, alignment) {
                let available = gap.end.saturating_sub(offset);
                if available >= size {
                    return Fit::Fits { offset };
                }
                largest_aligned = largest_aligned.max(available);
            }
        }
        Fit::Fragmented { total_free: self.stats.free, largest_aligned }
    }
}

impl Snapshot {
    /// Sort physical extents and derive all gaps from their complement.
    /// This does not use the allocator's range map to classify free space.
    pub fn fragmentation(&self) -> std::result::Result<Fragmentation, Vec<LayoutError>> {
        use std::collections::BTreeSet;

        let mut errors = Vec::new();
        let mut occupied = Vec::new();
        let mut stats = SpaceStats { capacity: self.config.capacity, ..SpaceStats::default() };
        let pinned: BTreeSet<_> = self.pins.iter().map(|pin| pin.target).collect();
        let mut fixed_bytes = 0;
        for (&handle, object) in &self.objects {
            let location = object.info.location;
            let end = location.end().filter(|end| *end <= self.config.capacity);
            let Some(end) = end.filter(|_| {
                location.size != 0
                    && location.alignment.is_power_of_two()
                    && location.offset % location.alignment == 0
            }) else {
                errors.push(LayoutError::InvalidExtent(handle));
                continue;
            };
            occupied.push((location.offset, end, handle, object.info.generation));
        }

        occupied.sort_unstable();
        let mut holes = Vec::new();
        let mut cursor = 0;
        let mut covering = None;
        for (start, end, handle, generation) in occupied {
            if start < cursor {
                errors.push(LayoutError::Overlap { earlier: covering.unwrap(), later: handle });
                if end > cursor {
                    cursor = end;
                    covering = Some(handle);
                }
                continue;
            }
            if start > cursor {
                holes.push(cursor..start);
            }
            cursor = end;
            covering = Some(handle);
            let size = end - start;
            stats.allocated += size;
            stats.objects += 1;
            match generation {
                Generation::Young => stats.young_bytes += size,
                Generation::Old => stats.old_bytes += size,
            }
            if pinned.contains(&handle) {
                fixed_bytes += size;
            }
        }
        if cursor < stats.capacity {
            holes.push(cursor..stats.capacity);
        }

        // Reserved windows occupy physical spans without objects. The allocator
        // removes them from its free-range map, so subtract them from the
        // complement-derived gaps before comparing with `Snapshot::free`.
        let reserved_bytes: usize = self.reservations.iter().map(|r| r.end - r.start).sum();
        let mut free_holes = holes;
        for reservation in &self.reservations {
            free_holes = subtract_extent(free_holes, reservation.start..reservation.end);
        }

        if free_holes != self.free {
            errors.push(LayoutError::FreeRangesMismatch);
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        stats.free = free_holes.iter().map(|range| range.len()).sum();
        stats.reserved = reserved_bytes;
        stats.largest_free = free_holes.iter().map(|range| range.len()).max().unwrap_or(0);
        stats.free_ranges = free_holes.len();
        Ok(Fragmentation { stats, holes: free_holes, fixed_bytes, reserved_bytes })
    }
}

/// Remove `cut` from a sorted list of disjoint half-open ranges, splitting any
/// range that contains the cut into its surviving pieces.
fn subtract_extent(holes: Vec<Range<usize>>, cut: Range<usize>) -> Vec<Range<usize>> {
    let mut output = Vec::with_capacity(holes.len() + 2);
    for hole in holes {
        if cut.end <= hole.start || hole.end <= cut.start {
            output.push(hole);
        } else {
            if hole.start < cut.start {
                output.push(hole.start..cut.start);
            }
            if cut.end < hole.end {
                output.push(cut.end..hole.end);
            }
        }
    }
    output
}

