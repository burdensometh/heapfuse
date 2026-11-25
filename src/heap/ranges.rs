use std::{collections::BTreeMap, ops::Range};

use crate::{Error, Result};

pub(super) fn align_up(offset: usize, alignment: usize) -> Option<usize> {
    let mask = alignment - 1;
    offset.checked_add(mask).map(|value| value & !mask)
}

/// Disjoint half-open ranges indexed by start. Adjacent free ranges coalesce.
#[derive(Clone, Debug)]
pub(super) struct FreeRanges {
    by_start: BTreeMap<usize, usize>,
    capacity: usize,
    bytes: usize,
}

impl FreeRanges {
    pub fn new(capacity: usize) -> Self {
        let mut by_start = BTreeMap::new();
        if capacity != 0 {
            by_start.insert(0, capacity);
        }
        Self { by_start, capacity, bytes: capacity }
    }

    pub fn iter(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.by_start.iter().map(|(&start, &end)| start..end)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn largest(&self) -> usize {
        self.iter().map(|range| range.len()).max().unwrap_or(0)
    }

    pub fn find_fit(&self, size: usize, alignment: usize) -> Option<usize> {
        self.iter().find_map(|range| {
            let start = align_up(range.start, alignment)?;
            (start.checked_add(size)? <= range.end).then_some(start)
        })
    }

    pub fn occupy(&mut self, occupied: Range<usize>) -> Result<()> {
        let owner = self.by_start.range(..=occupied.start).next_back();
        let bounds = owner.map(|(&start, &end)| (start, end));
        let Some((start, end)) = bounds.filter(|(_, end)| {
            occupied.start < occupied.end && occupied.end <= *end
        }) else {
            return Err(Error::Invariant(format!("extent {:?} is unavailable", occupied)));
        };
        self.by_start.remove(&start);
        if start < occupied.start {
            self.by_start.insert(start, occupied.start);
        }
        if occupied.end < end {
            self.by_start.insert(occupied.end, end);
        }
        self.bytes -= occupied.len();
        Ok(())
    }

    pub fn release(&mut self, range: Range<usize>) -> Result<()> {
        if range.start >= range.end || range.end > self.capacity {
            return Err(Error::Invariant(format!("invalid free extent {:?}", range)));
        }
        let before = self.by_start.range(..=range.start).next_back().map(|(&a, &b)| (a, b));
        let after = self.by_start.range(range.start..).next().map(|(&a, &b)| (a, b));
        if before.is_some_and(|(_, end)| end > range.start)
            || after.is_some_and(|(start, _)| start < range.end)
        {
            return Err(Error::Invariant(format!("extent {:?} is already free", range)));
        }
        let mut start = range.start;
        let mut end = range.end;
        if let Some((left, _)) = before.filter(|(_, right)| *right == start) {
            self.by_start.remove(&left);
            start = left;
        }
        if let Some((right, far)) = after.filter(|(left, _)| *left == end) {
            self.by_start.remove(&right);
            end = far;
        }
        self.by_start.insert(start, end);
        self.bytes += range.len();
        Ok(())
    }
}

