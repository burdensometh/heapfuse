use std::ops::Range;

use crate::{Error, Result, Runtime};

use super::ranges::align_up;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegionFit {
    pub free: Range<usize>,
    pub first: Option<usize>,
    pub stride: Option<usize>,
    pub count: usize,
    pub leading_padding: usize,
    pub trailing_padding: usize,
}

impl RegionFit {
    pub fn addresses(&self) -> RegionAddresses {
        RegionAddresses {
            next: self.first,
            remaining: self.count,
            stride: self.stride,
        }
    }
}

pub struct RegionAddresses {
    next: Option<usize>,
    remaining: usize,
    stride: Option<usize>,
}

impl Iterator for RegionAddresses {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let address = self.next?;
        self.remaining -= 1;
        self.next = self.stride.and_then(|stride| address.checked_add(stride));
        Some(address)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for RegionAddresses {}
impl std::iter::FusedIterator for RegionAddresses {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllocationForecast {
    heap_id: u64,
    pub revision: u64,
    pub size: usize,
    pub alignment: usize,
    pub available_bytes: usize,
    pub count: usize,
    pub regions: Vec<RegionFit>,
}

impl AllocationForecast {
    pub fn first_fit(&self) -> Option<usize> {
        self.regions.iter().find_map(|entry| entry.first)
    }

    pub fn addresses(&self) -> impl Iterator<Item = usize> + '_ {
        self.regions.iter().flat_map(RegionFit::addresses)
    }

    pub fn packed_bytes(&self) -> usize {
        self.count * self.size
    }

    pub fn unused_bytes(&self) -> usize {
        self.available_bytes - self.packed_bytes()
    }

    pub fn guaranteed_for(&self, runtime: &Runtime, count: usize) -> bool {
        self.heap_id == runtime.id && self.revision == runtime.revision() && self.count >= count
    }
}

fn calculate_region(free: Range<usize>, size: usize, alignment: usize) -> RegionFit {
    let stride = align_up(size, alignment);
    let mut region = RegionFit {
        first: None,
        count: 0,
        leading_padding: free.len(),
        trailing_padding: 0,
        free,
        stride,
    };
    let Some(first) = align_up(region.free.start, alignment) else {
        return region;
    };
    let Some(rest) = region.free.end.checked_sub(first).and_then(|bytes| bytes.checked_sub(size)) else {
        return region;
    };
    let additional = stride.map_or(0, |stride| rest / stride);
    let last_offset = first + stride.map_or(0, |stride| additional * stride);
    region.first = Some(first);
    region.count = 1 + additional;
    region.leading_padding = first - region.free.start;
    region.trailing_padding = region.free.end - (last_offset + size);
    region
}

impl Runtime {
    /// Forecast repeated allocations of a single request shape. Roots, writes,
    /// collection, and other allocations can invalidate the captured revision.
    /// Checking the forecast never modifies the arena or divides a range.
    pub fn forecast_allocations(&self, size: usize, alignment: usize) -> Result<AllocationForecast> {
        if size == 0 {
            return Err(Error::InvalidSize(size));
        }
        if !alignment.is_power_of_two() {
            return Err(Error::InvalidAlignment(alignment));
        }
        let regions: Vec<_> = self.arena.free_ranges().map(|range| {
            calculate_region(range, size, alignment)
        }).collect();
        let count = regions.iter().map(|region| region.count).sum();
        let available_bytes = regions.iter().map(|region| region.free.len()).sum();
        Ok(AllocationForecast {
            heap_id: self.id,
            revision: self.revision,
            size,
            alignment,
            available_bytes,
            count,
            regions,
        })
    }
}

