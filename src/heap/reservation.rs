//! Aligned physical window reservations.
//!
//! A host sometimes needs one contiguous, alignment-safe physical span for its
//! next allocation. [`Runtime::reserve_window`] installs a reservation over an
//! explicit aligned range and relocates *every* live movable object that
//! intersects it to a free extent completely outside the window. Objects whose
//! extents are wholly outside the window keep their addresses, and pinned
//! (fixed) objects never move.
//!
//! While a [`WindowReservation`] / [`WindowId`] is active the span is carved
//! out of the allocator's free ranges, so ordinary allocations and both direct
//! and collection-driven compaction can neither place nor pack objects into
//! it. The reserved bytes are not live objects and are not counted as
//! allocated. The holder finishes with [`Runtime::allocate_window`] (which
//! places the next object inside the span and consumes the lease) or abandons
//! it with [`Runtime::release_window`].
//!
//! Every mutating step is staged on a throwaway clone of the arena and only
//! published after the whole transaction succeeds, so a blocked window, an
//! unwinnable evacuation, a too-large completion allocation, or an invalid
//! handle leaves the heap byte-for-byte in its prior state.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

use crate::heap::ranges::{align_up, FreeRanges};
use crate::heap::{Arena, Object};
use crate::{Allocation, Error, Handle, Location, Result, Runtime};

/// Identity of an active window reservation.
///
/// Like [`Handle`], a window id is meaningful only with the [`Runtime`] that
/// issued it. Ids are never reused: releasing or consuming a reservation
/// permanently invalidates the id.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct WindowId(u64);

impl WindowId {
    /// Construct an id from its raw identity value.
    pub const fn from_value(value: u64) -> Self {
        Self(value)
    }

    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for WindowId {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, out)
    }
}

/// Compatibility alias for hosts that name the lease handle after windows.
pub type WindowHandle = WindowId;

/// Compatibility alias for hosts that name the lease identity a reservation id.
pub type ReservationId = WindowId;

/// A caller-specified aligned window.
///
/// The window covers `start..start + size`; `start` must be a multiple of
/// `alignment`, which must be a power of two, and the whole span must fit in
/// the heap capacity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowRequest {
    pub start: usize,
    pub size: usize,
    pub alignment: usize,
}

impl WindowRequest {
    /// Request a window of `size` bytes beginning at `start` with byte
    /// alignment 1 (no start alignment constraint beyond the heap layout).
    pub fn new(start: usize, size: usize) -> Self {
        Self { start, size, alignment: 1 }
    }

    /// Require the window start to be aligned to `alignment` (a power of two).
    pub fn aligned(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }

    /// The half-open physical range covered by the request.
    pub fn range(self) -> Range<usize> {
        self.start..self.start + self.size
    }

    pub(crate) fn validate(self, capacity: usize) -> Result<()> {
        if self.size == 0 {
            return Err(Error::InvalidSize(self.size));
        }
        if !self.alignment.is_power_of_two() {
            return Err(Error::InvalidAlignment(self.alignment));
        }
        if self.start % self.alignment != 0 {
            return Err(Error::WindowUnalignedStart {
                start: self.start,
                alignment: self.alignment,
            });
        }
        let end = self.start.checked_add(self.size).ok_or(Error::Invariant(
            "window extent overflow".into(),
        ))?;
        if end > capacity {
            return Err(Error::WindowRangeOutOfBounds {
                range: self.range(),
                capacity,
            });
        }
        Ok(())
    }
}

/// One evacuation move performed to clear a reserved window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowMove {
    pub handle: Handle,
    pub before: Location,
    pub after: Location,
}

/// The successful receipt of [`Runtime::reserve_window`].
///
/// The reservation stays active until the holder passes [`WindowReservation::id`]
/// to [`Runtime::allocate_window`] or [`Runtime::release_window`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WindowReservation {
    pub id: WindowId,
    pub range: Range<usize>,
    pub alignment: usize,
    pub revision: u64,
    /// Exactly the intersecting movable objects that were relocated, in
    /// ascending physical order before the evacuation.
    pub moved: Vec<WindowMove>,
}

impl WindowReservation {
    /// The lease identity used by the completion/release calls.
    pub fn id(&self) -> WindowId {
        self.id
    }

    /// The guaranteed empty physical span.
    pub fn window(&self) -> &Range<usize> {
        &self.range
    }

    /// Number of objects relocated to clear the window.
    pub fn moved_count(&self) -> usize {
        self.moved.len()
    }

    /// Total payload bytes copied by the evacuation.
    pub fn copied_bytes(&self) -> usize {
        self.moved.iter().map(|movement| movement.before.size).sum()
    }
}

impl From<WindowReservation> for WindowId {
    fn from(reservation: WindowReservation) -> Self {
        reservation.id
    }
}

impl From<&WindowReservation> for WindowId {
    fn from(reservation: &WindowReservation) -> Self {
        reservation.id
    }
}

/// Observable state of an active reservation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WindowLease {
    pub id: WindowId,
    pub range: Range<usize>,
    pub alignment: usize,
}

/// Internal arena record for an active reservation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ReservationRecord {
    pub id: WindowId,
    pub range: Range<usize>,
    pub alignment: usize,
}

/// Alias for the reservation receipt used by alternative naming conventions.
pub type ReservedWindow = WindowReservation;

fn ranges_overlap(left: &Range<usize>, right: &Range<usize>) -> bool {
    left.start < right.end && right.start < left.end
}

/// Split `range` into the pieces that do not intersect `forbidden`.
fn clip_outside(range: Range<usize>, forbidden: &Range<usize>) -> Vec<Range<usize>> {
    if !ranges_overlap(&range, forbidden) {
        return vec![range];
    }
    let mut pieces = Vec::new();
    if range.start < forbidden.start {
        pieces.push(range.start..forbidden.start);
    }
    if forbidden.end < range.end {
        pieces.push(forbidden.end..range.end);
    }
    pieces
}

/// First aligned fit for `size` bytes inside the free ranges while never
/// placing into `forbidden` (the window being reserved).
fn first_fit_outside(
    free: &FreeRanges,
    forbidden: &Range<usize>,
    size: usize,
    alignment: usize,
) -> Option<usize> {
    for segment in free.iter().flat_map(|range| clip_outside(range, forbidden)) {
        let start = align_up(segment.start, alignment)?;
        if start.checked_add(size).is_some_and(|end| end <= segment.end) {
            return Some(start);
        }
    }
    None
}

fn free_bytes_outside(free: &FreeRanges, forbidden: &Range<usize>) -> usize {
    free.iter()
        .flat_map(|range| clip_outside(range, forbidden))
        .map(|range| range.len())
        .sum()
}

impl Arena {
    pub(crate) fn window_lease(&self, id: WindowId) -> Option<WindowLease> {
        self.reservations.get(&id).map(|record| WindowLease {
            id: record.id,
            range: record.range.clone(),
            alignment: record.alignment,
        })
    }

    pub(crate) fn window_leases(&self) -> impl Iterator<Item = WindowLease> + '_ {
        self.reservations.values().map(|record| WindowLease {
            id: record.id,
            range: record.range.clone(),
            alignment: record.alignment,
        })
    }

    pub(crate) fn reservation_records(&self) -> &BTreeMap<WindowId, ReservationRecord> {
        &self.reservations
    }

    /// Stage the complete reservation transaction on this arena.
    ///
    /// The caller is expected to invoke this on a clone and publish the clone
    /// only when `Ok` is returned, which gives the runtime-level atomicity
    /// guarantee.
    pub(crate) fn install_window(
        &mut self,
        request: WindowRequest,
        fixed: &BTreeSet<Handle>,
    ) -> Result<WindowReservation> {
        request.validate(self.bytes.len())?;
        let window = request.range();

        if let Some(existing) = self
            .reservations
            .values()
            .find(|record| ranges_overlap(&record.range, &window))
        {
            return Err(Error::WindowOverlapsReservation {
                requested: window.clone(),
                existing: existing.range.clone(),
                id: existing.id,
            });
        }

        // Physical order makes the relocation receipt deterministic and gives
        // the first-fit tracker stable placement order.
        let mut intersecting: Vec<&Object> = self
            .objects()
            .filter(|object| ranges_overlap(&window, &object.location.range()))
            .collect();
        intersecting.sort_unstable_by_key(|object| object.location.offset);

        // Plan every evacuation destination against the current free pool with
        // the reserved span clipped out. Destinations are consumed in a tracker
        // so relocated objects never collide with each other.
        let mut destinations: BTreeMap<Handle, Location> = BTreeMap::new();
        let mut moves = Vec::with_capacity(intersecting.len());
        let mut tracker = self.free.clone();
        for object in &intersecting {
            if fixed.contains(&object.handle) {
                return Err(Error::WindowBlocked {
                    window: window.clone(),
                    handle: object.handle,
                    location: object.location,
                });
            }
            let before = object.location;
            let offset = first_fit_outside(&tracker, &window, before.size, before.alignment)
                .ok_or_else(|| Error::WindowEvacuationFull {
                    window: window.clone(),
                    required: before.size,
                    free_outside: free_bytes_outside(&tracker, &window),
                })?;
            let after = Location { offset, ..before };
            tracker.occupy(after.range())?;
            destinations.insert(object.handle, after);
            moves.push(WindowMove { handle: object.handle, before, after });
        }

        // Issue the lease identity before committing the layout so the rebuilt
        // free map carves the new window (and every older reservation) out.
        let id = WindowId(
            self.next_window
                .checked_add(1)
                .ok_or(Error::IdExhausted("window reservation"))?,
        );
        self.next_window = id.value();
        self.reservations.insert(
            id,
            ReservationRecord { id, range: window.clone(), alignment: request.alignment },
        );

        if moves.is_empty() {
            // Nothing intersects the window: it is already entirely free.
            // Carve it directly; the reservation map is the durable marker.
            self.free.occupy(window.clone())?;
        } else {
            // apply_layout accounts for every object, keeps non-movers at their
            // current addresses, and re-carves all reservation extents in the
            // rebuilt free map.
            let mut placements = Vec::with_capacity(self.objects().count());
            for object in self.objects() {
                let destination = destinations
                    .get(&object.handle)
                    .copied()
                    .unwrap_or(object.location);
                placements.push((object.handle, destination));
            }
            self.apply_layout(&placements)?;
        }

        Ok(WindowReservation {
            id,
            range: window,
            alignment: request.alignment,
            revision: 0,
            moved: moves,
        })
    }

    /// Consume a reservation by placing the holder's object at an exact
    /// already-validated offset inside the window. The window returns to the
    /// free pool first; the object extent is then occupied and any tail stays
    /// free (and coalesces with neighbouring gaps).
    pub(crate) fn allocate_in_window_at(
        &mut self,
        id: WindowId,
        offset: usize,
        allocation: Allocation<'_>,
    ) -> Result<Handle> {
        let record = self
            .reservations
            .get(&id)
            .cloned()
            .ok_or(Error::UnknownWindow(id))?;
        self.free.release(record.range.clone())?;
        self.reservations.remove(&id);
        self.allocate_at(offset, allocation)
    }

    /// Abandon a reservation and return its span to the free pool.
    pub(crate) fn release_window_record(&mut self, id: WindowId) -> Result<Range<usize>> {
        let record = self
            .reservations
            .get(&id)
            .cloned()
            .ok_or(Error::UnknownWindow(id))?;
        self.free.release(record.range.clone())?;
        self.reservations.remove(&id);
        Ok(record.range)
    }
}

impl Runtime {
    /// Reserve the aligned window described by `request`.
    ///
    /// On success the returned receipt identifies the lease and lists the
    /// objects relocated out of the window. The reservation is active until
    /// [`Runtime::allocate_window`] or [`Runtime::release_window`].
    ///
    /// Errors:
    /// * [`Error::InvalidSize`] / [`Error::InvalidAlignment`] /
    ///   [`Error::WindowUnalignedStart`] / [`Error::WindowRangeOutOfBounds`]
    ///   for a malformed request;
    /// * [`Error::WindowBlocked`] when the span intersects a pinned object that
    ///   cannot be moved ("the target cannot be emptied");
    /// * [`Error::WindowOverlapsReservation`] for a second overlapping lease;
    /// * [`Error::WindowEvacuationFull`] when intersecting movable objects
    ///   cannot all be relocated to free space outside the span.
    ///
    /// A failed call leaves the runtime unchanged.
    pub fn reserve_window(&mut self, request: WindowRequest) -> Result<WindowReservation> {
        request.validate(self.config.capacity)?;
        let fixed = self.roots.fixed();
        let revision = self.next_revision()?;

        // Stage on a clone: install_window may plan and partially mutate the
        // clone; publishing only after Ok makes the operation atomic.
        let mut next = self.arena.clone();
        let mut receipt = next.install_window(request, &fixed)?;
        receipt.revision = revision;

        self.arena = next;
        self.revision = revision;
        Ok(receipt)
    }

    /// Look up an active reservation lease.
    pub fn window_lease(&self, id: impl Into<WindowId>) -> Result<WindowLease> {
        let id = id.into();
        self.arena.window_lease(id).ok_or(Error::UnknownWindow(id))
    }

    /// All active reservations in identity order.
    pub fn window_leases(&self) -> impl Iterator<Item = WindowLease> + '_ {
        self.arena.window_leases()
    }

    /// Abandon a reserved window without allocating into it. The whole span is
    /// returned to the allocator's free pool. Releasing an unknown or already
    /// consumed id returns [`Error::UnknownWindow`] and changes nothing.
    ///
    /// Accepts either a [`WindowId`] or the [`WindowReservation`] receipt (or
    /// a reference to it).
    pub fn release_window(&mut self, id: impl Into<WindowId>) -> Result<()> {
        let id = id.into();
        let revision = self.next_revision()?;
        let mut next = self.arena.clone();
        next.release_window_record(id)?;
        self.arena = next;
        self.revision = revision;
        Ok(())
    }

    /// Complete the reservation by allocating the holder's next object inside
    /// the window.
    ///
    /// The object is placed at the first offset within the span satisfying
    /// `allocation.alignment`; the request must fit between that offset and the
    /// window end ([`Error::WindowAllocationTooLarge`] otherwise). The lease is
    /// consumed on success and any unused tail of the window becomes ordinary
    /// free space. A failed completion leaves the reservation active.
    ///
    /// Accepts either a [`WindowId`] or the [`WindowReservation`] receipt (or
    /// a reference to it).
    pub fn allocate_window(
        &mut self,
        id: impl Into<WindowId>,
        allocation: Allocation<'_>,
    ) -> Result<Handle> {
        let id = id.into();
        if allocation.edge_slots > self.config.max_edge_slots {
            return Err(Error::TooManyEdges {
                requested: allocation.edge_slots,
                limit: self.config.max_edge_slots,
            });
        }
        if allocation.bytes.is_empty() {
            return Err(Error::InvalidSize(0));
        }
        if !allocation.alignment.is_power_of_two() {
            return Err(Error::InvalidAlignment(allocation.alignment));
        }
        let lease = self.arena.window_lease(id).ok_or(Error::UnknownWindow(id))?;
        let start = align_up(lease.range.start, allocation.alignment).ok_or(Error::Invariant(
            "window alignment overflow".into(),
        ))?;
        let end = start
            .checked_add(allocation.bytes.len())
            .ok_or(Error::Invariant("window allocation overflow".into()))?;
        if end > lease.range.end {
            return Err(Error::WindowAllocationTooLarge {
                id,
                window: lease.range.clone(),
                size: allocation.bytes.len(),
                alignment: allocation.alignment,
                available: lease.range.end.saturating_sub(start),
            });
        }

        let revision = self.next_revision()?;
        let mut next = self.arena.clone();
        let handle = next.allocate_in_window_at(id, start, allocation)?;
        self.arena = next;
        self.revision = revision;
        Ok(handle)
    }

    /// Convenience alias for [`Runtime::reserve_window`].
    pub fn reserve(&mut self, request: WindowRequest) -> Result<WindowReservation> {
        self.reserve_window(request)
    }

    /// Reserve an explicit aligned window given its start, byte length and
    /// start alignment.
    pub fn reserve_aligned_window(
        &mut self,
        start: usize,
        size: usize,
        alignment: usize,
    ) -> Result<WindowReservation> {
        self.reserve_window(WindowRequest::new(start, size).aligned(alignment))
    }

    /// Choose the first fit for an aligned window of `size` bytes and reserve
    /// it. The chosen span is already free, so no evacuation is needed; the
    /// returned receipt reports its actual address.
    pub fn reserve_aligned(&mut self, size: usize, alignment: usize) -> Result<WindowReservation> {
        if size == 0 {
            return Err(Error::InvalidSize(size));
        }
        if !alignment.is_power_of_two() {
            return Err(Error::InvalidAlignment(alignment));
        }
        let offset = self
            .arena
            .free
            .find_fit(size, alignment)
            .ok_or(Error::OutOfSpace {
                size,
                alignment,
                free: self.arena.free.bytes(),
            })?;
        self.reserve_window(WindowRequest::new(offset, size).aligned(alignment))
    }

    /// Alias for [`Runtime::release_window`].
    pub fn release_reservation(&mut self, id: impl Into<WindowId>) -> Result<()> {
        self.release_window(id)
    }

    /// Short alias for [`Runtime::release_window`].
    pub fn release(&mut self, id: impl Into<WindowId>) -> Result<()> {
        self.release_window(id)
    }

    /// Alias for [`Runtime::allocate_window`].
    pub fn allocate_in_window(
        &mut self,
        id: impl Into<WindowId>,
        allocation: Allocation<'_>,
    ) -> Result<Handle> {
        self.allocate_window(id, allocation)
    }
}
