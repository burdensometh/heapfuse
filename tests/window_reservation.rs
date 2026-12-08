//! Proofs for aligned window reservation:
//!
//! * multiple pinned (fixed) objects keep bytes and addresses;
//! * objects crossing the window edges are evacuated while objects wholly
//!   outside the window keep their addresses;
//! * post-reservation normal allocation and direct/collection compaction never
//!   enter the window;
//! * the holder completes the allocation inside the window or releases it;
//! * every failure (blocked target, non-fitting target, invalid/stale handle)
//!   leaves no half migration and no wrongly released window.

use heapfuse::heap::WindowCell;
use heapfuse::{
    Allocation, CollectionOptions, Config, Error, FaultPoint, Generation, Handle, Runtime,
    WindowId, WindowRequest,
};

fn heap(capacity: usize) -> Runtime {
    Runtime::new(Config { capacity, promotion_age: 2, max_edge_slots: 4096 }).unwrap()
}

fn aligned_object(h: &mut Runtime, bytes: &[u8], alignment: usize, slots: usize) -> Handle {
    h.allocate(Allocation::new(bytes, slots).aligned(alignment)).unwrap()
}

/// Deterministic 256-byte layout used by the main proof:
///
/// ```text
/// offset  extent                 object
/// 0..16   fix1 (pinned, 16)      fixed object #1
/// 16..24  mov_before (8)        wholly outside W, before
/// 24..48  cross_left (24)        crosses W's left edge (W starts at 40)
/// 48..64  inside (16)            fully inside W
/// 64..88  cross_right (24)       crosses W's right edge (W ends at 80)
/// 88..96  mov_after (8)          wholly outside W, after
/// 96..128 fix2 (pinned, 32)       fixed object #2
/// 128..144 tail (16)
/// 144..256 free
///
/// W = 40..80, 8-aligned, 40 bytes.
/// ```
struct Scene {
    h: Runtime,
    fix1: Handle,
    fix2: Handle,
    pin1: heapfuse::PinId,
    pin2: heapfuse::PinId,
    mov_before: Handle,
    cross_left: Handle,
    inside: Handle,
    cross_right: Handle,
    mov_after: Handle,
    tail: Handle,
    window: WindowRequest,
}

fn build_scene() -> Scene {
    let mut h = heap(256);
    let fix1 = aligned_object(&mut h, &[0xA1u8; 16], 8, 0);
    let mov_before = aligned_object(&mut h, &[1u8; 8], 8, 0);
    let cross_left = aligned_object(&mut h, &[2u8; 24], 8, 1);
    let inside = aligned_object(&mut h, &[3u8; 16], 8, 0);
    let cross_right = aligned_object(&mut h, &[4u8; 24], 8, 0);
    let mov_after = aligned_object(&mut h, &[5u8; 8], 8, 0);
    let fix2 = aligned_object(&mut h, &[0xB2u8; 32], 8, 0);
    let tail = aligned_object(&mut h, &[6u8; 16], 8, 0);

    let pin1 = h.pin(fix1).unwrap();
    let pin2 = h.pin(fix2).unwrap();
    h.set_edge(cross_left, 0, Some(inside)).unwrap();

    // Sanity-check the constructed addresses before exercising reservation.
    assert_eq!(h.object(fix1).unwrap().location.offset, 0);
    assert_eq!(h.object(mov_before).unwrap().location.offset, 16);
    assert_eq!(h.object(cross_left).unwrap().location.offset, 24);
    assert_eq!(h.object(inside).unwrap().location.offset, 48);
    assert_eq!(h.object(cross_right).unwrap().location.offset, 64);
    assert_eq!(h.object(mov_after).unwrap().location.offset, 88);
    assert_eq!(h.object(fix2).unwrap().location.offset, 96);
    assert_eq!(h.object(tail).unwrap().location.offset, 128);

    Scene {
        h,
        fix1,
        fix2,
        pin1,
        pin2,
        mov_before,
        cross_left,
        inside,
        cross_right,
        mov_after,
        tail,
        window: WindowRequest::new(40, 40).aligned(8),
    }
}

fn disjoint_from(window: &std::ops::Range<usize>, location: heapfuse::Location) -> bool {
    location.offset + location.size <= window.start || window.end <= location.offset
}

#[test]
fn reserve_evicts_all_intersecting_movers_and_preserves_outside_and_fixed() {
    let mut scene = build_scene();
    let h = &mut scene.h;
    let before = h.snapshot();

    let receipt = h.reserve_window(scene.window).expect("reservation succeeds");
    assert_eq!(receipt.id, WindowId::from_value(1));
    assert_eq!(receipt.range, 40..80);
    assert_eq!(receipt.alignment, 8);
    assert_eq!(receipt.moved_count(), 3);
    assert_eq!(receipt.copied_bytes(), 24 + 16 + 24);

    // The evacuation receipt names exactly the three crossing/inside objects,
    // in ascending physical order, with the planned destinations.
    let moves: std::collections::BTreeMap<Handle, (usize, usize)> = receipt
        .moved
        .iter()
        .map(|m| (m.handle, (m.before.offset, m.after.offset)))
        .collect();
    assert_eq!(moves[&scene.cross_left], (24, 144));
    assert_eq!(moves[&scene.inside], (48, 168));
    assert_eq!(moves[&scene.cross_right], (64, 184));

    // Objects wholly outside the window keep their exact addresses.
    assert_eq!(h.object(scene.fix1).unwrap().location.offset, 0);
    assert_eq!(h.object(scene.mov_before).unwrap().location.offset, 16);
    assert_eq!(h.object(scene.mov_after).unwrap().location.offset, 88);
    assert_eq!(h.object(scene.fix2).unwrap().location.offset, 96);
    assert_eq!(h.object(scene.tail).unwrap().location.offset, 128);

    // The three intersecting movers landed in free space outside the window and
    // kept their size/alignment and payload bytes.
    assert_eq!(h.object(scene.cross_left).unwrap().location.offset, 144);
    assert_eq!(h.object(scene.cross_left).unwrap().location.size, 24);
    assert_eq!(h.bytes(scene.cross_left).unwrap(), &[2u8; 24]);
    assert_eq!(h.object(scene.inside).unwrap().location.offset, 168);
    assert_eq!(h.bytes(scene.inside).unwrap(), &[3u8; 16]);
    assert_eq!(h.object(scene.cross_right).unwrap().location.offset, 184);
    assert_eq!(h.bytes(scene.cross_right).unwrap(), &[4u8; 24]);

    // Handle-based edges survive the relocation untouched.
    assert_eq!(h.edge(scene.cross_left, 0).unwrap(), Some(scene.inside));
    assert_eq!(h.bytes(scene.inside).unwrap(), &[3u8; 16]);

    // Multiple fixed objects: pin leases and stored locations are unchanged,
    // and their bytes are identical to the pre-reservation snapshot.
    assert_eq!(h.pin_info(scene.pin1).unwrap().location, h.object(scene.fix1).unwrap().location);
    assert_eq!(h.pin_info(scene.pin2).unwrap().location, h.object(scene.fix2).unwrap().location);
    assert_eq!(h.pin_info(scene.pin1).unwrap().location.offset, 0);
    assert_eq!(h.pin_info(scene.pin2).unwrap().location.offset, 96);
    assert_eq!(h.bytes(scene.fix1).unwrap(), &[0xA1u8; 16]);
    assert_eq!(h.bytes(scene.fix2).unwrap(), &[0xB2u8; 32]);
    for handle in [scene.fix1, scene.fix2] {
        assert_eq!(before.objects[&handle].bytes, h.snapshot().objects[&handle].bytes);
        assert_eq!(
            before.objects[&handle].info.location,
            h.snapshot().objects[&handle].info.location
        );
    }

    // Accounting: reserved bytes are neither allocated nor free; the invariant
    // capacity identity holds.
    let stats = h.space();
    assert_eq!(stats.capacity, 256);
    assert_eq!(stats.allocated, 144);
    assert_eq!(stats.reserved, 40);
    assert_eq!(stats.free, 72);
    assert_eq!(stats.allocated + stats.reserved + stats.free, stats.capacity);

    // The window is observable through the physical window view as a reserved
    // cell covering exactly 40..80, with no free/movable/pinned bytes inside.
    let view = h.byte_window(40..80).unwrap();
    assert_eq!(view.reserved_bytes, 40);
    assert_eq!(view.free_bytes, 0);
    assert_eq!(view.movable_bytes, 0);
    assert_eq!(view.pinned_bytes, 0);
    assert_eq!(view.extents.len(), 1);
    assert_eq!(view.extents[0].range, 40..80);
    assert_eq!(view.extents[0].cell, WindowCell::Reserved(receipt.id));
    assert_eq!(view.occupancy_at(40), Some(WindowCell::Reserved(receipt.id)));
    assert_eq!(view.occupancy_at(79), Some(WindowCell::Reserved(receipt.id)));
    // Edges of the window are ordinary free gaps after evacuation.
    let wide = h.byte_window(24..88).unwrap();
    assert_eq!(wide.occupancy_at(39), Some(WindowCell::Free));
    assert_eq!(wide.occupancy_at(80), Some(WindowCell::Free));
    assert_eq!(wide.free_bytes, 24); // [24,40) = 16 and [80,88) = 8

    // Snapshot invariants and serialization round-trip include the lease.
    let after = h.snapshot();
    assert!(after.invariants().is_empty(), "{:?}", after.invariants());
    assert_eq!(after.reservations, vec![heapfuse::inspection::ReservationImage {
        id: 1,
        start: 40,
        end: 80,
        alignment: 8,
    }]);
    let text = heapfuse::inspection::encode_snapshot(&after);
    let decoded = heapfuse::inspection::decode_snapshot(
        &text,
        heapfuse::inspection::DecodeLimits::default(),
    )
    .unwrap();
    assert_eq!(decoded, after);

    h.verify().unwrap();

    // The lease is queryable through the public API.
    let lease = h.window_lease(receipt.id).unwrap();
    assert_eq!(lease.range, 40..80);
    assert_eq!(h.window_leases().count(), 1);
}

#[test]
fn normal_allocation_and_direct_compaction_cannot_enter_reserved_window() {
    let mut scene = build_scene();
    let h = &mut scene.h;
    let receipt = h.reserve_window(scene.window).unwrap();
    let window = receipt.range.clone();

    // Ordinary allocation is served from the remaining free holes and never
    // from the reserved span. The 32-byte request skips the 16/8-byte edge
    // gaps and lands in the high tail; the following 8-byte request takes the
    // earliest fitting gap at [24,40).
    let normal = aligned_object(h, &[0x77u8; 32], 8, 0);
    let normal2 = aligned_object(h, &[0x78u8; 8], 8, 0);
    let n_loc = h.object(normal).unwrap().location;
    let n2_loc = h.object(normal2).unwrap().location;
    assert_eq!(n_loc.offset, 208);
    assert_eq!(n2_loc.offset, 24);
    assert!(disjoint_from(&window, n_loc));
    assert!(disjoint_from(&window, n2_loc));
    assert_eq!(h.space().reserved, 40);

    // Direct compaction rebuilds the packing around the reservation barrier;
    // the relocation audit must pass and the window must stay empty.
    let before = h.snapshot();
    let report = h.compact().unwrap();
    let after = h.snapshot();
    let audit = before.audit_relocation(&after, &report);
    assert!(audit.passed(), "relocation audit issues: {:?}", audit.issues);
    assert_eq!(h.window_lease(receipt.id).unwrap().range, window);
    for object in h.handles().map(|handle| h.object(handle).unwrap().location) {
        assert!(disjoint_from(&window, object), "object {object:?} entered {window:?}");
    }
    assert_eq!(h.byte_window(window.clone()).unwrap().reserved_bytes, window.len());
    h.verify().unwrap();

    // A second compaction (now a no-op-ish stable layout) still respects it.
    let before2 = h.snapshot();
    let report2 = h.compact().unwrap();
    let after2 = h.snapshot();
    assert!(before2.audit_relocation(&after2, &report2).passed());
    assert_eq!(h.window_lease(receipt.id).unwrap().range, window);
    h.verify().unwrap();
}

#[test]
fn full_compacting_collection_and_injected_fault_preserve_reservation() {
    let mut h = heap(96);
    let live = aligned_object(&mut h, b"live!!!!", 8, 0);
    h.add_root(live, None).unwrap();
    let _cross = aligned_object(&mut h, &[9u8; 24], 8, 0); // 8..32, outside W
    let receipt = h.reserve_window(WindowRequest::new(40, 16).aligned(8)).unwrap();
    assert_eq!(receipt.moved_count(), 0);
    let before_fault = h.snapshot();

    // An injected fault inside the compacting collection commits nothing:
    // snapshot (including the reservation) is unchanged.
    let fault = h.collect(
        CollectionOptions::full().compact().interrupted_at(FaultPoint::AfterLayout),
    );
    assert!(matches!(fault, Err(Error::Injected(FaultPoint::AfterLayout))));
    assert_eq!(h.snapshot(), before_fault);
    h.verify().unwrap();
    assert_eq!(h.window_lease(receipt.id).unwrap().range, 40..56);

    // A successful full compacting collection evacuates/retries around the
    // barrier and keeps the lease at the same address.
    let report = h.collect(CollectionOptions::full().compact()).unwrap();
    assert!(report.relocation.is_some());
    let after = h.snapshot();
    let audit = before_fault.audit_collection(&after, &report);
    assert!(audit.passed(), "collection audit issues: {:?}", audit.issues);
    assert_eq!(h.window_lease(receipt.id).unwrap().range, 40..56);
    for handle in h.handles() {
        let location = h.object(handle).unwrap().location;
        assert!(disjoint_from(&(40..56), location));
    }
    assert_eq!(h.bytes(live).unwrap(), b"live!!!!");
    h.verify().unwrap();
}

#[test]
fn holder_allocates_inside_window_and_tail_returns_to_normal_free_pool() {
    let mut h = heap(128);
    let prefix = aligned_object(&mut h, &[0x11u8; 16], 1, 0); // 0..16
    let receipt = h.reserve_window(WindowRequest::new(64, 32).aligned(8)).unwrap(); // 64..96
    assert_eq!(receipt.moved_count(), 0);
    let id = receipt.id;

    // Ordinary allocation stays below the window.
    let ordinary = aligned_object(&mut h, &[0x22u8; 40], 8, 0); // 16..56
    assert_eq!(h.object(ordinary).unwrap().location.offset, 16);

    // The holder's completion allocation lands at the window's aligned start.
    let held = h.allocate_window(id, Allocation::new(&[0xEEu8; 16], 0).aligned(8)).unwrap();
    let held_loc = h.object(held).unwrap().location;
    assert_eq!(held_loc.offset, 64);
    assert_eq!(held_loc.size, 16);
    assert_eq!(h.bytes(held).unwrap(), &[0xEEu8; 16]);

    // The lease is consumed exactly once.
    assert!(matches!(h.window_lease(id), Err(Error::UnknownWindow(_))));
    assert!(matches!(h.allocate_window(id, Allocation::new(b"x", 0)), Err(Error::UnknownWindow(_))));
    assert!(matches!(h.release_window(id), Err(Error::UnknownWindow(_))));

    // The unused tail [80,96) rejoins the free pool (coalesced with [96,128))
    // and is usable by an ordinary allocation at 80.
    let tail_alloc = aligned_object(&mut h, &[0x33u8; 48], 8, 0);
    assert_eq!(h.object(tail_alloc).unwrap().location.offset, 80);
    assert!(disjoint_from(&(64..80), h.object(tail_alloc).unwrap().location));
    assert_eq!(h.object(prefix).unwrap().location.offset, 0);
    h.verify().unwrap();
}

#[test]
fn holder_allocation_too_large_fails_without_consuming_window() {
    let mut h = heap(128);
    let _prefix = aligned_object(&mut h, &[1u8; 16], 8, 0);
    let receipt = h.reserve_window(WindowRequest::new(64, 16).aligned(8)).unwrap(); // 64..80
    let id = receipt.id;
    let before = h.snapshot();

    let error = h.allocate_window(id, Allocation::new(&[0xABu8; 32], 0).aligned(8));
    assert!(matches!(
        error,
        Err(Error::WindowAllocationTooLarge { id: actual, size: 32, alignment: 8, available: 16, .. })
            if actual == id
    ), "unexpected error: {error:?}");

    // The failed completion must not consume or release the lease and must not
    // bump revision or change any observable state.
    assert_eq!(h.snapshot(), before);
    assert_eq!(h.window_lease(id).unwrap().range, 64..80);
    h.verify().unwrap();

    // The holder can still actively release the window afterwards.
    h.release_window(id).unwrap();
    assert!(matches!(h.window_lease(id), Err(Error::UnknownWindow(_))));
    let view = h.byte_window(64..80).unwrap();
    assert_eq!(view.free_bytes, 16);
    assert_eq!(view.reserved_bytes, 0);
    h.verify().unwrap();
}

#[test]
fn release_window_returns_span_and_invalid_handles_change_nothing() {
    let mut h = heap(128);
    let _a = aligned_object(&mut h, &[7u8; 8], 8, 0);
    let receipt = h.reserve_window(WindowRequest::new(64, 24).aligned(8)).unwrap(); // 64..88
    let id = receipt.id;
    let held_snapshot = h.snapshot();

    // Unknown ids are rejected on both completion and release paths.
    let bogus = WindowId::from_value(999);
    assert!(matches!(h.release_window(bogus), Err(Error::UnknownWindow(actual)) if actual == bogus));
    assert!(matches!(
        h.allocate_window(bogus, Allocation::new(b"x", 0)),
        Err(Error::UnknownWindow(actual)) if actual == bogus
    ));

    // Failed calls leave the reserved state (and revision) untouched.
    assert_eq!(h.snapshot(), held_snapshot);
    assert_eq!(h.window_lease(id).unwrap().range, 64..88);

    // An independent runtime manages its own lease without touching this one.
    let mut other = heap(64);
    let other_receipt = other.reserve_window(WindowRequest::new(8, 8).aligned(8)).unwrap();
    assert_eq!(other_receipt.id, WindowId::from_value(1));
    assert_eq!(h.window_lease(id).unwrap().range, 64..88);
    other.release_window(other_receipt.id).unwrap();
    assert!(matches!(other.window_lease(other_receipt.id), Err(Error::UnknownWindow(_))));

    // Active release returns the whole span to the free pool.
    h.release_window(id).unwrap();
    assert!(matches!(h.release_window(id), Err(Error::UnknownWindow(_))));
    assert!(matches!(h.allocate_window(id, Allocation::new(b"x", 0)), Err(Error::UnknownWindow(_))));
    let after_release = h.snapshot();
    assert!(after_release.reservations.is_empty());
    let view = h.byte_window(64..88).unwrap();
    assert_eq!(view.free_bytes, 24);
    assert_eq!(view.reserved_bytes, 0);
    h.verify().unwrap();

    // The released span is observable as free and an ordinary allocation can
    // be served from the heap again.
    let fresh = aligned_object(&mut h, &[0x55u8; 24], 8, 0);
    let loc = h.object(fresh).unwrap().location;
    assert!(loc.offset + loc.size <= 128);
    assert_eq!(h.bytes(fresh).unwrap(), &[0x55u8; 24]);
    h.verify().unwrap();
}

#[test]
fn fixed_objects_crossing_and_inside_window_block_reservation_atomically() {
    let mut h = heap(128);
    // fixed_cross occupies 8..32 (24 bytes, 8-aligned); the requested window
    // 24..56 cuts through its right edge.
    let _prefix = aligned_object(&mut h, &[0u8; 8], 8, 0); // 0..8
    let fixed_cross = aligned_object(&mut h, &[0xC1u8; 24], 8, 0); // 8..32
    let movable_near = aligned_object(&mut h, &[0xD1u8; 8], 8, 0); // 32..40
    let pin_cross = h.pin(fixed_cross).unwrap();

    let before = h.snapshot();
    let error = h.reserve_window(WindowRequest::new(24, 32).aligned(8)); // 24..56
    match error {
        Err(Error::WindowBlocked { window, handle, location }) => {
            assert_eq!(window, 24..56);
            assert_eq!(handle, fixed_cross);
            assert_eq!(location.offset, 8);
        }
        other => panic!("expected WindowBlocked, got {other:?}"),
    }

    // No migration and no reservation may remain after the failure.
    assert_eq!(h.snapshot(), before);
    assert_eq!(h.window_leases().count(), 0);
    assert_eq!(h.object(fixed_cross).unwrap().location.offset, 8);
    assert_eq!(h.object(movable_near).unwrap().location.offset, 32);
    assert_eq!(h.bytes(fixed_cross).unwrap(), &[0xC1u8; 24]);
    assert_eq!(h.pin_info(pin_cross).unwrap().location.offset, 8);
    h.verify().unwrap();

    // A second window with a fixed object fully inside it is blocked too, even
    // when another pinned object exists elsewhere (multiple fixed objects).
    let fixed_inside = aligned_object(&mut h, &[0xC2u8; 16], 8, 0); // 40..56
    let pin_inside = h.pin(fixed_inside).unwrap();
    let before2 = h.snapshot();
    let error2 = h.reserve_window(WindowRequest::new(40, 16).aligned(8));
    assert!(matches!(error2, Err(Error::WindowBlocked { handle, .. }) if handle == fixed_inside));
    assert_eq!(h.snapshot(), before2);
    assert_eq!(h.window_leases().count(), 0);
    assert_eq!(h.pin_info(pin_cross).unwrap().location.offset, 8);
    assert_eq!(h.pin_info(pin_inside).unwrap().location.offset, 40);
    h.verify().unwrap();

    // Removing only the crossing pin leaves the fully-inside pin blocking the
    // same wider window, so the operation still fails atomically.
    h.unpin(pin_cross).unwrap();
    let still_blocked = h.reserve_window(WindowRequest::new(24, 32).aligned(8)); // 24..56
    assert!(matches!(
        still_blocked,
        Err(Error::WindowBlocked { handle, .. }) if handle == fixed_inside
    ));
    assert_eq!(h.window_leases().count(), 0);
    assert_eq!(h.object(fixed_cross).unwrap().location.offset, 8);

    // With both fixed objects unpinned, every intersecting object is movable
    // and the reservation succeeds, evacuating all three intersecting objects
    // (the former crossing pin, the near object, and the former inside pin).
    h.unpin(pin_inside).unwrap();
    let receipt = h.reserve_window(WindowRequest::new(24, 32).aligned(8)).unwrap();
    assert_eq!(receipt.range, 24..56);
    assert_eq!(receipt.moved.len(), 3);
    let moved_handles: std::collections::BTreeSet<Handle> =
        receipt.moved.iter().map(|m| m.handle).collect();
    assert!(moved_handles.contains(&fixed_cross));
    assert!(moved_handles.contains(&movable_near));
    assert!(moved_handles.contains(&fixed_inside));
    assert_eq!(h.window_lease(receipt.id).unwrap().range, 24..56);
    for handle in h.handles() {
        let location = h.object(handle).unwrap().location;
        assert!(disjoint_from(&(24..56), location));
    }
    assert_eq!(h.bytes(fixed_cross).unwrap(), &[0xC1u8; 24]);
    assert_eq!(h.bytes(fixed_inside).unwrap(), &[0xC2u8; 16]);
    h.verify().unwrap();
}

#[test]
fn evacuation_that_cannot_find_external_room_fails_atomically() {
    let mut h = heap(64);
    // One large movable object spans almost the whole heap [0,56); the only
    // free bytes [56,64) lie outside the requested window [8,40). Relocating
    // the 56-byte object outside the window is impossible.
    let big = aligned_object(&mut h, &[0x7Fu8; 56], 1, 0);
    assert_eq!(h.object(big).unwrap().location.offset, 0);
    let before = h.snapshot();

    let error = h.reserve_window(WindowRequest::new(8, 32).aligned(8)); // 8..40
    let expected = match error {
        Err(Error::WindowEvacuationFull { window, required, free_outside }) => {
            (window, required, free_outside)
        }
        other => panic!("expected WindowEvacuationFull, got {other:?}"),
    };
    assert_eq!(expected, (8..40, 56, 8usize));

    assert_eq!(h.snapshot(), before);
    assert_eq!(h.window_leases().count(), 0);
    assert_eq!(h.object(big).unwrap().location.offset, 0);
    assert_eq!(h.bytes(big).unwrap(), &[0x7Fu8; 56]);
    h.verify().unwrap();
}

#[test]
fn malformed_and_overlapping_requests_are_rejected_without_state_change() {
    let mut h = heap(128);
    let _obj = aligned_object(&mut h, &[1u8; 8], 8, 0);

    assert!(matches!(h.reserve_window(WindowRequest::new(0, 0)), Err(Error::InvalidSize(0))));
    assert!(matches!(
        h.reserve_window(WindowRequest::new(0, 16).aligned(3)),
        Err(Error::InvalidAlignment(3))
    ));
    assert!(matches!(
        h.reserve_window(WindowRequest::new(41, 16).aligned(8)),
        Err(Error::WindowUnalignedStart { start: 41, alignment: 8 })
    ));
    assert!(matches!(
        h.reserve_window(WindowRequest::new(200, 16).aligned(8)),
        Err(Error::WindowRangeOutOfBounds { .. })
    ));
    assert_eq!(h.window_leases().count(), 0);
    h.verify().unwrap();

    let first = h.reserve_window(WindowRequest::new(64, 32).aligned(8)).unwrap();
    let before_overlap = h.snapshot();
    let overlapping = h.reserve_window(WindowRequest::new(80, 16).aligned(8)); // 80..96 overlaps 64..96
    assert!(matches!(
        overlapping,
        Err(Error::WindowOverlapsReservation { requested, existing, id })
            if requested == (80..96) && existing == (64..96) && id == first.id
    ));
    assert_eq!(h.snapshot(), before_overlap);
    assert_eq!(h.window_leases().count(), 1);

    // A disjoint second reservation is accepted and both coexist.
    let second = h.reserve_window(WindowRequest::new(96, 16).aligned(8)).unwrap();
    assert_eq!(h.window_leases().count(), 2);
    assert_ne!(first.id, second.id);
    h.verify().unwrap();

    // Compaction treats both windows as barriers.
    let before_compact = h.snapshot();
    let report = h.compact().unwrap();
    let after = h.snapshot();
    assert!(before_compact.audit_relocation(&after, &report).passed(), "{:?}", report);
    assert_eq!(h.window_lease(first.id).unwrap().range, 64..96);
    assert_eq!(h.window_lease(second.id).unwrap().range, 96..112);
    for handle in h.handles() {
        let location = h.object(handle).unwrap().location;
        assert!(disjoint_from(&(64..96), location));
        assert!(disjoint_from(&(96..112), location));
    }
    h.verify().unwrap();
}

#[test]
fn evacuation_preserves_old_to_young_remembered_edges_and_minor_retention() {
    // promotion_age = 1: one young cycle promotes the rooted owner to Old.
    let mut h = Runtime::new(Config { capacity: 160, promotion_age: 1, max_edge_slots: 64 }).unwrap();
    let owner = aligned_object(&mut h, &[0x11u8; 16], 8, 1); // 0..16
    let root = h.add_root(owner, None).unwrap();
    h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(h.object(owner).unwrap().generation, Generation::Old);
    h.remove_root(root).unwrap();

    // Young child at 16..24 linked from the (now unrooted) Old owner; the
    // write barrier records the old-to-young slot.
    let child = aligned_object(&mut h, &[0x22u8; 8], 8, 0); // 16..24
    h.set_edge(owner, 0, Some(child)).unwrap();
    assert_eq!(h.remembered_edges().count(), 1);

    // Reserve W = 16..32, which contains the child and abuts the owner. The
    // child is evacuated to [32,40); the owner stays at 0..16.
    let receipt = h.reserve_window(WindowRequest::new(16, 16).aligned(8)).unwrap();
    assert_eq!(receipt.moved.len(), 1);
    assert_eq!(receipt.moved[0].handle, child);
    assert_eq!(h.object(owner).unwrap().location.offset, 0);
    assert_eq!(h.object(child).unwrap().location.offset, 32);
    assert_eq!(h.edge(owner, 0).unwrap(), Some(child));
    assert_eq!(h.remembered_edges().next().unwrap().target, child);
    h.verify().unwrap();
    assert!(h.snapshot().invariants().is_empty());

    // A minor collection treats the Old owner as a seed; the remembered edge
    // keeps the relocated child alive and the audit agrees.
    let before = h.snapshot();
    let report = h.collect(CollectionOptions::young()).unwrap();
    let after = h.snapshot();
    assert!(before.audit_collection(&after, &report).passed(), "{:?}", report);
    assert!(h.contains(child));
    assert_eq!(h.bytes(child).unwrap(), &[0x22u8; 8]);
    assert_eq!(h.window_lease(receipt.id).unwrap().range, 16..32);
    h.verify().unwrap();
}

#[test]
fn receipt_is_accepted_as_the_lease_handle() {
    let mut h = heap(64);
    let receipt = h.reserve_window(WindowRequest::new(16, 16).aligned(8)).unwrap();
    // A reference to the receipt works as the lease identity.
    let held = h.allocate_window(&receipt, Allocation::new(&[1u8; 8], 0).aligned(8)).unwrap();
    assert_eq!(h.object(held).unwrap().location.offset, 16);
    // The receipt was consumed by the allocation; releasing it now is an
    // invalid/stale handle and must not touch anything.
    assert!(matches!(h.release_window(receipt), Err(Error::UnknownWindow(_))));
    h.verify().unwrap();
}

#[test]
fn convenience_constructors_and_aliases_share_the_same_guarantees() {
    let mut h = heap(128);
    // Direct-args constructor with an explicit aligned window.
    let r1 = h.reserve_aligned_window(32, 16, 8).unwrap();
    assert_eq!(r1.range, 32..48);
    assert_eq!(h.window_lease(r1.id).unwrap().alignment, 8);

    // Shape-based constructor picks a real first-fit address.
    let r2 = h.reserve_aligned(24, 8).unwrap();
    assert_eq!(r2.range.start % 8, 0);
    assert_eq!(r2.range.len(), 24);

    // Alias methods resolve to the same state machine.
    h.release_reservation(r1.id).unwrap();
    let handle = h.allocate_in_window(r2.id, Allocation::new(&[0x99u8; 24], 0).aligned(8)).unwrap();
    assert_eq!(h.object(handle).unwrap().location.offset, r2.range.start);
    assert!(matches!(h.release(r2.id), Err(Error::UnknownWindow(_)))); // consumed by allocation
    h.verify().unwrap();
}
