//! Deterministic randomized sweep over window reservations.
//!
//! The hand-written proofs in `window_reservation.rs` cover the required
//! scenarios exactly; this stress test exercises many layouts to shake out
//! ordering, alignment and atomicity edge cases. No external rand crate is
//! used: a small deterministic LCG drives every choice.

use heapfuse::{
    Allocation, CollectionOptions, Config, Error, Handle, Runtime, WindowRequest,
};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn range(&mut self, len: usize) -> usize {
        (self.next() as usize) % len.max(1)
    }
}

fn make_heap(capacity: usize) -> Runtime {
    Runtime::new(Config { capacity, promotion_age: 2, max_edge_slots: 256 }).unwrap()
}

#[test]
fn randomized_windows_keep_invariants_and_are_atomic() {
    let mut rng = Lcg(0xDEAD_BEEF_CAFE_BABE);
    let alignments = [1usize, 2, 4, 8, 16];
    let mut successes = 0usize;
    let mut completed = 0usize;
    let mut released = 0usize;
    let mut failed_attempts = 0usize;

    for seed in 0..240u64 {
        let capacity = [64usize, 96, 128, 160, 200, 256][rng.range(6)];
        let mut h = make_heap(capacity);
        let mut handles = Vec::new();
        let object_count = 1 + rng.range(14);
        for _ in 0..object_count {
            let size = 1 + rng.range(40);
            let alignment = alignments[rng.range(alignments.len())];
            let bytes = vec![(seed as u8).wrapping_add(handles.len() as u8); size];
            match h.allocate(Allocation::new(&bytes, rng.range(4)).aligned(alignment)) {
                Ok(handle) => handles.push(handle),
                // Heap may fill; stop adding objects.
                Err(Error::OutOfSpace { .. }) => break,
                Err(other) => panic!("unexpected allocation error: {other:?}"),
            }
        }

        // Pin up to three random live objects (multiple fixed objects).
        let mut pinned: Vec<(heapfuse::PinId, Handle)> = Vec::new();
        for _ in 0..rng.range(4) {
            if let Some(&handle) = handles.get(rng.range(handles.len().max(1))) {
                let already = pinned.iter().any(|(_, pinned_handle)| *pinned_handle == handle);
                if h.contains(handle) && !already {
                    if let Ok(pin) = h.pin(handle) {
                        pinned.push((pin, handle));
                    }
                }
            }
        }

        // Choose an aligned window, sometimes deliberately around objects.
        let alignment = alignments[rng.range(alignments.len())];
        let size = 8 + rng.range(56);
        let max_start = capacity.saturating_sub(size);
        let start = if alignment == 1 {
            rng.range(max_start + 1)
        } else {
            let raw = rng.range(max_start + 1);
            (raw / alignment) * alignment
        };
        if start + size > capacity {
            continue;
        }
        let request = WindowRequest::new(start, size).aligned(alignment);
        let before = h.snapshot();

        let receipt = match h.reserve_window(request) {
            Ok(receipt) => receipt,
            Err(error) => {
                // Every failure class must leave the heap exactly as before and
                // install no lease.
                assert!(
                    matches!(
                        error,
                        Error::WindowBlocked { .. }
                            | Error::WindowEvacuationFull { .. }
                            | Error::WindowOverlapsReservation { .. }
                            | Error::WindowRangeOutOfBounds { .. }
                            | Error::WindowUnalignedStart { .. }
                            | Error::InvalidSize(_)
                            | Error::InvalidAlignment(_)
                            | Error::OutOfSpace { .. }
                    ),
                    "seed {seed}: unexpected reserve error {error:?}"
                );
                assert_eq!(h.snapshot(), before, "seed {seed}: failed reserve mutated heap");
                assert_eq!(h.window_leases().count(), 0, "seed {seed}: failed reserve leaked lease");
                h.verify().unwrap();
                failed_attempts += 1;
                continue;
            }
        };
        successes += 1;

        // Successful reservation: strong invariants.
        h.verify().unwrap();
        assert_eq!(receipt.range, start..start + size, "seed {seed}");
        assert_eq!(h.space().reserved, size, "seed {seed}");
        let after_reserve = h.snapshot();
        assert!(after_reserve.invariants().is_empty(), "seed {seed}: {:?}", after_reserve.invariants());

        // Every pre-existing object survives with identical bytes and edges;
        // no object may intersect the window.
        for &handle in &handles {
            let before_image = &before.objects[&handle];
            let after_image = &after_reserve.objects[&handle];
            assert_eq!(before_image.bytes, after_image.bytes, "seed {seed} handle {handle} bytes");
            assert_eq!(before_image.edges, after_image.edges, "seed {seed} handle {handle} edges");
            let location = after_image.info.location;
            assert!(
                location.offset + location.size <= start || start + size <= location.offset,
                "seed {seed}: object {handle} at {location:?} intersects {start}..{}",
                start + size
            );
        }
        // Pinned objects must be exactly where they were.
        for &(_, handle) in &pinned {
            assert_eq!(
                h.object(handle).unwrap().location,
                before.objects[&handle].info.location,
                "seed {seed}: pinned {handle} moved"
            );
        }

        // Direct compaction and a full compacting collection both respect it.
        let compact_before = h.snapshot();
        let report = h.compact().unwrap();
        let post_compact = h.snapshot();
        let compact_audit = compact_before.audit_relocation(&post_compact, &report);
        assert!(compact_audit.passed(), "seed {seed} compact audit issues: {:?}", compact_audit.issues);
        assert_eq!(h.window_lease(receipt.id).unwrap().range, start..start + size);
        for handle in h.handles() {
            let location = h.object(handle).unwrap().location;
            assert!(
                location.offset + location.size <= start || start + size <= location.offset,
                "seed {seed}: compact moved {handle} into window"
            );
        }
        h.verify().unwrap();

        let _ = h.collect(CollectionOptions::full().compact()).unwrap();
        assert_eq!(h.window_lease(receipt.id).unwrap().range, start..start + size);
        for handle in h.handles() {
            let location = h.object(handle).unwrap().location;
            assert!(
                location.offset + location.size <= start || start + size <= location.offset,
                "seed {seed}: collect moved {handle} into window"
            );
        }
        h.verify().unwrap();

        // Holder either completes with a fitting aligned allocation (exactly at
        // the window start when using the window alignment) or releases.
        if rng.range(2) == 0 {
            let alloc_size = 1 + rng.range(size);
            let held = h
                .allocate_window(
                    receipt.id,
                    Allocation::new(&vec![0x5Au8; alloc_size], 0).aligned(alignment),
                )
                .expect("seed {seed}: completion fits");
            let location = h.object(held).unwrap().location;
            assert_eq!(location.offset, start, "seed {seed}: completion not at window start");
            assert!(location.offset + location.size <= start + size);
            assert_eq!(h.bytes(held).unwrap(), &vec![0x5Au8; alloc_size]);
            assert!(matches!(h.window_lease(receipt.id), Err(Error::UnknownWindow(_))));
            completed += 1;
        } else {
            h.release_window(receipt.id).unwrap();
            assert!(matches!(h.window_lease(receipt.id), Err(Error::UnknownWindow(_))));
            released += 1;
        }
        h.verify().unwrap();
    }

    // The sweep must actually exercise both the success and failure paths.
    assert!(successes >= 40, "only {successes} successful reservations");
    assert!(failed_attempts >= 1, "no failed reservation paths were exercised");
    assert_eq!(completed + released, successes);
}
