//! Incremental (segmented) major collection.
//!
//! These tests exercise the host contract of the open marking cycle:
//! bounded per-step edge work, mutator interleaving, exact commit semantics,
//! and quiet cancellation.

use heapfuse::{
    Allocation, Batch, CollectionKind, CollectionOptions, Config, Error, Handle, Runtime,
};

fn heap(capacity: usize) -> Runtime {
    Runtime::new(Config { capacity, promotion_age: 2, max_edge_slots: 4096 }).unwrap()
}

fn object(runtime: &mut Runtime, bytes: &[u8], slots: usize) -> Handle {
    runtime.allocate(Allocation::new(bytes, slots)).unwrap()
}

/// Drive an open cycle to the drained marker state using a fixed budget.
fn drain(runtime: &mut Runtime, budget: usize) {
    for _ in 0..10_000 {
        let progress = runtime.mark_step(budget).unwrap();
        assert!(progress.slots_scanned <= budget);
        if progress.complete {
            return;
        }
    }
    panic!("incremental marker did not converge");
}

/// Two independent heaps run the same logical scenario. The incremental one
/// must finish in exactly the state of a plain full collection at commit time.
fn assert_matches_full_collection(incremental: &Runtime, full: &Runtime) {
    let lhs = incremental.snapshot();
    let rhs = full.snapshot();
    // Identical reachability, edges, payloads, roots, weak entries, and free
    // layout. Handles include reuse stamps, so identity reuse matches too.
    assert_eq!(lhs.objects, rhs.objects);
    assert_eq!(lhs.roots, rhs.roots);
    assert_eq!(lhs.pins, rhs.pins);
    assert_eq!(lhs.weak, rhs.weak);
    assert_eq!(lhs.remembered, rhs.remembered);
    assert_eq!(lhs.free, rhs.free);
    assert_eq!(
        lhs.fragmentation().unwrap().stats,
        rhs.fragmentation().unwrap().stats
    );
}

#[test]
fn high_fanout_object_pauses_mid_scan_and_resumes() {
    let mut h = heap(4096);
    let owner = object(&mut h, b"owner", 8);
    h.add_root(owner, None).unwrap();
    let leaves: Vec<Handle> = (0..8).map(|i| object(&mut h, &[i as u8], 0)).collect();
    for (slot, leaf) in leaves.iter().enumerate() {
        h.set_edge(owner, slot, Some(*leaf)).unwrap();
    }

    let start = h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    assert_eq!(start.marked_objects, 1);
    assert_eq!(start.gray_objects, 1);

    // Budget smaller than the owner's eight slots: the owner parks mid
    // fan-out with cursor 3, and no step ever exceeds its edge-slot budget.
    let first = h.mark_step(3).unwrap();
    assert_eq!(first.slots_scanned, 3);
    assert_eq!(first.work.traced_slots, 3);
    assert!(!first.complete);
    assert!(first.gray_objects >= 1, "the owner is parked mid fan-out");

    // With a budget of one, every step reads exactly one owner slot: the
    // single high-fanout object spans many tiny segments instead of one burst.
    let mut h = heap(4096);
    let owner = object(&mut h, b"owner", 8);
    h.add_root(owner, None).unwrap();
    let leaves: Vec<Handle> = (0..8).map(|i| object(&mut h, &[i as u8], 0)).collect();
    for (slot, leaf) in leaves.iter().enumerate() {
        h.set_edge(owner, slot, Some(*leaf)).unwrap();
    }
    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    let mut one_slot_steps = 0;
    loop {
        let progress = h.mark_step(1).unwrap();
        assert!(progress.slots_scanned <= 1);
        if progress.complete {
            break;
        }
        one_slot_steps += 1;
        assert!(h.incremental_progress().unwrap().gray_objects >= 1);
    }
    assert!(one_slot_steps >= 8, "the eight-slot object needed its own segments");

    let report = h.commit_incremental_collection().unwrap();
    assert_eq!(report.kind, CollectionKind::Full);
    assert!(h.contains(owner));
    for leaf in &leaves {
        assert!(h.contains(*leaf));
    }
    h.verify().unwrap();
    assert!(report.mark_work.incremental_steps >= 8);
}

#[test]
fn edge_edit_to_a_scanned_object_rescans_it_and_keeps_new_chain() {
    let mut h = heap(512);
    let owner = object(&mut h, b"owner", 2);
    h.add_root(owner, None).unwrap();
    let old_child = object(&mut h, b"old", 0);
    h.set_edge(owner, 0, Some(old_child)).unwrap();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    drain(&mut h, usize::MAX);
    let drained = h.incremental_progress().unwrap();
    assert!(drained.complete);
    assert!(h.contains(old_child));

    // The owner is black. A new chain linked into it after the scan must be
    // picked up by the rescan barrier instead of dying at commit.
    let mid = object(&mut h, b"mid", 1);
    let leaf = object(&mut h, b"leaf", 0);
    h.set_edge(mid, 0, Some(leaf)).unwrap();
    let mut batch = Batch::new();
    batch.link(owner, 1, Some(mid));
    h.apply_batch(&batch).unwrap();

    let dirty = h.incremental_progress().unwrap();
    assert_eq!(dirty.dirty_objects, 1);
    assert!(!dirty.complete);

    let step = h.mark_step(usize::MAX).unwrap();
    assert!(step.complete);
    assert_eq!(step.work.rescanned_objects, 1);
    assert!(step.marked_objects >= 4);

    let before = h.snapshot();
    let report = h.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(h.contains(mid) && h.contains(leaf) && h.contains(owner));
    h.verify().unwrap();
}

#[test]
fn root_removal_mid_cycle_retires_the_disconnected_object_at_commit() {
    let mut h = heap(256);
    let keep = object(&mut h, b"keep", 0);
    let doomed_owner = object(&mut h, b"doomed", 1);
    let doomed_leaf = object(&mut h, b"leaf", 0);
    h.set_edge(doomed_owner, 0, Some(doomed_leaf)).unwrap();
    let keep_root = h.add_root(keep, None).unwrap();
    let doomed_root = h.add_root(doomed_owner, None).unwrap();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    drain(&mut h, 2);
    assert!(h.incremental_progress().unwrap().complete);
    assert!(h.contains(doomed_owner) && h.contains(doomed_leaf));

    // Withdraw the only strong path while the cycle is still open.
    h.remove_root(doomed_root).unwrap();
    assert!(h.incremental_progress().unwrap().roots_dirty);
    drain(&mut h, 2);

    let before = h.snapshot();
    let report = h.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(h.contains(keep));
    assert!(!h.contains(doomed_owner));
    assert!(!h.contains(doomed_leaf));
    assert_eq!(report.retired, vec![doomed_owner, doomed_leaf]);
    assert_eq!(h.root(keep_root).unwrap().target, keep);
    h.verify().unwrap();
}

#[test]
fn cancellation_publishes_nothing_and_the_next_normal_collection_works() {
    let mut h = heap(256);
    let live = object(&mut h, b"live", 0);
    let dead = object(&mut h, b"dead", 0);
    let weak = h.downgrade(dead).unwrap();
    let root = h.add_root(live, None).unwrap();
    let before = h.snapshot();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    h.mark_step(1).unwrap();
    h.mark_step(1).unwrap();
    h.cancel_incremental_collection().unwrap();

    // No retirement, no weak invalidation, no revision or collection advance.
    assert_eq!(h.snapshot(), before);
    assert_eq!(h.weak_target(weak).unwrap(), Some(dead));
    assert_eq!(h.collection_number(), before.collection);
    h.verify().unwrap();

    // Cancelling twice and marking without a cycle are host errors, not state.
    assert!(matches!(
        h.cancel_incremental_collection(),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(h.mark_step(1), Err(Error::InvalidConfig(_))));

    // A subsequent ordinary full collection runs exactly as normal.
    let report = h.collect(CollectionOptions::full()).unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(!h.contains(dead));
    assert_eq!(h.weak_target(weak).unwrap(), None);
    assert_eq!(h.root(root).unwrap().target, live);
}

#[test]
fn failed_batch_and_pure_byte_writes_never_move_the_marking_basis() {
    let mut h = heap(256);
    let owner = object(&mut h, b"owner", 2);
    let child = object(&mut h, b"child", 0);
    h.add_root(owner, None).unwrap();
    h.set_edge(owner, 0, Some(child)).unwrap();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    drain(&mut h, 4);
    let baseline = h.incremental_progress().unwrap();
    assert!(baseline.complete);
    let traced = baseline.work.traced_slots;

    // A rejected batch validates before mutating: marker work is untouched.
    let mut rejected = Batch::new();
    rejected
        .link(owner, 1, Some(child))
        .write(owner, usize::MAX, &[1][..]);
    assert!(matches!(h.apply_batch(&rejected), Err(Error::BytesOutOfBounds { .. })));
    let after_reject = h.incremental_progress().unwrap();
    assert_eq!(after_reject.work.traced_slots, traced);
    assert_eq!(after_reject.dirty_objects, 0);

    // Repeated pure byte writes carry no edges and must not force a rescan.
    for byte in 1..=10u8 {
        h.write(owner, 0, &[byte]).unwrap();
    }
    h.write(child, 0, b"Z").unwrap();
    let after_writes = h.incremental_progress().unwrap();
    assert_eq!(after_writes.work.traced_slots, traced);
    assert_eq!(after_writes.work.rescanned_objects, 0);
    assert!(after_writes.complete);
    assert_eq!(h.bytes(owner).unwrap(), &[10, b'w', b'n', b'e', b'r']);

    // A committed edge edit, by contrast, does dirty the black source.
    h.set_edge(owner, 1, Some(child)).unwrap();
    assert_eq!(h.incremental_progress().unwrap().dirty_objects, 1);
    drain(&mut h, 4);

    let before = h.snapshot();
    let report = h.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    h.verify().unwrap();
}

#[test]
fn interleaved_mutations_leave_a_result_identical_to_a_full_collection() {
    // Same graph and same interleaved mutation script on two heaps.
    let script = |h: &mut Runtime| -> (Handle, Handle, Handle) {
        let a = object(h, b"aaaa", 2);
        let b = object(h, b"bb", 1);
        let c = object(h, b"ccc", 0);
        h.add_root(a, None).unwrap();
        h.set_edge(a, 0, Some(b)).unwrap();
        (a, b, c)
    };

    let mut incremental = heap(1024);
    let (ia, ib, ic) = script(&mut incremental);
    let mut plain = heap(1024);
    let (pa, pb, pc) = script(&mut plain);

    incremental.begin_incremental_collection(CollectionOptions::full()).unwrap();
    incremental.mark_step(1).unwrap();

    // Interleaved: detach b from a, attach c, mutate bytes, allocate a newcomer.
    incremental.set_edge(ia, 0, None).unwrap();
    incremental.set_edge(ia, 1, Some(ic)).unwrap();
    incremental.write(ic, 0, b"C").unwrap();
    let newcomer = object(&mut incremental, b"new", 0);
    incremental.add_root(newcomer, None).unwrap();
    plain.set_edge(pa, 0, None).unwrap();
    plain.set_edge(pa, 1, Some(pc)).unwrap();
    plain.write(pc, 0, b"C").unwrap();
    let plain_newcomer = object(&mut plain, b"new", 0);
    plain.add_root(plain_newcomer, None).unwrap();

    incremental.mark_step(1).unwrap();
    // Re-root b: it survives again through a brand-new root added mid-cycle.
    let b_root = incremental.add_root(ib, None).unwrap();
    let _ = plain.add_root(pb, None).unwrap();
    drain(&mut incremental, 1);

    let before = incremental.snapshot();
    let report = incremental.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&incremental.snapshot(), &report).passed());
    let plain_before = plain.snapshot();
    let full_report = plain.collect(CollectionOptions::full()).unwrap();
    assert!(plain_before.audit_collection(&plain.snapshot(), &full_report).passed());

    assert_matches_full_collection(&incremental, &plain);
    assert!(incremental.contains(ib)); // re-rooted
    assert!(incremental.contains(ic) && incremental.contains(newcomer));
    assert_eq!(incremental.root(b_root).unwrap().target, ib);
    incremental.verify().unwrap();
}

#[test]
fn commit_equivalence_holds_with_compaction_and_weak_events() {
    let mut h = heap(512);
    let live = object(&mut h, b"live", 0);
    let dead = object(&mut h, b"dead", 0);
    let weak = h.downgrade(dead).unwrap();
    h.add_root(live, None).unwrap();

    h.begin_incremental_collection(CollectionOptions::full().compact()).unwrap();
    drain(&mut h, 2);
    // Mutate after the scan: weak target must only clear at commit.
    h.write(live, 0, b"L").unwrap();
    assert_eq!(h.weak_target(weak).unwrap(), Some(dead), "no early weak invalidation");
    let before = h.snapshot();
    let report = h.commit_incremental_collection().unwrap();

    assert!(report.relocation.is_some());
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(!h.contains(dead));
    assert_eq!(h.weak_target(weak).unwrap(), None);
    assert_eq!(report.weak_cleared.len(), 1);
    assert_eq!(h.bytes(live).unwrap(), b"Live");
    h.verify().unwrap();
}

#[test]
fn injected_fault_at_commit_keeps_the_cycle_and_retry_succeeds() {
    let mut h = heap(256);
    let live = object(&mut h, b"live", 0);
    let dead = object(&mut h, b"dead", 0);
    h.add_root(live, None).unwrap();
    let before = h.snapshot();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    drain(&mut h, 2);

    let faulted = CollectionOptions::full().interrupted_at(heapfuse::FaultPoint::BeforePublish);
    h.cancel_incremental_collection().unwrap();
    h.begin_incremental_collection(faulted).unwrap();
    drain(&mut h, 2);
    assert_eq!(
        h.commit_incremental_collection(),
        Err(Error::Injected(heapfuse::FaultPoint::BeforePublish))
    );
    // Nothing published; the cycle is still open and can be retried.
    assert_eq!(h.snapshot(), before);
    assert!(h.incremental_progress().is_ok());
    assert!(h.contains(dead));

    h.cancel_incremental_collection().unwrap();
    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    drain(&mut h, 2);
    let report = h.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(!h.contains(dead));
    h.verify().unwrap();
}

#[test]
fn ordinary_collections_and_redundant_begins_are_rejected_while_open() {
    let mut h = heap(128);
    let a = object(&mut h, b"a", 0);
    h.add_root(a, None).unwrap();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    assert!(matches!(
        h.begin_incremental_collection(CollectionOptions::full()),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(
        h.collect(CollectionOptions::full()),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(
        h.collect(CollectionOptions::young()),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(h.compact(), Err(Error::InvalidConfig(_))));
    assert!(matches!(h.mark_step(0), Err(Error::InvalidConfig(_))));

    h.cancel_incremental_collection().unwrap();
    // Young collections are not eligible for segmented marking.
    assert!(matches!(
        h.begin_incremental_collection(CollectionOptions::young()),
        Err(Error::InvalidConfig(_))
    ));
    // And ordinary collection works again immediately.
    let report = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(report.retired, Vec::<Handle>::new());
}

/// Tiny deterministic PRNG so the stress run is reproducible without helpers.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() as usize) % bound
    }
}

#[test]
fn random_interleavings_match_a_full_collection_at_every_commit() {
    let capacity = 4096;
    let slots = 4;
    for seed in 1..=40u64 {
        let mut incremental = heap(capacity);
        let mut reference = heap(capacity);
        let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1));

        // Seed both heaps with the same small rooted graph.
        let mut live: Vec<Handle> = Vec::new();
        for _ in 0..6 {
            let a = object(&mut incremental, b"obj", slots);
            let b = object(&mut reference, b"obj", slots);
            assert_eq!(a, b);
            live.push(a);
        }
        for (index, handle) in live.iter().enumerate() {
            incremental.add_root(*handle, None).unwrap();
            reference.add_root(*handle, None).unwrap();
            let target = live[(index + 1) % live.len()];
            incremental.set_edge(*handle, 0, Some(target)).unwrap();
            reference.set_edge(*handle, 0, Some(target)).unwrap();
        }

        incremental
            .begin_incremental_collection(CollectionOptions::full())
            .unwrap();

        // Mutate and mark in a random order, mirroring every change on both.
        for _ in 0..60 {
            match rng.below(5) {
                0 => {
                    let budget = 1 + rng.below(3);
                    let progress = incremental.mark_step(budget).unwrap();
                    assert!(progress.slots_scanned <= budget);
                }
                1 => {
                    let source = live[rng.below(live.len())];
                    let slot = rng.below(slots);
                    let target = if rng.below(2) == 0 {
                        Some(live[rng.below(live.len())])
                    } else {
                        None
                    };
                    incremental.set_edge(source, slot, target).unwrap();
                    reference.set_edge(source, slot, target).unwrap();
                }
                2 => {
                    let handle = live[rng.below(live.len())];
                    let value = (rng.next() % 256) as u8;
                    incremental.write(handle, 0, &[value]).unwrap();
                    reference.write(handle, 0, &[value]).unwrap();
                }
                3 => {
                    let newcomer = object(&mut incremental, b"new", slots);
                    let mirrored = object(&mut reference, b"new", slots);
                    assert_eq!(newcomer, mirrored);
                    live.push(newcomer);
                    if rng.below(2) == 0 {
                        incremental.add_root(newcomer, None).unwrap();
                        reference.add_root(newcomer, None).unwrap();
                    } else {
                        let parent = live[rng.below(live.len())];
                        let slot = 1 + rng.below(slots - 1);
                        incremental.set_edge(parent, slot, Some(newcomer)).unwrap();
                        reference.set_edge(parent, slot, Some(newcomer)).unwrap();
                    }
                }
                _ => {
                    // Withdraw a root on both heaps; skip once none remain.
                    let root_count = incremental.root_entries().count();
                    if root_count == 0 {
                        continue;
                    }
                    let id = incremental
                        .root_entries()
                        .nth(rng.below(root_count))
                        .unwrap()
                        .id;
                    incremental.remove_root(id).unwrap();
                    let mirrored = reference
                        .root_entries()
                        .find(|entry| entry.id == id)
                        .unwrap()
                        .id;
                    reference.remove_root(mirrored).unwrap();
                }
            }
        }

        drain(&mut incremental, 1 + rng.below(4));
        let before = incremental.snapshot();
        let report = incremental.commit_incremental_collection().unwrap();
        assert!(before.audit_collection(&incremental.snapshot(), &report).passed(), "seed {seed}");

        let ref_before = reference.snapshot();
        let ref_report = reference.collect(CollectionOptions::full()).unwrap();
        assert!(
            ref_before.audit_collection(&reference.snapshot(), &ref_report).passed(),
            "seed {seed}"
        );
        assert_matches_full_collection(&incremental, &reference);
        incremental.verify().unwrap();
    }
}

#[test]
fn empty_heap_and_cycle_graphs_commit_exactly() {
    // No objects at all: begin, step, commit all succeed with an empty live set.
    let mut h = heap(128);
    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    let progress = h.mark_step(4).unwrap();
    assert!(progress.complete);
    let report = h.commit_incremental_collection().unwrap();
    assert!(report.retired.is_empty() && report.traced.is_empty());
    h.verify().unwrap();

    // Self-loop and a two-object unreachable cycle.
    let mut h = heap(256);
    let looper = object(&mut h, b"loop", 1);
    h.set_edge(looper, 0, Some(looper)).unwrap();
    h.add_root(looper, None).unwrap();
    let a = object(&mut h, b"a", 1);
    let b = object(&mut h, b"b", 1);
    h.set_edge(a, 0, Some(b)).unwrap();
    h.set_edge(b, 0, Some(a)).unwrap();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    drain(&mut h, 1);
    let before = h.snapshot();
    let report = h.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(h.contains(looper));
    assert!(!h.contains(a) && !h.contains(b));
    h.verify().unwrap();
}

#[test]
fn commit_without_any_step_is_still_an_exact_full_collection() {
    let mut h = heap(128);
    let live = object(&mut h, b"live", 0);
    let dead = object(&mut h, b"dead", 0);
    h.add_root(live, None).unwrap();

    h.begin_incremental_collection(CollectionOptions::full()).unwrap();
    // Never call mark_step: the commit remark alone determines liveness.
    let before = h.snapshot();
    let report = h.commit_incremental_collection().unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    assert!(h.contains(live) && !h.contains(dead));
    assert!(report.mark_work.incremental_steps >= 1, "remark runs through the segmented engine");
    h.verify().unwrap();
}
