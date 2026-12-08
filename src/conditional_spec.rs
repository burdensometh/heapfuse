//! End-to-end semantics for conditional references and the independent
//! snapshot graph oracle. These tests exercise the public API only.

use crate::{
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits, ReceiptIssue},
    Allocation, CollectionKind, CollectionOptions, Config, Handle, Runtime,
};

fn heap(capacity: usize, promotion_age: u32) -> Runtime {
    Runtime::new(Config { capacity, promotion_age, max_edge_slots: 64 }).unwrap()
}

fn object(h: &mut Runtime, bytes: &[u8], slots: usize) -> Handle {
    h.allocate(Allocation::new(bytes, slots)).unwrap()
}

fn full() -> CollectionOptions {
    CollectionOptions::full()
}

fn audit_ok(h: &mut Runtime, before: &crate::inspection::Snapshot, report: &crate::CollectionReport) {
    let after = h.snapshot();
    let audit = before.audit_collection(&after, report);
    assert!(audit.passed(), "audit issues: {:?}", audit.issues);
    h.verify().unwrap();
}

#[test]
fn conditional_retains_value_when_holder_and_key_are_rooted() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"holder", 0);
    let key = object(&mut h, b"key", 0);
    let value = object(&mut h, b"the-value-payload", 0);
    h.add_root(holder, None).unwrap();
    h.add_root(key, None).unwrap();
    let cid = h.register_conditional(holder, key, value).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();

    assert!(report.retired.is_empty(), "{:?}", report.retired);
    assert_eq!(report.conditional_cleared.len(), 0);
    assert!(h.contains(value));
    assert_eq!(h.bytes(value).unwrap(), b"the-value-payload");
    assert_eq!(h.conditional_value(cid).unwrap(), Some(value));
    let reach = before.reachability(CollectionKind::Full);
    assert_eq!(reach.survivors, [holder, key, value].into_iter().collect());
    audit_ok(&mut h, &before, &report);
}

#[test]
fn dead_key_clears_slot_and_reclaims_value_and_publishes_event() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"holder", 0);
    let key = object(&mut h, b"key", 0);
    let value = object(&mut h, b"value", 0);
    h.add_root(holder, None).unwrap();
    let cid = h.register_conditional(holder, key, value).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();

    assert_eq!(report.retired, vec![key, value]);
    assert_eq!(report.conditional_cleared.len(), 1);
    let event = report.conditional_cleared[0];
    assert_eq!(event.id, cid);
    assert_eq!(event.collection, 1);
    assert_eq!((event.holder, event.key, event.value), (holder, key, value));
    assert!(!h.contains(key));
    assert!(!h.contains(value));
    assert!(h.contains(holder));
    assert_eq!(h.conditional_info(cid).unwrap().value, None);
    assert!(!h.conditional_active(cid).unwrap());
    let after = h.snapshot();
    assert_eq!(after.conditionals[0].value, None);
    assert_eq!(after.conditional_events.len(), 1);
    let audit = before.audit_collection(&after, &report);
    assert!(audit.passed(), "{:?}", audit.issues);
    h.verify().unwrap();
    assert_eq!(h.drain_conditional_events(10).unwrap(), report.conditional_cleared);
    assert!(h.drain_conditional_events(10).unwrap().is_empty());
}

#[test]
fn dead_holder_also_fails_the_condition() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"holder", 0);
    let key = object(&mut h, b"key", 0);
    let value = object(&mut h, b"value", 0);
    h.add_root(key, None).unwrap();
    let cid = h.register_conditional(holder, key, value).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert_eq!(report.retired, vec![holder, value]);
    assert_eq!(report.conditional_cleared[0].id, cid);
    assert_eq!(h.conditional_value(cid).unwrap(), None);
    audit_ok(&mut h, &before, &report);
}

#[test]
fn conditional_never_keeps_its_own_key_alive() {
    // Holder is rooted. The key has no external support: the only edge to it
    // leaves the conditional value, which itself depends on the key. This is
    // a self-justifying cycle and must be reclaimed as a least fixed point.
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"H", 0);
    let key = object(&mut h, b"K", 0);
    let value = object(&mut h, b"V", 1);
    h.add_root(holder, None).unwrap();
    h.set_edge(value, 0, Some(key)).unwrap();
    let cid = h.register_conditional(holder, key, value).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert_eq!(report.retired, vec![key, value]);
    assert_eq!(report.conditional_cleared.len(), 1);
    assert!(!h.contains(key) && !h.contains(value));
    let reach = before.reachability(CollectionKind::Full);
    assert_eq!(reach.survivors, [holder].into_iter().collect());
    assert!(!reach.survivors.contains(&key));
    assert_eq!(h.conditional_info(cid).unwrap().value, None);
    audit_ok(&mut h, &before, &report);
}

#[test]
fn later_satisfied_condition_is_fulfilled_in_the_same_round() {
    let mut h = heap(256, 4);
    let holder = object(&mut h, b"holder", 0);
    let key1 = object(&mut h, b"key1", 0);
    let value1 = object(&mut h, b"value1", 1);
    let key2 = object(&mut h, b"key2", 0);
    let value2 = object(&mut h, b"value2", 0);
    h.add_root(holder, None).unwrap();
    h.add_root(key1, None).unwrap();
    // value1 strongly carries key2 into the graph.
    h.set_edge(value1, 0, Some(key2)).unwrap();
    let c1 = h.register_conditional(holder, key1, value1).unwrap();
    // c2's key is key2, which only becomes live after c1 fires.
    let c2 = h.register_conditional(holder, key2, value2).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert!(report.retired.is_empty(), "{:?}", report.retired);
    assert_eq!(report.mark_work.conditional_fired, 2);
    for handle in [holder, key1, value1, key2, value2] {
        assert!(h.contains(handle), "missing {handle}");
    }
    assert_eq!(h.conditional_value(c1).unwrap(), Some(value1));
    assert_eq!(h.conditional_value(c2).unwrap(), Some(value2));
    let reach = before.reachability(CollectionKind::Full);
    assert_eq!(
        reach.survivors,
        [holder, key1, value1, key2, value2].into_iter().collect()
    );
    // The independent walk must also find the conditional hop chain.
    let path = reach.path_to(value2).unwrap();
    assert_eq!(path.conditional_steps.len(), 1);
    assert_eq!(path.conditional_steps[0].id, c2.value());
    assert_eq!(path.conditional_steps[0].key, key2);
    audit_ok(&mut h, &before, &report);
}

#[test]
fn fixpoint_is_order_independent_when_downstream_slot_registered_first() {
    let mut h = heap(256, 4);
    let holder = object(&mut h, b"H", 0);
    let key1 = object(&mut h, b"K1", 0);
    let value1 = object(&mut h, b"V1", 1);
    let key2 = object(&mut h, b"K2", 0);
    let value2 = object(&mut h, b"V2", 0);
    h.add_root(holder, None).unwrap();
    h.add_root(key1, None).unwrap();
    h.set_edge(value1, 0, Some(key2)).unwrap();
    // Register the downstream conditional first (lower id), upstream second.
    let downstream = h.register_conditional(holder, key2, value2).unwrap();
    let upstream = h.register_conditional(holder, key1, value1).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert!(report.retired.is_empty(), "{:?}", report.retired);
    assert_eq!(report.mark_work.conditional_fired, 2);
    assert!(h.contains(value2) && h.contains(key2));
    assert_eq!(h.conditional_value(downstream).unwrap(), Some(value2));
    assert_eq!(h.conditional_value(upstream).unwrap(), Some(value1));
    audit_ok(&mut h, &before, &report);
}

#[test]
fn multi_hop_conditional_chain_settles_in_one_collection() {
    let mut h = heap(256, 8);
    let holder = object(&mut h, b"H", 0);
    let k0 = object(&mut h, b"k0", 0);
    let v0 = object(&mut h, b"v0", 1);
    let k1 = object(&mut h, b"k1", 0);
    let v1 = object(&mut h, b"v1", 1);
    let k2 = object(&mut h, b"k2", 0);
    let v2 = object(&mut h, b"v2", 0);
    h.add_root(holder, None).unwrap();
    h.add_root(k0, None).unwrap();
    h.set_edge(v0, 0, Some(k1)).unwrap();
    h.set_edge(v1, 0, Some(k2)).unwrap();
    h.register_conditional(holder, k0, v0).unwrap();
    h.register_conditional(holder, k1, v1).unwrap();
    h.register_conditional(holder, k2, v2).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert!(report.retired.is_empty(), "{:?}", report.retired);
    assert_eq!(report.mark_work.conditional_fired, 3);
    assert_eq!(h.bytes(v2).unwrap(), b"v2");
    audit_ok(&mut h, &before, &report);
}

#[test]
fn mutual_conditional_dependency_without_external_support_is_reclaimed() {
    let mut h = heap(256, 2);
    let anchor = object(&mut h, b"rooted-anchor", 0);
    h.add_root(anchor, None).unwrap();
    // The conditional cluster: each slot's holder/key is another cluster
    // object, and each value strongly points at the other side's condition.
    let a = object(&mut h, b"A", 1);
    let b = object(&mut h, b"B", 1);
    let x = object(&mut h, b"X", 1);
    let y = object(&mut h, b"Y", 1);
    h.set_edge(x, 0, Some(a)).unwrap(); // X carries holder A
    h.set_edge(y, 0, Some(b)).unwrap(); // Y carries key B
    h.register_conditional(a, b, x).unwrap();
    h.register_conditional(b, a, y).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert_eq!(report.retired, vec![a, b, x, y]);
    assert_eq!(report.conditional_cleared.len(), 2);
    for handle in [a, b, x, y] {
        assert!(!h.contains(handle), "{handle} should be reclaimed");
    }
    assert!(h.contains(anchor));
    let reach = before.reachability(CollectionKind::Full);
    assert_eq!(reach.survivors, [anchor].into_iter().collect());
    let components = before.components(CollectionKind::Full);
    assert_eq!(components.unreachable_cycles().count(), 1);
    audit_ok(&mut h, &before, &report);
}

#[test]
fn young_gc_keeps_old_conditions_but_full_gc_judges_real_roots() {
    let mut h = heap(512, 1); // promotion after a single surviving young cycle
    let holder = object(&mut h, b"old-holder", 0);
    let key = object(&mut h, b"old-key", 0);
    let root_h = h.add_root(holder, None).unwrap();
    let root_k = h.add_root(key, None).unwrap();
    let promoted = h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(promoted.promoted, vec![holder, key]);
    assert_eq!(h.object(holder).unwrap().generation, crate::Generation::Old);
    assert_eq!(h.object(key).unwrap().generation, crate::Generation::Old);
    h.remove_root(root_h).unwrap();
    h.remove_root(root_k).unwrap();

    let value = object(&mut h, b"young-value", 0);
    let cid = h.register_conditional(holder, key, value).unwrap();

    // Minor collection: old holder and key are retained by collection-set
    // semantics, so the conditional fires and keeps the young value.
    let before_young = h.snapshot();
    let minor = h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(minor.retired, Vec::<Handle>::new());
    assert!(h.contains(value));
    assert_eq!(h.object(value).unwrap().generation, crate::Generation::Old);
    assert!(before_young
        .audit_collection(&h.snapshot(), &minor)
        .passed());
    h.verify().unwrap();
    assert_eq!(h.conditional_value(cid).unwrap(), Some(value));

    // Major collection from real roots: the old key/holder are not roots and
    // must not be treated as immortal. The whole cluster is reclaimed.
    let before_full = h.snapshot();
    let full = h.collect(full()).unwrap();
    assert_eq!(full.retired, vec![holder, key, value]);
    assert_eq!(full.conditional_cleared.len(), 1);
    assert!(!h.contains(holder) && !h.contains(key) && !h.contains(value));
    let audit = before_full.audit_collection(&h.snapshot(), &full);
    assert!(audit.passed(), "{:?}", audit.issues);
    h.verify().unwrap();
}

#[test]
fn reused_handle_slots_do_not_revive_invalidated_conditional() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"holder", 0);
    h.add_root(holder, None).unwrap();
    let key = object(&mut h, b"key", 0);
    let value = object(&mut h, b"value", 0);
    let cid = h.register_conditional(holder, key, value).unwrap();
    let key_slot = key.slot();
    let value_slot = value.slot();
    assert_ne!(key.stamp(), 0);

    // First full collection kills key and value and invalidates the slot.
    let first = h.collect(full()).unwrap();
    assert_eq!(first.retired, vec![key, value]);
    assert_eq!(h.conditional_info(cid).unwrap().value, None);
    let old_key_handle = h.conditional_info(cid).unwrap().key;
    assert_eq!(old_key_handle, key);

    // New objects reuse both arena slots with fresh stamps.
    let key2 = object(&mut h, b"reused-key", 0);
    let value2 = object(&mut h, b"reused-value", 0);
    assert_eq!(key2.slot(), key_slot);
    assert_ne!(key2.stamp(), key.stamp());
    assert_eq!(value2.slot(), value_slot);
    assert_ne!(value2.stamp(), value.stamp());

    // Another collection must not let the stale conditional attach to the
    // reused identities: the slot stays inert and key2/value2 are collected.
    let before_second = h.snapshot();
    let second = h.collect(full()).unwrap();
    assert_eq!(second.retired, vec![key2, value2]);
    assert_eq!(second.conditional_cleared.len(), 0);
    assert_eq!(h.conditional_info(cid).unwrap().value, None);
    assert_eq!(h.conditional_info(cid).unwrap().key, old_key_handle);
    let audit = before_second.audit_collection(&h.snapshot(), &second);
    assert!(audit.passed(), "{:?}", audit.issues);
    h.verify().unwrap();

    // Explicit rebinding to fresh live handles reactivates the slot.
    let key3 = object(&mut h, b"new-key", 0);
    let value3 = object(&mut h, b"new-value", 0);
    assert_eq!(key3.slot(), key_slot);
    h.add_root(key3, None).unwrap();
    let previous = h.retarget_conditional(cid, holder, key3, value3).unwrap();
    assert_eq!(previous.value, None);
    let before_third = h.snapshot();
    let third = h.collect(full()).unwrap();
    assert!(third.retired.is_empty(), "{:?}", third.retired);
    assert_eq!(third.conditional_cleared.len(), 0);
    assert_eq!(h.conditional_value(cid).unwrap(), Some(value3));
    assert!(h.contains(value3));
    audit_ok(&mut h, &before_third, &third);
}

#[test]
fn conditional_survives_compaction_and_audit_matches_moves() {
    let mut h = heap(512, 2);
    let prefix = object(&mut h, b"discard!", 0);
    let holder = h.allocate(Allocation::new(b"holder!!", 1).aligned(8)).unwrap();
    let key = h.allocate(Allocation::new(b"key!!!!!", 0).aligned(8)).unwrap();
    let value = h.allocate(Allocation::new(b"value!!!", 0).aligned(8)).unwrap();
    h.add_root(holder, None).unwrap();
    h.add_root(key, None).unwrap();
    h.set_edge(holder, 0, Some(value)).unwrap(); // also a strong edge for geometry
    h.register_conditional(holder, key, value).unwrap();
    let _ = prefix;

    let before = h.snapshot();
    let report = h.collect(CollectionOptions::full().compact()).unwrap();
    let audit = before.audit_collection(&h.snapshot(), &report);
    assert!(audit.passed(), "{:?}", audit.issues);
    assert!(h.contains(value));
    assert_eq!(h.bytes(value).unwrap(), b"value!!!");
    h.verify().unwrap();
}

#[test]
fn injected_faults_leave_conditional_heap_unchanged() {
    use crate::FaultPoint;
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"H", 0);
    let key = object(&mut h, b"K", 0);
    let value = object(&mut h, b"V", 1);
    h.add_root(holder, None).unwrap();
    h.add_root(key, None).unwrap();
    h.set_edge(value, 0, Some(key)).unwrap();
    h.register_conditional(holder, key, value).unwrap();
    let dead = object(&mut h, b"dead", 0);
    let before = h.snapshot();
    for point in [
        FaultPoint::AfterMark,
        FaultPoint::AfterRetirement,
        FaultPoint::AfterLayout,
        FaultPoint::BeforePublish,
    ] {
        let options = CollectionOptions::full().compact().interrupted_at(point);
        assert!(h.collect(options).is_err());
        assert_eq!(h.snapshot(), before);
        h.verify().unwrap();
    }
    let completed = h.collect(CollectionOptions::full().compact()).unwrap();
    assert!(before.audit_collection(&h.snapshot(), &completed).passed());
    assert!(h.contains(value) && !h.contains(dead));
}

#[test]
fn conditional_snapshots_roundtrip_through_hf1() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"H", 0);
    let key = object(&mut h, b"K", 0);
    let value = object(&mut h, b"V", 0);
    h.add_root(holder, None).unwrap();
    h.add_root(key, None).unwrap();
    let active = h.register_conditional(holder, key, value).unwrap();
    let dead_key = object(&mut h, b"dk", 0);
    let dead_value = object(&mut h, b"dv", 0);
    let cleared = h.register_conditional(holder, dead_key, dead_value).unwrap();
    h.collect(full()).unwrap(); // clears `cleared` (dead_key/dead_value); active stays

    let snapshot = h.snapshot();
    assert_eq!(snapshot.conditionals.len(), 2);
    assert_eq!(snapshot.conditionals[0].id, active.value());
    assert_eq!(snapshot.conditionals[1].id, cleared.value());
    assert_eq!(snapshot.conditionals[1].value, None);
    assert_eq!(snapshot.conditional_events.len(), 1);

    let text = encode_snapshot(&snapshot);
    assert!(text.contains(&format!("C {} ", active.value())));
    assert!(text.contains(&format!("C {} ", cleared.value())));
    assert!(text.contains("CE "));
    let decoded = decode_snapshot(&text, DecodeLimits::default()).unwrap();
    assert_eq!(decoded, snapshot);

    // The historical baseline fixture (no conditional records) still decodes
    // with empty conditional observations.
    let fixture = include_str!("../fixtures/retired-weak.hf1");
    let old = decode_snapshot(fixture, DecodeLimits::default()).unwrap();
    assert!(old.conditionals.is_empty());
    assert!(old.conditional_events.is_empty());
}

#[test]
fn audit_detects_conditional_state_disagreement() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"H", 0);
    let key = object(&mut h, b"K", 0);
    let value = object(&mut h, b"V", 0);
    h.add_root(holder, None).unwrap();
    h.register_conditional(holder, key, value).unwrap();
    let before = h.snapshot();
    let mut report = h.collect(full()).unwrap();
    assert!(before.audit_collection(&h.snapshot(), &report).passed());

    // Tamper the report's conditional set: the audit must flag it rather than
    // silently trusting the collector.
    report.conditional_cleared.clear();
    let audit = before.audit_collection(&h.snapshot(), &report);
    assert!(audit.issues.contains(&ReceiptIssue::ConditionalEvents));
}

#[test]
fn aliases_and_public_types_are_available() {
    use crate::Conditional as ConditionalAlias;
    let mut h = heap(64, 1);
    let a = object(&mut h, b"a", 0);
    let b = object(&mut h, b"b", 0);
    let c = object(&mut h, b"c", 0);
    h.add_root(a, None).unwrap();
    let id0: ConditionalAlias = h.conditional(a, b, c).unwrap();
    let id1 = h.add_conditional(a, b, c).unwrap();
    let id2 = h.create_conditional(a, b, c).unwrap();
    let id3 = h.conditional_ref(a, b, c).unwrap();
    assert_ne!(id0, id1);
    assert_ne!(id1, id2);
    assert_ne!(id2, id3);
    assert_eq!(h.conditional_info(id1).unwrap().id, id1);
    assert_eq!(h.get_conditional(id2).unwrap().holder, a);
    assert!(h.conditionals().count() >= 4);
    let removed = h.unregister_conditional(id3).unwrap();
    assert_eq!(removed.id, id3);
    assert!(h.remove_conditional(id3).is_err());
    h.verify().unwrap();
}

#[test]
fn decoded_snapshot_oracle_matches_actual_collection_offline() {
    let mut h = heap(256, 4);
    let holder = object(&mut h, b"H", 0);
    let k1 = object(&mut h, b"K1", 0);
    let v1 = object(&mut h, b"V1", 1);
    let k2 = object(&mut h, b"K2", 0);
    let v2 = object(&mut h, b"V2", 0);
    h.add_root(holder, None).unwrap();
    h.add_root(k1, None).unwrap();
    h.set_edge(v1, 0, Some(k2)).unwrap();
    h.register_conditional(holder, k1, v1).unwrap();
    h.register_conditional(holder, k2, v2).unwrap();

    // The oracle must work from a serialized/decoded snapshot with no runtime
    // access at all.
    let before = h.snapshot();
    let text = encode_snapshot(&before);
    let decoded = decode_snapshot(&text, DecodeLimits::default()).unwrap();
    assert_eq!(decoded, before);
    let expected: std::collections::BTreeSet<Handle> =
        [holder, k1, v1, k2, v2].into_iter().collect();
    assert_eq!(decoded.reachability(CollectionKind::Full).survivors, expected);

    let report = h.collect(CollectionOptions::full()).unwrap();
    let after = h.snapshot();
    let audit = decoded.audit_collection(&after, &report);
    assert!(audit.passed(), "{:?}", audit.issues);
    assert_eq!(after.objects.keys().copied().collect::<std::collections::BTreeSet<_>>(), expected);
}

#[test]
fn pin_seed_satisfies_conditional_conditions() {
    let mut h = heap(256, 2);
    let holder = object(&mut h, b"holder", 0);
    let key = object(&mut h, b"key", 0);
    let value = object(&mut h, b"value", 0);
    let pin = h.pin(holder).unwrap();
    h.add_root(key, None).unwrap();
    h.register_conditional(holder, key, value).unwrap();

    let before = h.snapshot();
    let report = h.collect(full()).unwrap();
    assert!(report.retired.is_empty(), "{:?}", report.retired);
    assert!(h.contains(value));
    assert!(before.audit_collection(&h.snapshot(), &report).passed());
    h.unpin(pin).unwrap();
    h.verify().unwrap();
}
