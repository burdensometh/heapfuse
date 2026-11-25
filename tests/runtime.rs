use heapfuse::{
    barrier::Mutation,
    collector::{CollectionPolicy, Controller, ControllerConfig, Trigger},
    heap::records::{ByteOrder, FieldKind, RecordLayout, Value},
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits, Fit, ReceiptIssue, Seed},
    Allocation, Batch, CollectionKind, CollectionOptions, Config, Error, FaultPoint, Generation,
    Handle, Runtime,
};

fn heap(capacity: usize, promotion_age: u32) -> Runtime {
    Runtime::new(Config { capacity, promotion_age, max_edge_slots: 4096 }).unwrap()
}

fn object(runtime: &mut Runtime, bytes: &[u8], slots: usize) -> Handle {
    runtime.allocate(Allocation::new(bytes, slots)).unwrap()
}

#[test]
fn batches_observe_previous_operations_and_reject_atomically() {
    let mut h = heap(32, 1);
    let a = object(&mut h, b"abcd", 2);
    let b = object(&mut h, b"ef", 0);
    let root = h.add_root(a, None).unwrap();
    h.collect(CollectionOptions::young()).unwrap();
    let c = object(&mut h, b"gh", 1);
    let before = h.snapshot();

    let mut reject = Batch::new();
    reject.write(a, 0, &b"AX"[..])
        .compare_bytes(a, 0, &b"AX"[..])
        .link(a, 1, Some(c))
        .compare_link(a, 1, Some(c), None)
        .push(Mutation::Write { object: a, offset: usize::MAX, bytes: vec![1] });
    assert!(matches!(h.apply_batch(&reject), Err(Error::BytesOutOfBounds { .. })));
    assert_eq!(h.snapshot(), before);

    let mut valid = Batch::new();
    valid.write(a, 0, &b"AX"[..])
        .write(a, 1, &b"YZ"[..])
        .compare_bytes(a, 0, &b"AYZd"[..])
        .link(a, 1, Some(c))
        .compare_link(a, 1, Some(c), Some(c));
    let receipt = h.apply_batch(&valid).unwrap();
    assert_eq!(receipt.edge_updates, 2);
    assert_eq!(receipt.bytes_written, 4);
    assert_eq!(receipt.old_sources_refreshed, 1);
    assert_eq!(h.bytes(a).unwrap(), b"AYZd");
    assert_eq!(h.remembered_edges().count(), 1);
    assert_eq!(h.root(root).unwrap().target, a);
    assert_eq!(b.slot(), c.slot());
    assert_ne!(b.stamp(), c.stamp());
    assert!(!h.contains(b));
    h.verify().unwrap();
}

#[test]
fn promotion_rebuilds_edges_and_minor_retains_from_unrooted_old_sources() {
    let mut h = heap(256, 2);
    let owner = object(&mut h, b"old", 3);
    let root = h.add_root(owner, None).unwrap();
    h.collect(CollectionOptions::young()).unwrap();
    let target = object(&mut h, b"young", 1);
    let leaf = object(&mut h, b"leaf", 0);
    h.set_edge(owner, 2, Some(target)).unwrap();
    h.set_edge(target, 0, Some(leaf)).unwrap();
    let promoted = h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(promoted.promoted, vec![owner]);
    assert_eq!(h.remembered_edges().next().unwrap().target, target);
    h.remove_root(root).unwrap();
    let before = h.snapshot();
    let minor = h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(minor.promoted, vec![target, leaf]);
    assert!(before.audit_collection(&h.snapshot(), &minor).passed());
    assert_eq!(h.remembered_edges().count(), 0);
    let full = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(full.retired, vec![owner, target, leaf]);
    assert_eq!(h.space().largest_free, 256);
}

#[test]
fn weak_upgrade_and_events_preserve_identity_until_root_removal() {
    let mut h = heap(32, 2);
    let a = object(&mut h, b"A", 0);
    let weak = h.downgrade(a).unwrap();
    let parent = h.open_scope(None).unwrap();
    let child = h.open_scope(Some(parent)).unwrap();
    let root = h.upgrade_weak(weak, Some(child)).unwrap().unwrap();
    assert_eq!(h.collect(CollectionOptions::full()).unwrap().weak_cleared.len(), 0);
    h.transfer_root(root, None).unwrap();
    assert!(h.close_scope(parent).unwrap().roots.is_empty());
    h.remove_root(root).unwrap();
    let cleared = h.collect(CollectionOptions::full()).unwrap().weak_cleared;
    assert_eq!(cleared.len(), 1);
    assert_eq!(cleared[0].former_target, a);
    assert_eq!(h.upgrade_weak(weak, None).unwrap(), None);
    let b = object(&mut h, b"B", 0);
    assert_eq!(a.slot(), b.slot());
    assert_ne!(a.stamp(), b.stamp());
    assert_eq!(h.weak_target(weak).unwrap(), None);
    h.retarget_weak(weak, Some(b)).unwrap();
    h.remove_weak(weak).unwrap();
    assert_eq!(h.drain_weak_events(0).unwrap(), vec![]);
    assert_eq!(h.drain_weak_events(1).unwrap(), cleared);
    assert!(h.drain_weak_events(1).unwrap().is_empty());
}

#[test]
fn pinned_compaction_preserves_payload_alignment_and_plan_revision() {
    let mut h = heap(72, 3);
    let prefix = object(&mut h, &[4; 7], 0);
    let permanent = h.allocate(Allocation::new(&[9; 8], 0).aligned(8)).unwrap();
    let hole = object(&mut h, &[3; 8], 0);
    let tail = h.allocate(Allocation::new(&[8; 8], 0).aligned(8)).unwrap();
    let pin_a = h.pin(permanent).unwrap();
    let pin_b = h.pin(permanent).unwrap();
    h.add_root(tail, None).unwrap();
    let retire = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(retire.retired, vec![prefix, hole]);
    assert_eq!(h.byte_window(4..20).unwrap().pinned_bytes, 8);
    assert_eq!(h.pin_partitions()[0].right_pin.as_ref().unwrap().leases, 2);
    let stale = h.plan_compaction().unwrap();
    h.unpin(pin_a).unwrap();
    assert_eq!(h.apply_compaction(&stale), Err(Error::StalePlan));
    let plan = h.plan_compaction().unwrap();
    let before = h.snapshot();
    let report = h.apply_compaction(&plan).unwrap();
    assert!(before.audit_relocation(&h.snapshot(), &report).passed());
    assert_eq!(report.moved.len(), 1);
    assert_eq!(h.object(tail).unwrap().location.offset, 16);
    assert_eq!(h.bytes(tail).unwrap(), &[8; 8]);
    assert_eq!(h.pin_info(pin_b).unwrap().location.offset, 8);
    assert_eq!(h.apply_compaction(&plan), Err(Error::StalePlan));
    let other = heap(72, 3).plan_compaction().unwrap();
    assert_eq!(h.apply_compaction(&other), Err(Error::StalePlan));
    h.verify().unwrap();
}

#[test]
fn injected_collection_failures_leave_every_observable_state_unchanged() {
    let mut h = heap(80, 2);
    let dead = object(&mut h, b"gone", 0);
    let live = object(&mut h, b"live", 1);
    h.add_root(live, None).unwrap();
    h.downgrade(dead).unwrap();
    let before = h.snapshot();
    for point in [
        FaultPoint::AfterMark,
        FaultPoint::AfterRetirement,
        FaultPoint::AfterLayout,
        FaultPoint::BeforePublish,
    ] {
        let options = CollectionOptions::full().compact().interrupted_at(point);
        assert_eq!(h.collect(options), Err(Error::Injected(point)));
        assert_eq!(h.snapshot(), before);
        h.verify().unwrap();
    }
    let completed = h.collect(CollectionOptions::full().compact()).unwrap();
    assert!(before.audit_collection(&h.snapshot(), &completed).passed());
    assert_eq!(h.object(live).unwrap().location.offset, 0);
}

#[test]
fn analysis_finds_reachable_paths_shared_dominators_and_unreachable_cycles() {
    let mut h = heap(128, 1);
    let a = object(&mut h, b"a", 2);
    let b = object(&mut h, b"bb", 1);
    let c = object(&mut h, b"ccc", 1);
    let d = object(&mut h, b"dddd", 1);
    let e = object(&mut h, b"eeeee", 1);
    let tail = object(&mut h, b"tail", 0);
    let root = h.add_root(a, None).unwrap();
    h.set_edge(a, 0, Some(b)).unwrap();
    h.set_edge(a, 1, Some(c)).unwrap();
    h.set_edge(b, 0, Some(c)).unwrap();
    h.set_edge(c, 0, Some(tail)).unwrap();
    h.set_edge(d, 0, Some(e)).unwrap();
    h.set_edge(e, 0, Some(d)).unwrap();
    let picture = h.snapshot();
    let tree = picture.retention_tree(CollectionKind::Full);
    assert_eq!(tree.roots, vec![a]);
    assert_eq!(tree.nodes[&a].retained_bytes, 10);
    assert_eq!(tree.nodes[&b].retained_bytes, 2);
    assert_eq!(tree.nodes[&c].parent, Some(a));
    assert_eq!(tree.domination_chain(tail), Some(vec![a, c, tail]));
    let reachability = picture.reachability(CollectionKind::Full);
    let path = reachability.path_to(tail).unwrap();
    assert_eq!(path.seed, Seed::Root(root.value()));
    assert_eq!(path.steps.len(), 2);
    let components = picture.components(CollectionKind::Full);
    assert_eq!(components.owner(e).unwrap().members, vec![d, e]);
    assert_eq!(components.unreachable_cycles().count(), 1);
    assert_eq!(components.downstream(a).unwrap().len(), 4);
}

#[test]
fn old_index_and_layout_corruption_are_independently_visible() {
    let mut h = heap(40, 1);
    let owner = object(&mut h, b"owner", 3);
    h.add_root(owner, None).unwrap();
    h.collect(CollectionOptions::young()).unwrap();
    let young = object(&mut h, b"target", 1);
    h.set_edge(owner, 0, Some(young)).unwrap();
    let mut wrong = h.snapshot();
    wrong.remembered.clear();
    assert!(wrong.invariants().iter().any(|issue| issue.contains("remembered")));
    let reference = wrong.reachability(CollectionKind::Young);
    assert!(reference.survivors.contains(&young));
    wrong.objects.get_mut(&young).unwrap().info.location.offset = 0;
    assert!(wrong.fragmentation().is_err());

    let before = h.snapshot();
    let mut report = h.collect(CollectionOptions::young()).unwrap();
    report.promoted.clear();
    let audit = before.audit_collection(&h.snapshot(), &report);
    assert!(audit.issues.contains(&ReceiptIssue::PromotedSet));
}

#[test]
fn snapshot_fixture_roundtrips_and_decode_rejects_bad_limits_and_payloads() {
    let mut h = heap(32, 2);
    // Re-create the fixture's actual configuration and operation sequence.
    h = Runtime::new(Config { max_edge_slots: 4, ..h.config() }).unwrap();
    let a = object(&mut h, b"AB", 0);
    let b = object(&mut h, b"c", 0);
    h.add_root(a, None).unwrap();
    h.downgrade(b).unwrap();
    h.collect(CollectionOptions::full()).unwrap();
    let text = include_str!("../fixtures/retired-weak.hf1");
    assert_eq!(encode_snapshot(&h.snapshot()), text);
    assert_eq!(decode_snapshot(text, DecodeLimits::default()).unwrap(), h.snapshot());
    for bad in [
        text.replace("4142", "411"),
        text.replace("F 2 32", "F 1 32"),
        text.replace("R 1 0:1", "R 1 0:2"),
        text.replace("HEAPFUSE/1", "HEAPFUSE/5"),
    ] {
        assert!(decode_snapshot(&bad, DecodeLimits::default()).is_err());
    }
    let limits = DecodeLimits { records: 1, ..DecodeLimits::default() };
    assert!(decode_snapshot(text, limits).is_err());
}

#[test]
fn diagnostic_delta_distinguishes_identity_reuse_and_byte_runs() {
    let mut h = heap(56, 2);
    let old = object(&mut h, b"old", 0);
    let retained = object(&mut h, b"abcdef", 0);
    h.add_root(retained, None).unwrap();
    let before = h.snapshot();
    h.collect(CollectionOptions::full().compact()).unwrap();
    let new = object(&mut h, b"replacement", 0);
    h.write(retained, 0, b"AbCdEF").unwrap();
    let after = h.snapshot();
    let delta = before.delta(&after);
    assert_eq!(delta.added, vec![new]);
    assert_eq!(delta.absent, vec![old]);
    assert_eq!(delta.slot_reuse[0].previous, old);
    assert_eq!(delta.slot_reuse[0].current, new);
    assert_eq!(delta.moved().count(), 1);
    assert_eq!(delta.objects[0].bytes.len(), 3);
    assert_eq!(delta.total_payload_offsets_changed(), 4);
}

#[test]
fn allocation_policy_recovers_space_and_reports_irreducible_fragmentation() {
    let mut h = heap(32, 2);
    let reclaimed = object(&mut h, &[1; 8], 0);
    let fixed = object(&mut h, &[2; 8], 0);
    let trailing = object(&mut h, &[3; 12], 0);
    let pin = h.pin(fixed).unwrap();
    let outcome = h.allocate_with_policy(
        Allocation::new(&[4; 20], 0),
        CollectionPolicy { young_trigger_bytes: 1, ..CollectionPolicy::default() },
    );
    assert!(matches!(outcome.result, Err(Error::OutOfSpace { .. })));
    assert_eq!(outcome.collections.len(), 2);
    assert!(!h.contains(reclaimed) && !h.contains(trailing));
    assert_eq!(h.space().free, 24);
    assert_eq!(h.snapshot().fragmentation().unwrap().fit(20, 1), Fit::Fragmented { total_free: 24, largest_aligned: 16 });
    h.unpin(pin).unwrap();
    assert!(h.allocate_with_policy(Allocation::new(&[4; 20], 0), CollectionPolicy::default()).result.is_ok());
}

#[test]
fn adaptive_controller_adjusts_from_promotions_and_keeps_bounded_history() {
    let h = heap(64, 1);
    let config = ControllerConfig {
        nursery_min: 4,
        nursery_max: 16,
        max_young_cycles: 1,
        history_limit: 1,
        ..ControllerConfig::for_capacity(64)
    };
    let mut controller = Controller::new(h, config).unwrap();
    let a = controller.allocate(Allocation::new(b"live", 0)).unwrap();
    controller.runtime_mut().add_root(a, None).unwrap();
    let young = controller.safepoint().unwrap().unwrap();
    assert_eq!(young.promoted, vec![a]);
    assert_eq!(controller.runtime().object(a).unwrap().generation, Generation::Old);
    assert_eq!(controller.stats().nursery_target, 8);
    assert_eq!(controller.recommend().unwrap().trigger, Trigger::PromotionCadence);
    controller.safepoint().unwrap().unwrap();
    assert_eq!(controller.history().count(), 1);
    assert_eq!(controller.history().next().unwrap().kind, CollectionKind::Full);
}

#[test]
fn typed_records_encode_alignment_endianness_and_commit_edges_atomically() {
    let layout = RecordLayout::new(
        ByteOrder::Big,
        [("active".into(), FieldKind::Bool), ("score".into(), FieldKind::I32)],
        1,
    ).unwrap();
    let mut h = heap(64, 1);
    let record = layout.allocate(&mut h, &[("active", Value::Bool(true)), ("score", Value::I32(2))]).unwrap();
    assert_eq!(layout.size(), 8);
    assert_eq!(layout.field("score").unwrap().offset, 4);
    assert_eq!(h.bytes(record.handle()).unwrap(), &[1, 0, 0, 0, 0, 0, 0, 2]);
    let target = object(&mut h, b"x", 0);
    let mut edit = layout.edit(record);
    edit.write("score", &Value::I32(-17)).unwrap();
    edit.expect("score", &Value::I32(-17)).unwrap().link(0, Some(target));
    edit.commit(&mut h).unwrap();
    assert_eq!(layout.read(&h, record, "score").unwrap(), Value::I32(-17));
    assert_eq!(h.edge(record.handle(), 0).unwrap(), Some(target));
}

#[test]
fn sparse_baseline_counts_real_old_slots() {
    let mut h = heap(64, 4);
    let owner = object(&mut h, b"old", 4096);
    h.add_root(owner, None).unwrap();
    for _ in 0..4 {
        h.collect(CollectionOptions::young()).unwrap();
    }
    let target = object(&mut h, b"child", 0);
    let weak = h.downgrade(target).unwrap();
    h.set_edge(owner, 17, Some(target)).unwrap();
    h.set_edge(owner, 4081, Some(target)).unwrap();
    let mut one = Batch::new();
    one.link(owner, 17, None);
    let write = h.apply_batch(&one).unwrap();
    let before = h.snapshot();
    let minor = h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(write.remembered_slots_examined, 4096);
    assert_eq!(minor.mark_work.remembered_slots_examined, 4096);
    assert!(before.audit_collection(&h.snapshot(), &minor).passed());
    assert_eq!(h.weak_target(weak).unwrap(), Some(target));
    h.set_edge(owner, 4081, None).unwrap();
    let next = h.collect(CollectionOptions::young()).unwrap();
    assert_eq!(next.weak_cleared.len(), 1);
    assert_eq!(h.weak_target(weak).unwrap(), None);
}

#[test]
fn allocation_forecast_matches_real_first_fit_addresses() {
    let mut h = heap(40, 2);
    object(&mut h, b"x", 0);
    let forecast = h.forecast_allocations(5, 8).unwrap();
    assert_eq!(forecast.first_fit(), Some(8));
    assert_eq!(forecast.addresses().collect::<Vec<_>>(), vec![8, 16, 24, 32]);
    assert_eq!(forecast.packed_bytes(), 20);
    assert!(forecast.guaranteed_for(&h, 4));
    let peer = heap(40, 2);
    assert!(!forecast.guaranteed_for(&peer, 1));
    for address in forecast.addresses() {
        let handle = h.allocate(Allocation::new(b"abcde", 0).aligned(8)).unwrap();
        assert_eq!(h.object(handle).unwrap().location.offset, address);
    }
    assert!(!forecast.guaranteed_for(&h, 1));
    assert!(h.allocate(Allocation::new(b"abcde", 0).aligned(8)).is_err());
}

#[test]
fn precise_stack_return_preserves_the_root_and_releases_scalar_slots() {
    use heapfuse::roots::stack::{FrameLayout, RootStack};

    let mut stack = RootStack::new(Config::default()).unwrap();
    let caller = stack.push(FrameLayout::new(3, [0, 2]).unwrap()).unwrap();
    let callee = stack.push(FrameLayout::new(2, [0, 1]).unwrap()).unwrap();
    let a = object(stack.runtime_mut(), b"a", 0);
    let b = object(stack.runtime_mut(), b"b", 0);
    stack.write(callee, 0, Some(a)).unwrap();
    stack.write(callee, 1, Some(b)).unwrap();
    let original_root = stack.roots_for(callee).unwrap()[0].root;
    let closure = stack.pop_into(callee, 0, 2).unwrap();
    assert_eq!(closure.transferred.unwrap().root, original_root);
    assert_eq!(closure.dropped, vec![(1, b)]);
    assert_eq!(stack.read(caller, 2).unwrap(), Some(a));
    stack.collect(CollectionOptions::full()).unwrap();
    assert!(!stack.runtime().contains(b));
    stack.update_layout(caller, FrameLayout::new(3, [0]).unwrap()).unwrap();
    stack.collect(CollectionOptions::full()).unwrap();
    assert!(!stack.runtime().contains(a));
}

#[test]
fn shared_edits_validate_untouched_state_and_fail_after_observed_change() {
    use heapfuse::barrier::shared::{CommitMode, Conflict, Observe, SharedError, SharedRuntime};

    let mut inner = heap(64, 2);
    let a = object(&mut inner, b"abcd", 0);
    inner.add_root(a, None).unwrap();
    let shared = SharedRuntime::new(inner);
    let mut edit = shared.prepare(&[Observe::Bytes { handle: a, offset: 0, len: 1 }]).unwrap();
    edit.batch().write(a, 1, &b"Y"[..]);
    let peer = shared.clone();
    std::thread::spawn(move || peer.access(|h| h.write(a, 2, b"Z")).unwrap()).join().unwrap();
    assert!(matches!(shared.commit(&edit, CommitMode::SameRevision), Err(SharedError::Conflict(Conflict::Revision { .. }))));
    shared.commit(&edit, CommitMode::SameObservedValues).unwrap();
    shared.access(|h| h.write(a, 0, b"X")).unwrap();
    assert!(matches!(shared.commit(&edit, CommitMode::SameObservedValues), Err(SharedError::Conflict(Conflict::Bytes { .. }))));
    assert_eq!(shared.snapshot().unwrap().objects[&a].bytes, b"XYZd");
}

#[test]
fn fanout_feed_reports_eviction_and_keeps_reader_acknowledgements_separate() {
    use heapfuse::references::feed::{FeedError, Gap, StartAt, WeakFeed};

    let mut h = heap(32, 1);
    let mut feed = WeakFeed::new(2).unwrap();
    let early = feed.subscribe(StartAt::FutureOnly).unwrap();
    for byte in [1, 2, 3] {
        let target = object(&mut h, &[byte], 0);
        h.downgrade(target).unwrap();
        h.collect(CollectionOptions::full()).unwrap();
    }
    assert_eq!(feed.pump(&mut h, usize::MAX).unwrap(), 3);
    let recent = feed.subscribe(StartAt::OldestAvailable).unwrap();
    assert!(matches!(feed.acknowledge(recent, 3), Err(FeedError::Undelivered { .. })));
    let page = feed.read(early, 1).unwrap();
    assert_eq!(page.gap, Some(Gap { first_missing: 1, last_missing: 1 }));
    assert_eq!(page.events[0].sequence, 2);
    feed.acknowledge(early, 2).unwrap();
    assert_eq!(feed.prune_acknowledged(), 0);
    assert_eq!(feed.read(recent, 2).unwrap().events.len(), 2);
    feed.acknowledge(recent, 3).unwrap();
    assert_eq!(feed.prune_acknowledged(), 1);
    assert_eq!(feed.read(early, 5).unwrap().events[0].sequence, 3);
}

#[test]
fn history_distinguishes_a_collected_object_from_a_reused_slot() {
    use heapfuse::inspection::{History, HistoryError};

    let mut h = heap(48, 2);
    let dead = object(&mut h, b"dead", 0);
    let live = object(&mut h, b"live", 0);
    h.add_root(live, None).unwrap();
    let mut history = History::new(2).unwrap();
    let start = history.capture(h.snapshot()).unwrap();
    let report = h.collect(CollectionOptions::full().compact()).unwrap();
    let checkpoint = history.capture(h.snapshot()).unwrap();
    assert_eq!(history.capture(h.snapshot()).unwrap(), checkpoint);
    assert!(history.audit(start, checkpoint, &report).unwrap().passed());
    let fresh = object(&mut h, b"new", 0);
    let end = history.capture(h.snapshot()).unwrap();
    assert_eq!(dead.slot(), fresh.slot());
    assert!(matches!(history.get(start), Err(HistoryError::Absent(id)) if id == start));
    assert_eq!(history.diff(checkpoint, end).unwrap().added, vec![fresh]);
    let series = history.retention_series(CollectionKind::Full);
    assert_eq!(series.continuously_reachable().map(|item| item.handle).collect::<Vec<_>>(), vec![live]);
}

