//! Entry points for the one-shot finalizer feature:
//!
//! - `finalizer_reroot_orders_weak_clears_before_observation_and_reads_back`
//!   checks the ordering contract (weak slot already cleared with the
//!   `Finalized` reason while the finalizer observes the heap), the single
//!   event, resurrection of the strong successor, and post-round readback.
//! - `finalizer_failure_rolls_back_and_retries` checks atomic failure and
//!   retry after two failed attempts.
//! - `resurrected_object_runs_finalizer_only_once_after_root_loss` checks the
//!   one-shot guarantee across a second full collection.
//! - `weak_list_distinguishes_finalized_manual_and_rebinding_shows_new_target`
//!   checks the weak manifest reasons and re-binding.
//! - `multiple_finalizers_run_in_deterministic_handle_order` checks ordering
//!   across several finalizers in one round, including the trait-object API.
//! - `finalizer_resurrection_readback_survives_compaction` checks readback
//!   through relocated handles in a compacting full collection.

use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc, Mutex,
};

use heapfuse::{
    finalizer::{FinalizeContext, Finalizer, FinalizerError},
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits},
    Allocation, CollectionOptions, Config, Error, Handle, Runtime, WeakClearReason, WeakInfo,
};

fn heap(capacity: usize) -> Runtime {
    Runtime::new(Config { capacity, promotion_age: 2, max_edge_slots: 16 }).unwrap()
}

fn object(runtime: &mut Runtime, bytes: &[u8], slots: usize) -> Handle {
    runtime.allocate(Allocation::new(bytes, slots)).unwrap()
}

#[derive(Clone, Debug, Default, PartialEq)]
struct FinalizerObservation {
    calls: u32,
    order: usize,
    weak_target_at_finalize: Option<Option<Handle>>,
    weak_reason_at_finalize: Option<WeakClearReason>,
    payload_at_finalize: Vec<u8>,
    roots_added: Vec<u64>,
}

#[test]
fn finalizer_reroot_orders_weak_clears_before_observation_and_reads_back() {
    let mut h = heap(256);
    let successor = object(&mut h, b"SUCCESS", 0);
    let target = object(&mut h, b"RESURRECT", 1);
    h.set_edge(target, 0, Some(successor)).unwrap();
    let weak = h.downgrade(target).unwrap();

    let observed = Arc::new(Mutex::new(FinalizerObservation::default()));
    let observed_cb = observed.clone();
    h.register_finalizer(target, move |ctx| {
        // The weak clear must already be visible inside the finalizer.
        let weak_now = ctx
            .weak_target(weak)
            .map_err(|error| FinalizerError::new(error.to_string()))?;
        let reason = ctx.weak_clear_reason(weak);
        let payload = ctx
            .bytes()
            .map_err(|error| FinalizerError::new(error.to_string()))?
            .to_vec();
        let root = ctx
            .reroot(None)
            .map_err(|error| FinalizerError::new(error.to_string()))?;
        let roots_added = ctx.roots_added().iter().map(|id| id.value()).collect();
        let mut record = observed_cb.lock().unwrap();
        record.calls += 1;
        record.order = ctx.order();
        record.weak_target_at_finalize = Some(weak_now);
        record.weak_reason_at_finalize = reason;
        record.payload_at_finalize = payload;
        record.roots_added = roots_added;
        assert_eq!(root.value(), 1);
        Ok(())
    })
    .unwrap();

    let report = h.collect(CollectionOptions::full()).unwrap();
    let observation = observed.lock().unwrap().clone();

    // Ordering: the finalizer saw the cleared weak slot and intact bytes.
    assert_eq!(observation.calls, 1);
    assert_eq!(observation.order, 1);
    assert_eq!(observation.weak_target_at_finalize, Some(None));
    assert_eq!(observation.weak_reason_at_finalize, Some(WeakClearReason::Finalized));
    assert_eq!(observation.payload_at_finalize, b"RESURRECT");
    assert_eq!(observation.roots_added, vec![1]);

    // Report describes exactly one finalization and one weak event.
    assert_eq!(report.collection, 1);
    assert_eq!(report.finalizations.len(), 1);
    let finalization = &report.finalizations[0];
    assert_eq!(finalization.finalizer.value(), 1);
    assert_eq!(finalization.target, target);
    assert_eq!(finalization.order, 1);
    assert_eq!(finalization.roots.len(), 1);
    assert_eq!(finalization.roots[0].value(), 1);
    assert_eq!(report.weak_cleared.len(), 1);
    let event = &report.weak_cleared[0];
    assert_eq!(event.id, weak);
    assert_eq!(event.former_target, target);
    assert_eq!(event.collection, 1);
    assert_eq!(event.reason, WeakClearReason::Finalized);

    // Resurrection keeps the target and its strong successor; nothing retired.
    assert_eq!(report.retired, Vec::<Handle>::new());
    assert_eq!(report.resurrected, vec![successor, target]);
    assert_eq!(h.finalizer_entries().count(), 0);
    assert!(h.contains(target));
    assert!(h.contains(successor));

    // Post-resurrection readback through the stable handles.
    assert_eq!(h.bytes(target).unwrap(), b"RESURRECT");
    assert_eq!(h.edge(target, 0).unwrap(), Some(successor));
    assert_eq!(h.bytes(successor).unwrap(), b"SUCCESS");
    let root_id = finalization.roots[0];
    assert_eq!(h.root(root_id).unwrap().target, target);
    assert_eq!(h.root_entries().count(), 1);

    // The old weak reference stays cleared with the finalization cause and the
    // single event is already queued and can be drained exactly once.
    let weak_info = h.weak_entries().find(|info| info.id == weak).unwrap();
    assert_eq!(
        weak_info,
        WeakInfo { id: weak, target: None, clear_reason: Some(WeakClearReason::Finalized) }
    );
    assert_eq!(h.pending_weak_events().collect::<Vec<_>>(), report.weak_cleared);
    assert_eq!(h.drain_weak_events(16).unwrap(), report.weak_cleared);
    assert!(h.drain_weak_events(16).unwrap().is_empty());

    h.verify().unwrap();
}

#[test]
fn finalizer_failure_rolls_back_everything_and_retries() {
    let mut h = heap(128);
    let target = object(&mut h, b"FINAL-BYTES", 0);
    let weak = h.downgrade(target).unwrap();
    let calls = Arc::new(AtomicU32::new(0));
    let calls_cb = calls.clone();
    h.register_finalizer(target, move |ctx| {
        let attempt = calls_cb.fetch_add(1, Ordering::SeqCst) + 1;
        if attempt < 3 {
            return Err(FinalizerError::new(format!("synthetic failure #{attempt}")));
        }
        ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
        Ok(())
    })
    .unwrap();

    let before = h.snapshot();
    let revision_before = h.revision();

    for attempt in 1..=2u32 {
        let error = h.collect(CollectionOptions::full()).unwrap_err();
        match error {
            Error::Finalizer(failure) => {
                assert_eq!(failure.finalizer.value(), 1);
                assert_eq!(failure.target, target);
                assert!(
                    failure.message.contains(&format!("#{attempt}")),
                    "unexpected failure message: {}",
                    failure.message
                );
            }
            other => panic!("expected Error::Finalizer, got {other:?}"),
        }
        assert_eq!(calls.load(Ordering::SeqCst), attempt);

        // The failed round changed no observable state component.
        assert_eq!(h.snapshot(), before);
        assert_eq!(h.revision(), revision_before);
        assert_eq!(h.root_entries().count(), 0);
        assert!(h.pending_weak_events().next().is_none());
        assert_eq!(h.weak_target(weak).unwrap(), Some(target));
        assert_eq!(
            h.weak_entries().find(|info| info.id == weak).unwrap().clear_reason,
            None
        );
        assert!(h.contains(target));
        assert_eq!(h.bytes(target).unwrap(), b"FINAL-BYTES");
        assert_eq!(h.finalizer_entries().count(), 1);
        h.verify().unwrap();
    }

    // The third attempt runs the still-registered finalizer and succeeds.
    let report = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(report.finalizations.len(), 1);
    assert_eq!(report.finalizations[0].roots.len(), 1);
    assert_eq!(report.weak_cleared.len(), 1);
    assert_eq!(report.weak_cleared[0].reason, WeakClearReason::Finalized);
    assert_eq!(h.weak_target(weak).unwrap(), None);
    assert_eq!(h.root_entries().count(), 1);
    assert_eq!(h.bytes(target).unwrap(), b"FINAL-BYTES");
    assert_eq!(h.finalizer_entries().count(), 0);
    h.verify().unwrap();
}

#[test]
fn finalizer_error_after_staging_reroot_discards_the_root_and_retries() {
    let mut h = heap(64);
    let target = object(&mut h, b"root-me", 0);
    let calls = Arc::new(AtomicU32::new(0));
    let calls_cb = calls.clone();
    h.register_finalizer(target, move |ctx| {
        let attempt = calls_cb.fetch_add(1, Ordering::SeqCst) + 1;
        // Stage a root first, then fail: the staged root must be discarded too.
        ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
        if attempt == 1 {
            return Err(FinalizerError::new("failure after staging reroot"));
        }
        Ok(())
    })
    .unwrap();

    let before = h.snapshot();
    let error = h.collect(CollectionOptions::full()).unwrap_err();
    assert!(matches!(error, Error::Finalizer(_)));
    assert_eq!(h.snapshot(), before);
    assert_eq!(h.root_entries().count(), 0);
    assert_eq!(h.finalizer_entries().count(), 1);
    h.verify().unwrap();

    let report = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(report.finalizations.len(), 1);
    assert_eq!(report.finalizations[0].roots.len(), 1);
    assert_eq!(h.root_entries().count(), 1, "retry installs exactly one root");
    assert!(h.contains(target));
    assert_eq!(h.bytes(target).unwrap(), b"root-me");
    h.verify().unwrap();
}

#[test]
fn resurrected_object_runs_same_finalizer_only_once_after_root_loss() {
    let mut h = heap(128);
    let target = object(&mut h, b"ONCE-ONLY", 0);
    let weak = h.downgrade(target).unwrap();
    let calls = Arc::new(AtomicU32::new(0));
    let calls_cb = calls.clone();
    h.register_finalizer(target, move |ctx| {
        calls_cb.fetch_add(1, Ordering::SeqCst);
        ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
        Ok(())
    })
    .unwrap();

    let first = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let resurrected_root = first.finalizations[0].roots[0];
    assert_eq!(first.weak_cleared.len(), 1);
    assert!(h.contains(target));

    // Drop the only root the finalizer installed and collect the major heap again.
    h.remove_root(resurrected_root).unwrap();
    let second = h.collect(CollectionOptions::full()).unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 1, "the one-shot finalizer must not run again");
    assert!(second.finalizations.is_empty());
    assert_eq!(second.resurrected, Vec::<Handle>::new());
    assert_eq!(second.retired, vec![target]);
    assert!(!h.contains(target));

    // No second weak event: the old clear stays the single finalization event.
    assert_eq!(second.weak_cleared.len(), 0);
    let events: Vec<_> = h.pending_weak_events().collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].collection, 1);
    assert_eq!(events[0].reason, WeakClearReason::Finalized);
    let info = h.weak_entries().find(|info| info.id == weak).unwrap();
    assert_eq!(info.target, None);
    assert_eq!(info.clear_reason, Some(WeakClearReason::Finalized));
    h.verify().unwrap();
}

#[test]
fn weak_list_distinguishes_finalized_manual_and_rebinding_shows_new_target() {
    let mut h = heap(256);
    let fin = object(&mut h, b"FIN", 0);
    let man = object(&mut h, b"MAN", 0);
    let keep = object(&mut h, b"KEEP", 0);
    h.add_root(keep, None).unwrap();

    let w_fin_a = h.downgrade(fin).unwrap(); // weak identity 1
    let w_man = h.downgrade(man).unwrap(); // weak identity 2
    let w_fin_b = h.downgrade(fin).unwrap(); // weak identity 3

    // Manual detachment before the collection: no event, reason Manual.
    assert_eq!(h.retarget_weak(w_man, None).unwrap(), Some(man));
    assert_eq!(
        h.weak_entries().find(|info| info.id == w_man).unwrap(),
        WeakInfo { id: w_man, target: None, clear_reason: Some(WeakClearReason::Manual) }
    );

    h.register_finalizer(fin, |ctx| {
        ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
        Ok(())
    })
    .unwrap();

    let report = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(
        report.weak_cleared.iter().map(|event| event.id.value()).collect::<Vec<_>>(),
        vec![1, 3]
    );
    assert!(report
        .weak_cleared
        .iter()
        .all(|event| event.reason == WeakClearReason::Finalized));
    assert_eq!(report.retired, vec![man]);
    assert_eq!(report.resurrected, vec![fin]);

    for (id, weak_id) in [(1u64, w_fin_a), (3u64, w_fin_b)] {
        let info = h.weak_entries().find(|info| info.id == weak_id).unwrap();
        assert_eq!(info.id.value(), id);
        assert_eq!(info.target, None);
        assert_eq!(info.clear_reason, Some(WeakClearReason::Finalized));
    }
    assert_eq!(
        h.weak_entries().find(|info| info.id == w_man).unwrap().clear_reason,
        Some(WeakClearReason::Manual)
    );

    // Rebind the finalization-cleared observer and the manually released one.
    assert_eq!(h.retarget_weak(w_fin_a, Some(keep)).unwrap(), None);
    assert_eq!(h.retarget_weak(w_man, Some(keep)).unwrap(), None);
    assert_eq!(
        h.weak_entries().find(|info| info.id == w_fin_a).unwrap(),
        WeakInfo { id: w_fin_a, target: Some(keep), clear_reason: None }
    );
    assert_eq!(
        h.weak_entries().find(|info| info.id == w_man).unwrap(),
        WeakInfo { id: w_man, target: Some(keep), clear_reason: None }
    );
    assert_eq!(h.weak_target(w_fin_a).unwrap(), Some(keep));
    assert_eq!(h.weak_target(w_man).unwrap(), Some(keep));

    // The diagnostic text format carries reasons through encode/decode.
    let text = encode_snapshot(&h.snapshot());
    assert_eq!(decode_snapshot(&text, DecodeLimits::default()).unwrap(), h.snapshot());
    h.verify().unwrap();
}

#[test]
fn multiple_finalizers_run_in_deterministic_handle_order_via_trait() {
    struct OrderFinalizer {
        slot: u32,
        order_log: Arc<Mutex<Vec<u32>>>,
    }

    impl Finalizer for OrderFinalizer {
        fn finalize<'a>(
            &mut self,
            ctx: &mut FinalizeContext<'a>,
        ) -> Result<(), FinalizerError> {
            self.order_log.lock().unwrap().push(self.slot);
            assert_eq!(ctx.target().slot(), self.slot);
            ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
            Ok(())
        }
    }

    let mut h = heap(256);
    let first = object(&mut h, b"first", 0); // slot 0
    let second = object(&mut h, b"second", 0); // slot 1
    let order_log = Arc::new(Mutex::new(Vec::new()));

    // Register in reverse handle order; execution must still follow handles.
    h.register_finalizer_trait(
        second,
        Box::new(OrderFinalizer { slot: second.slot(), order_log: order_log.clone() }),
    )
    .unwrap();
    h.register_finalizer_trait(
        first,
        Box::new(OrderFinalizer { slot: first.slot(), order_log: order_log.clone() }),
    )
    .unwrap();

    let report = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(*order_log.lock().unwrap(), vec![0, 1]);
    assert_eq!(
        report.finalizations.iter().map(|item| item.target.slot()).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(report.finalizations[0].order, 1);
    assert_eq!(report.finalizations[1].order, 2);
    assert_eq!(report.resurrected, vec![first, second]);
    assert_eq!(h.root_entries().count(), 2);
    assert!(h.verify().is_ok());
}

#[test]
fn finalizer_resurrection_readback_survives_compaction() {
    let mut h = heap(160);
    let junk = h
        .allocate(Allocation::new(b"junk-junk".as_slice(), 0).aligned(8))
        .unwrap();
    let target = h
        .allocate(Allocation::new(b"RESURRECT".as_slice(), 1).aligned(8))
        .unwrap();
    let child = h
        .allocate(Allocation::new(b"child-ok".as_slice(), 0).aligned(8))
        .unwrap();
    h.set_edge(target, 0, Some(child)).unwrap();
    let weak = h.downgrade(target).unwrap();
    h.register_finalizer(target, |ctx| {
        ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
        Ok(())
    })
    .unwrap();

    let report = h.collect(CollectionOptions::full().compact()).unwrap();
    assert_eq!(report.finalizations.len(), 1);
    let relocation = report.relocation.expect("compaction ran");
    assert_eq!(relocation.moved.len(), 2);
    assert!(!h.contains(junk));

    // Readback through handles whose physical locations were rewritten.
    assert!(h.contains(target) && h.contains(child));
    assert_eq!(h.bytes(target).unwrap(), b"RESURRECT");
    assert_eq!(h.bytes(child).unwrap(), b"child-ok");
    assert_eq!(h.edge(target, 0).unwrap(), Some(child));
    assert_eq!(h.object(target).unwrap().location.offset, 0);
    assert_eq!(h.object(child).unwrap().location.offset, 16);
    assert_eq!(h.weak_target(weak).unwrap(), None);
    assert_eq!(
        h.weak_entries().find(|info| info.id == weak).unwrap().clear_reason,
        Some(WeakClearReason::Finalized)
    );

    let text = encode_snapshot(&h.snapshot());
    assert_eq!(decode_snapshot(&text, DecodeLimits::default()).unwrap(), h.snapshot());
    h.verify().unwrap();
}

#[test]
fn closure_finalizer_can_use_thread_safe_shared_state() {
    let calls = Arc::new(AtomicU32::new(0));
    let calls_cb = calls.clone();
    let mut h = heap(64);
    let target = object(&mut h, b"x", 0);
    h.register_finalizer(target, move |ctx| {
        calls_cb.fetch_add(1, Ordering::SeqCst);
        // A finalizer that declines re-root lets the target retire normally.
        let _ = ctx.target();
        Ok(())
    })
    .unwrap();
    let report = h.collect(CollectionOptions::full()).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(report.finalizations.len(), 1);
    assert_eq!(report.retired, vec![target]);
    assert!(!h.contains(target));
    h.verify().unwrap();
}
