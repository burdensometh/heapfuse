use std::error::Error;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use heapfuse::finalizer::{FinalizeContext, Finalizer, FinalizerError};
use heapfuse::{
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits},
    Allocation, Batch, CollectionKind, CollectionOptions, Config, Runtime, WeakClearReason,
    WeakId,
};

type DemoResult = Result<(), Box<dyn Error>>;

fn fixture() -> DemoResult {
    let mut heap = Runtime::new(Config {
        capacity: 32,
        promotion_age: 2,
        max_edge_slots: 4,
    })?;
    let rooted = heap.allocate(Allocation::new(b"AB", 0))?;
    let observed = heap.allocate(Allocation::new(b"c", 0))?;
    heap.add_root(rooted, None)?;
    heap.downgrade(observed)?;
    heap.collect(CollectionOptions::full())?;
    print!("{}", encode_snapshot(&heap.snapshot()));
    Ok(())
}

fn demonstrate() -> DemoResult {
    let mut heap = Runtime::new(Config {
        capacity: 96,
        promotion_age: 2,
        max_edge_slots: 16,
    })?;
    let prefix = heap.allocate(Allocation::new(b"discard!", 0).aligned(8))?;
    let fixed = heap.allocate(Allocation::new(b"fixed!!!", 0).aligned(8))?;
    let filler = heap.allocate(Allocation::new(b"filler!!", 0).aligned(8))?;
    let owner = heap.allocate(Allocation::new(b"owner---", 1).aligned(8))?;
    let child = heap.allocate(Allocation::new(b"child---", 0).aligned(8))?;
    let pin = heap.pin(fixed)?;
    let scope = heap.open_scope(None)?;
    heap.add_root(owner, Some(scope))?;
    let weak = heap.downgrade(filler)?;
    let mut batch = Batch::new();
    batch.link(owner, 0, Some(child)).write(child, 5, &b"+++"[..]);
    heap.apply_batch(&batch)?;

    let before = heap.snapshot();
    let report = heap.collect(CollectionOptions::full().compact())?;
    let after = heap.snapshot();
    let audit = before.audit_collection(&after, &report);
    assert!(audit.passed(), "{:?}", audit.issues);
    assert!(!heap.contains(prefix));
    assert_eq!(heap.bytes(child)?, b"child+++");
    assert_eq!(heap.weak_target(weak)?, None);
    assert_eq!(heap.pin_info(pin)?.location.offset, 8);
    assert_eq!(heap.object(owner)?.location.offset, 16);
    assert_eq!(heap.object(child)?.location.offset, 24);
    assert_eq!(decode_snapshot(&encode_snapshot(&after), DecodeLimits::default())?, after);
    heap.verify()?;
    let graph = after.reachability(CollectionKind::Full);
    println!(
        "round={} retired={} moved={} weak_cleared={} live={} child_offset={} audit=pass",
        report.collection,
        report.retired.len(),
        report.relocation.as_ref().unwrap().moved.len(),
        report.weak_cleared.len(),
        graph.survivors.len(),
        heap.object(child)?.location.offset
    );
    Ok(())
}

/// Scripted finalizer that prints the observation order and verifies the
/// weak-clear-before-finalizer contract while it runs.
struct OrderFinalizer {
    weak: WeakId,
    expected: &'static [u8],
}

impl Finalizer for OrderFinalizer {
    fn finalize<'a>(
        &mut self,
        ctx: &mut FinalizeContext<'a>,
    ) -> Result<(), FinalizerError> {
        let weak_now = ctx
            .weak_target(self.weak)
            .map_err(|error| FinalizerError::new(error.to_string()))?;
        let reason = ctx.weak_clear_reason(self.weak);
        let bytes = ctx
            .bytes()
            .map_err(|error| FinalizerError::new(error.to_string()))?;
        println!(
            "finalize: order={} phase=observe target={} weak={} weak_target={weak_now:?} \
             reason={reason:?} bytes={}",
            ctx.order(),
            ctx.target(),
            self.weak,
            String::from_utf8_lossy(bytes),
        );
        if weak_now != None {
            return Err(FinalizerError::new("weak reference still live at finalizer observation"));
        }
        if reason != Some(WeakClearReason::Finalized) {
            return Err(FinalizerError::new("weak clear reason is not Finalized"));
        }
        if bytes != self.expected {
            return Err(FinalizerError::new("target payload changed before finalization"));
        }
        let root = ctx
            .reroot(None)
            .map_err(|error| FinalizerError::new(error.to_string()))?;
        println!(
            "finalize: order={} phase=reroot target={} root={root}",
            ctx.order(),
            ctx.target()
        );
        Ok(())
    }
}

/// Runnable entry for ordering + resurrection readback + weak reason list.
fn finalize_demo() -> DemoResult {
    let mut heap = Runtime::new(Config {
        capacity: 192,
        promotion_age: 2,
        max_edge_slots: 16,
    })?;
    let child = heap.allocate(Allocation::new(b"child---ok", 0).aligned(8))?;
    let target = heap.allocate(Allocation::new(b"RESURRECT", 1).aligned(8))?;
    heap.set_edge(target, 0, Some(child))?;
    let w_target = heap.downgrade(target)?;

    let manual = heap.allocate(Allocation::new(b"manual", 0))?;
    let w_manual = heap.downgrade(manual)?;
    heap.retarget_weak(w_manual, None)?;

    let keep = heap.allocate(Allocation::new(b"keep!!", 0).aligned(8))?;
    heap.add_root(keep, None)?;

    heap.register_finalizer_trait(
        target,
        Box::new(OrderFinalizer { weak: w_target, expected: b"RESURRECT" }),
    )?;

    println!(
        "finalize: setup target={target} child={child} weak={w_target} manual_weak={w_manual} keep={keep}"
    );
    let report = heap.collect(CollectionOptions::full().compact())?;
    println!(
        "finalize: round={} finalized={} resurrected={:?} retired={:?} weak_events={}",
        report.collection,
        report.finalizations.len(),
        report.resurrected,
        report.retired,
        report.weak_cleared.len(),
    );

    assert_eq!(report.finalizations.len(), 1);
    assert_eq!(report.weak_cleared.len(), 1);
    assert_eq!(report.weak_cleared[0].reason, WeakClearReason::Finalized);
    assert_eq!(report.weak_cleared[0].former_target, target);
    assert!(heap.contains(target) && heap.contains(child));

    // Post-resurrection readback through (possibly relocated) handles.
    assert_eq!(heap.bytes(target)?, b"RESURRECT");
    assert_eq!(heap.bytes(child)?, b"child---ok");
    assert_eq!(heap.edge(target, 0)?, Some(child));
    let root = report.finalizations[0].roots[0];
    assert_eq!(heap.root(root)?.target, target);
    println!(
        "finalize: readback target_bytes={:?} child_bytes={:?} target_edge0={:?} root={root}",
        String::from_utf8_lossy(heap.bytes(target)?),
        String::from_utf8_lossy(heap.bytes(child)?),
        heap.edge(target, 0)?,
    );

    let target_weak = heap.weak_entries().find(|info| info.id == w_target).unwrap();
    println!(
        "finalize: weak_list id={} target={:?} reason={:?}",
        target_weak.id.value(),
        target_weak.target,
        target_weak.clear_reason,
    );
    assert_eq!(target_weak.target, None);
    assert_eq!(target_weak.clear_reason, Some(WeakClearReason::Finalized));

    let manual_weak_info = heap.weak_entries().find(|info| info.id == w_manual).unwrap();
    println!(
        "finalize: weak_list id={} target={:?} reason={:?}",
        manual_weak_info.id.value(),
        manual_weak_info.target,
        manual_weak_info.clear_reason,
    );
    assert_eq!(manual_weak_info.clear_reason, Some(WeakClearReason::Manual));

    // Rebind the finalization-cleared observer; the list shows the new target.
    heap.retarget_weak(w_target, Some(keep))?;
    let rebound = heap.weak_entries().find(|info| info.id == w_target).unwrap();
    println!(
        "finalize: rebind id={} target={:?} reason={:?}",
        rebound.id.value(),
        rebound.target,
        rebound.clear_reason,
    );
    assert_eq!(rebound.target, Some(keep));
    assert_eq!(rebound.clear_reason, None);

    let snapshot = heap.snapshot();
    assert_eq!(decode_snapshot(&encode_snapshot(&snapshot), DecodeLimits::default())?, snapshot);
    heap.verify()?;
    println!("finalize: audit=pass");
    Ok(())
}

/// Finalizer that fails twice and succeeds on the third attempt, proving the
/// failed round leaves the heap untouched and the registration retries.
struct RetryFinalizer {
    weak: WeakId,
    attempts: Arc<AtomicU32>,
}

impl Finalizer for RetryFinalizer {
    fn finalize<'a>(
        &mut self,
        ctx: &mut FinalizeContext<'a>,
    ) -> Result<(), FinalizerError> {
        let attempt = self.attempts.fetch_add(1, Ordering::SeqCst) + 1;
        let reason = ctx.weak_clear_reason(self.weak);
        println!(
            "finalize-retry: attempt={} observe target={} weak_reason={reason:?} bytes={}",
            attempt,
            ctx.target(),
            String::from_utf8_lossy(ctx.bytes().map_err(|e| FinalizerError::new(e.to_string()))?),
        );
        if attempt < 3 {
            return Err(FinalizerError::new(format!("injected finalizer failure #{attempt}")));
        }
        ctx.reroot(None).map_err(|error| FinalizerError::new(error.to_string()))?;
        println!("finalize-retry: attempt={} rerooted target={}", attempt, ctx.target());
        Ok(())
    }
}

fn finalize_retry_demo() -> DemoResult {
    let mut heap = Runtime::new(Config {
        capacity: 128,
        promotion_age: 2,
        max_edge_slots: 8,
    })?;
    let target = heap.allocate(Allocation::new(b"retry-bytes!", 0))?;
    let weak = heap.downgrade(target)?;
    let attempts = Arc::new(AtomicU32::new(0));
    heap.register_finalizer_trait(
        target,
        Box::new(RetryFinalizer { weak, attempts: attempts.clone() }),
    )?;

    let before = heap.snapshot();
    let revision_before = heap.revision();
    for expected_attempt in 1..=2u32 {
        match heap.collect(CollectionOptions::full()) {
            Err(heapfuse::Error::Finalizer(failure)) => {
                println!("finalize-retry: round rejected: {failure}");
            }
            Ok(report) => {
                return Err(format!("expected finalizer failure on attempt {expected_attempt}, got report {:?}", report.collection).into());
            }
            Err(other) => return Err(other.into()),
        }
        assert_eq!(attempts.load(Ordering::SeqCst), expected_attempt);
        assert_eq!(heap.snapshot(), before);
        assert_eq!(heap.revision(), revision_before);
        assert_eq!(heap.weak_target(weak)?, Some(target));
        assert_eq!(heap.root_entries().count(), 0);
        assert!(heap.pending_weak_events().next().is_none());
        println!(
            "finalize-retry: rollback verified revision={} weak_target={:?} roots={} bytes={:?}",
            heap.revision(),
            heap.weak_target(weak)?,
            heap.root_entries().count(),
            String::from_utf8_lossy(heap.bytes(target)?)
        );
        heap.verify()?;
    }

    let report = heap.collect(CollectionOptions::full())?;
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    assert_eq!(report.finalizations.len(), 1);
    assert_eq!(report.weak_cleared.len(), 1);
    assert_eq!(report.weak_cleared[0].reason, WeakClearReason::Finalized);
    assert_eq!(heap.bytes(target)?, b"retry-bytes!");
    assert_eq!(heap.weak_target(weak)?, None);
    assert_eq!(heap.root_entries().count(), 1);
    heap.verify()?;
    println!("finalize-retry: succeeded on attempt 3; readback bytes={:?} audit=pass",
        String::from_utf8_lossy(heap.bytes(target)?));
    Ok(())
}

fn main() -> DemoResult {
    match std::env::args().nth(1).as_deref() {
        None | Some("run") => demonstrate(),
        Some("fixture") => fixture(),
        Some("finalize") => finalize_demo(),
        Some("finalize-retry") => finalize_retry_demo(),
        Some(other) => Err(format!("unknown demo mode {other:?}").into()),
    }
}

