use std::error::Error;

use heapfuse::{
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits},
    Allocation, Batch, CollectionKind, CollectionOptions, Config, Runtime,
};

type DemoResult = Result<(), Box<dyn Error>>;

/// Drive an open incremental cycle to its drained marker state.
fn mark_to_quiet(heap: &mut Runtime, budget: usize) {
    loop {
        let progress = heap.mark_step(budget).unwrap();
        if progress.complete {
            return;
        }
    }
}

/// Segmented major collection with a mutator interleaving edge edits, a root
/// withdrawal, byte writes, and an allocation between bounded mark steps.
fn incremental() -> DemoResult {
    let mut heap = Runtime::new(Config {
        capacity: 256,
        promotion_age: 2,
        max_edge_slots: 16,
    })?;

    let anchor = heap.allocate(Allocation::new(b"anchor", 2))?;
    let detached = heap.allocate(Allocation::new(b"detach", 1))?;
    let leaf = heap.allocate(Allocation::new(b"leaf", 0))?;
    heap.set_edge(detached, 0, Some(leaf))?;
    let anchor_root = heap.add_root(anchor, None)?;
    let detached_root = heap.add_root(detached, None)?;
    let weak = heap.downgrade(leaf)?;

    // Scenario 1: a scanned object gets a new outgoing edge.
    heap.begin_incremental_collection(CollectionOptions::full())?;
    let parked = heap.mark_step(1)?;
    println!(
        "step budget=1 slots={} gray={} complete={}",
        parked.slots_scanned, parked.gray_objects, parked.complete
    );
    mark_to_quiet(&mut heap, 2);

    let newcomer = heap.allocate(Allocation::new(b"fresh", 0))?;
    let mut batch = Batch::new();
    batch.link(anchor, 0, Some(newcomer)).write(anchor, 0, b"A");
    heap.apply_batch(&batch)?;
    let dirty = heap.incremental_progress()?;
    println!(
        "black-source edge edit: dirty={} roots_dirty={}",
        dirty.dirty_objects, dirty.roots_dirty
    );

    // Scenario 2: a root is withdrawn between segments. The disconnected
    // chain must be reclaimed at commit, not retained by its earlier mark.
    heap.remove_root(detached_root)?;
    println!(
        "root withdrawn: roots_dirty={}",
        heap.incremental_progress()?.roots_dirty
    );
    mark_to_quiet(&mut heap, 2);

    let before = heap.snapshot();
    let report = heap.commit_incremental_collection()?;
    assert!(before.audit_collection(&heap.snapshot(), &report).passed());
    println!(
        "commit: steps={} rescans={} reseeds={} born_marked={} retired={} weak_cleared={}",
        report.mark_work.incremental_steps,
        report.mark_work.rescanned_objects,
        report.mark_work.root_reseeds,
        report.mark_work.allocations_born_marked,
        report.retired.len(),
        report.weak_cleared.len(),
    );
    assert!(heap.contains(anchor) && heap.contains(newcomer));
    assert!(!heap.contains(detached) && !heap.contains(leaf));
    assert_eq!(heap.weak_target(weak)?, None);

    // Scenario 3: cancellation publishes nothing; the next ordinary
    // collection behaves as if the abandoned cycle never existed.
    let survivor = heap.allocate(Allocation::new(b"survive", 0))?;
    let abandoned = heap.allocate(Allocation::new(b"abandon", 0))?;
    heap.add_root(survivor, None)?;
    let calm = heap.snapshot();
    heap.begin_incremental_collection(CollectionOptions::full())?;
    heap.mark_step(1)?;
    heap.cancel_incremental_collection()?;
    assert_eq!(heap.snapshot(), calm);
    assert!(heap.contains(abandoned));
    let ordinary = heap.collect(CollectionOptions::full())?;
    assert!(!heap.contains(abandoned));
    assert_eq!(heap.root(anchor_root)?.target, anchor);
    heap.verify()?;
    println!(
        "cancel: published nothing; following full collection retired={} live={}",
        ordinary.retired.len(),
        heap.snapshot().reachability(CollectionKind::Full).survivors.len()
    );
    Ok(())
}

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

fn main() -> DemoResult {
    match std::env::args().nth(1).as_deref() {
        None | Some("run") => demonstrate(),
        Some("fixture") => fixture(),
        Some("incremental") => incremental(),
        Some(other) => Err(format!("unknown demo mode {other:?}").into()),
    }
}

