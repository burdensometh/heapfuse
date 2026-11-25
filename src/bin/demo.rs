use std::error::Error;

use heapfuse::{
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits},
    Allocation, Batch, CollectionKind, CollectionOptions, Config, Runtime,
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

fn main() -> DemoResult {
    match std::env::args().nth(1).as_deref() {
        None | Some("run") => demonstrate(),
        Some("fixture") => fixture(),
        Some(other) => Err(format!("unknown demo mode {other:?}").into()),
    }
}

