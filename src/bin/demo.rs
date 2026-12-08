use std::error::Error;

use heapfuse::{
    inspection::{decode_snapshot, encode_snapshot, DecodeLimits},
    Allocation, Batch, CollectionKind, CollectionOptions, Config, Runtime, WindowRequest,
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

fn demonstrate_reservation() -> DemoResult {
    // Deterministic layout (capacity 256, every extent 8-aligned):
    //   fix1 0..16 (pinned) | before 16..24 | cross_left 24..48 |
    //   inside 48..64 | cross_right 64..88 | after 88..96 | fix2 96..128 (pinned)
    // Window W = 40..80 cuts through cross_left and cross_right and covers
    // inside completely.
    let mut heap = Runtime::new(Config {
        capacity: 256,
        promotion_age: 2,
        max_edge_slots: 16,
    })?;
    let fix1 = heap.allocate(Allocation::new(&[0xA1u8; 16], 0).aligned(8))?;
    let before = heap.allocate(Allocation::new(b"before!!", 0).aligned(8))?;
    let cross_left = heap.allocate(Allocation::new(&[2u8; 24], 0).aligned(8))?;
    let inside = heap.allocate(Allocation::new(&[3u8; 16], 0).aligned(8))?;
    let cross_right = heap.allocate(Allocation::new(&[4u8; 24], 0).aligned(8))?;
    let after = heap.allocate(Allocation::new(b"after!!!", 0).aligned(8))?;
    let fix2 = heap.allocate(Allocation::new(&[0xB2u8; 32], 0).aligned(8))?;
    heap.pin(fix1)?;
    heap.pin(fix2)?;

    let receipt = heap.reserve_window(WindowRequest::new(40, 40).aligned(8))?;
    assert_eq!(receipt.range, 40..80);
    assert_eq!(receipt.moved_count(), 3);
    // Objects wholly outside the window and both fixed objects keep addresses.
    assert_eq!(heap.object(fix1)?.location.offset, 0);
    assert_eq!(heap.object(fix2)?.location.offset, 96);
    assert_eq!(heap.object(before)?.location.offset, 16);
    assert_eq!(heap.object(after)?.location.offset, 88);
    assert_eq!(heap.bytes(fix1)?, &[0xA1u8; 16]);
    assert_eq!(heap.bytes(fix2)?, &[0xB2u8; 32]);
    assert_eq!(heap.bytes(cross_left)?, &[2u8; 24]);
    assert_eq!(heap.bytes(inside)?, &[3u8; 16]);
    assert_eq!(heap.bytes(cross_right)?, &[4u8; 24]);

    // Ordinary allocation cannot use the reserved span; first fit lands in the
    // high tail after the evacuated objects (192..224).
    let normal = heap.allocate(Allocation::new(&[0x77u8; 32], 0).aligned(8))?;
    assert_eq!(heap.object(normal)?.location.offset, 192);
    assert_eq!(heap.space().reserved, 40);

    // Direct compaction respects the reservation barrier and audits cleanly.
    let pre_compact = heap.snapshot();
    let report = heap.compact()?;
    let post_compact = heap.snapshot();
    assert!(pre_compact.audit_relocation(&post_compact, &report).passed());
    assert_eq!(heap.window_lease(receipt.id)?.range, 40..80);

    // The holder completes the pending allocation exactly in the window.
    let held = heap.allocate_window(receipt.id, Allocation::new(&[0xEEu8; 40], 0).aligned(8))?;
    assert_eq!(heap.object(held)?.location.offset, 40);
    assert_eq!(heap.bytes(held)?, &[0xEEu8; 40]);
    heap.verify()?;

    println!(
        "reserve=pass window=40..80 fixed=2 moved={} normal_offset={} compact=pass held_offset=40",
        receipt.moved_count(),
        heap.object(normal)?.location.offset,
    );
    Ok(())
}

fn main() -> DemoResult {
    match std::env::args().nth(1).as_deref() {
        None | Some("run") => demonstrate(),
        Some("fixture") => fixture(),
        Some("reserve") => demonstrate_reservation(),
        Some(other) => Err(format!("unknown demo mode {other:?}").into()),
    }
}

