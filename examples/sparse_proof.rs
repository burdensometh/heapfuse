//! Runnable proof for the sparse remembered-set contract.
//!
//! Scenario from the task: one old object with 4096 edge slots and exactly
//! two cross-generation edges (slots 17 and 4081) pointing at the SAME young
//! object that has a weak observer.
//!
//!   cargo run --frozen --example sparse_proof
//!
//! It prints the instrumented old-edge-slot read counts for the single slot
//! edit and the immediately following young collection (both must be <= 128),
//! the independent live-graph retention path, the collection audit, and the
//! weak event produced when the last shared edge is removed and the next
//! young collection runs.

use std::error::Error;

use heapfuse::{
    inspection::PathStep, Allocation, Batch, CollectionOptions, Config, Generation, RememberedEdge,
    Runtime,
};

const SLOTS: usize = 4096;
const LIMIT: u64 = 128;

fn main() -> Result<(), Box<dyn Error>> {
    let mut h = Runtime::new(Config {
        capacity: 64,
        promotion_age: 4,
        max_edge_slots: SLOTS,
    })?;

    let owner = h.allocate(Allocation::new(b"old", SLOTS))?;
    let _root = h.add_root(owner, None)?;
    // Promote the 4096-slot owner to the old generation.
    for _ in 0..4 {
        h.collect(CollectionOptions::young())?;
    }
    assert_eq!(h.object(owner)?.generation, Generation::Old);

    let target = h.allocate(Allocation::new(b"child", 0))?;
    let weak = h.downgrade(target)?;
    h.set_edge(owner, 17, Some(target))?;
    h.set_edge(owner, 4081, Some(target))?;
    let initial_index: Vec<RememberedEdge> = h.remembered_edges().collect();
    assert_eq!(initial_index.len(), 2);
    h.verify()?;

    println!("== setup ==");
    println!("old owner={owner} slots={SLOTS}; two cross-gen edges -> same young target={target}");
    println!("remembered index: {initial_index:?}");

    // ---- Step 1: change exactly one slot (delete edge at slot 17) ----
    let meter_before_edit = h.edge_slot_read_count();
    let mut edit = Batch::new();
    edit.link(owner, 17, None);
    let receipt = h.apply_batch(&edit)?;
    let edit_reads = h.edge_slot_read_count() - meter_before_edit;
    let index_after_edit: Vec<RememberedEdge> = h.remembered_edges().collect();

    println!();
    println!("== step 1: single slot edit owner[17] -> None ==");
    println!(
        "real old edge-slot reads (meter delta): {edit_reads}  receipt.remembered_slots_examined: {}",
        receipt.remembered_slots_examined
    );
    assert_eq!(receipt.remembered_slots_examined as u64, edit_reads);
    assert!(edit_reads <= LIMIT, "edit read {edit_reads} > {LIMIT}");
    assert_eq!(
        index_after_edit,
        vec![RememberedEdge {
            source: owner,
            slot: 4081,
            target
        }],
        "only the deleted slot leaves the sparse index"
    );

    // ---- Step 2: the immediately following young collection ----
    let before_gc = h.snapshot();
    let meter_before_gc = h.edge_slot_read_count();
    let minor = h.collect(CollectionOptions::young())?;
    let gc_reads = h.edge_slot_read_count() - meter_before_gc;
    let after_gc = h.snapshot();

    println!();
    println!(
        "== step 2: immediately following young collection #{:?} ==",
        minor.collection
    );
    println!(
        "real old edge-slot reads (meter delta): {gc_reads}  mark_work.remembered_slots_examined: {}",
        minor.mark_work.remembered_slots_examined
    );
    assert_eq!(minor.mark_work.remembered_slots_examined as u64, gc_reads);
    assert!(gc_reads <= LIMIT, "young GC read {gc_reads} > {LIMIT}");

    let audit = before_gc.audit_collection(&after_gc, &minor);
    assert!(audit.passed(), "audit issues: {:?}", audit.issues);
    let graph = after_gc.reachability(heapfuse::CollectionKind::Young);
    let path = graph.path_to(target).expect("target must be reachable");
    let path_slots: Vec<PathStep> = path.steps;
    println!(
        "retired={:?} promoted={:?} weak_cleared={}",
        minor.retired,
        minor.promoted,
        minor.weak_cleared.len()
    );
    println!("independent live graph retains target via path: {path_slots:?}");
    assert_eq!(
        path_slots,
        vec![PathStep {
            source: owner,
            slot: 4081,
            target
        }]
    );
    assert!(graph.survivors.contains(&target));
    assert_eq!(h.weak_target(weak)?, Some(target));
    h.verify()?;
    println!("audit=pass; weak target still alive via shared slot 4081 (deleting one edge did not reclaim)");

    // ---- Step 3: delete the last edge; next young round releases ----
    h.set_edge(owner, 4081, None)?;
    assert_eq!(h.remembered_edges().count(), 0);
    let before_release = h.snapshot();
    let release = h.collect(CollectionOptions::young())?;
    let after_release = h.snapshot();
    let release_audit = before_release.audit_collection(&after_release, &release);
    assert!(
        release_audit.passed(),
        "release audit issues: {:?}",
        release_audit.issues
    );

    println!();
    println!("== step 3: delete last edge owner[4081] -> None, then young collection ==");
    println!("retired={:?}", release.retired);
    println!("weak events={:?}", release.weak_cleared);
    assert_eq!(release.retired, vec![target]);
    assert_eq!(release.weak_cleared.len(), 1);
    assert_eq!(release.weak_cleared[0].former_target, target);
    assert_eq!(h.weak_target(weak)?, None);
    let drained = h.drain_weak_events(8)?;
    assert_eq!(drained, release.weak_cleared);
    h.verify()?;
    println!("audit=pass; last edge removal released target in the next round and published 1 weak event");

    println!();
    println!(
        "PROOF PASS: 4096-slot old object / 2 cross-gen edges -> edit reads {edit_reads} (<= {LIMIT}), \
         next young GC reads {gc_reads} (<= {LIMIT}); live graph, collection audit and weak event all agree."
    );
    Ok(())
}
