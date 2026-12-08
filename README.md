# HeapFuse

HeapFuse is a safe Rust library for a small, embedded managed heap. It stores
object payloads in a fixed-capacity byte arena. Hosts can link objects, register
strong roots and pins, collect unreachable objects, move live objects, and
observe weak reference retirement.

```rust
use heapfuse::{Allocation, Batch, CollectionOptions, Config, Runtime};

let mut heap = Runtime::new(Config::default())?;
let owner = heap.allocate(Allocation::new(b"owner", 1))?;
let child = heap.allocate(Allocation::new(b"child", 0))?;
let root = heap.add_root(owner, None)?;
let mut batch = Batch::new();
batch.link(owner, 0, Some(child)).write(child, 0, b"C".as_slice());
heap.apply_batch(&batch)?;

let before = heap.snapshot();
let report = heap.collect(CollectionOptions::full().compact())?;
assert!(before.audit_collection(&heap.snapshot(), &report).passed());
assert_eq!(heap.bytes(child)?, b"Child");
heap.remove_root(root)?;
# Ok::<(), heapfuse::Error>(())
```

A handle contains a slot and a reuse stamp. Use a handle only with the runtime
that issued it. A handle alone does not keep its object alive. Roots keep an
object alive, and a pin also fixes its physical location until the last pin
lease is released. The bytes slice is borrowed and cannot outlive a mutable
heap operation.

A young collection treats old objects as remaining in the heap, even if none
of the current roots reaches them. The write barrier records old-to-young
slots. Full collection starts from explicit roots and pins. A surviving
young object advances its age and becomes old at the configured age. Strong
edges preserve transitively reachable targets. Weak entries clear when the
exact target retires and publish events in collection and observer order.

Mutations can combine byte writes and strong slot edits. Every operation is
validated against the logical state at its position in the batch. A failed
comparison or invalid address leaves bytes and edges unchanged. For exclusive
access across host threads, `barrier::shared` provides a mutex-backed runtime
and optimistic edits guarded by observations or a revision.

A major collection can run as a segmented, interleaved cycle instead of one
safepoint. `begin_incremental_collection` opens a full-collection marker, and
each `mark_step(slot_budget)` reads at most that many strong edge slots; gray
objects keep a per-object scan cursor, so one high-fanout object is suspended
mid-array and resumed on the next call. Normal batches, root changes, and
allocations remain valid while the cycle is open. The write barrier re-grays a
fully scanned source when one of its edges is stored, arms a root reseed on
root table changes, and marks new allocations on arrival. Pure byte writes
carry no references and never rescan an edge; rejected batches validate before
mutating, so neither can move the marking basis. `commit_incremental_collection`
performs an exact final closure at the quiet safepoint through the same
segmented engine, so the committed result equals a full collection at the
commit revision: newly reachable chains survive and objects that lost their
last root or edge are retired, with promotion, optional compaction, remembered
set, and weak clearing handled exactly as in `collect`. Retirement and weak
invalidations are not published before the commit;
`cancel_incremental_collection` discards the marker and leaves the next
ordinary collection unaffected. `IncrementalProgress` reports segment and
cycle counters, including rescans, root reseeds, and allocations born marked.

Direct compaction is independent of tracing. It preserves live handles,
payloads, alignment, and fixed locations. Plans are tied to a heap revision
and become stale on intervening heap changes. The collector can also compact
as part of a single collection commit. When an injected fault interrupts
that operation, the pre-collection state remains available.

The crate exposes optional record layouts, precise guest stack frames,
collection policy, and bounded fan-out for weak observer events. Inspection
captures immutable snapshots, derives retention paths and components from raw
objects, compares space and move receipts, and detects disagreement with the
remembered index. The `HEAPFUSE/1` text format serializes observations for
offline inspection.

## Build and run

Use Rust and Cargo 1.85.1 on Linux for reproducible baseline checks. The crate
has no package dependencies.

```sh
cargo build --frozen --all-targets
cargo test --frozen --all-targets
cargo run --frozen --bin heapfuse-demo -- run
cargo run --frozen --bin heapfuse-demo -- incremental
cargo run --frozen --quiet --bin heapfuse-demo -- fixture | diff -u fixtures/retired-weak.hf1 -
```

The first demo creates a fragmented heap, checks roots and weak events, and
reads payload bytes through a relocated child handle. Expected output:

```text
round=1 retired=2 moved=2 weak_cleared=1 live=3 child_offset=24 audit=pass
```

The incremental demo opens a segmented major collection, edits a scanned
object's edges, withdraws a root between bounded steps, and shows that
cancellation publishes nothing before an ordinary collection runs normally.

