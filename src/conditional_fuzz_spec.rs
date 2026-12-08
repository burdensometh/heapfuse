//! Deterministic differential verification: the collector's actual survival
//! set must equal the independent `Snapshot::reachability` fixed point and
//! the full receipt audit for randomized graphs, generations, root churn,
//! compacting collections, and conditional slots.
use crate::{Allocation, CollectionKind, CollectionOptions, Config, Handle, Runtime};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> usize {
        (self.next() % n) as usize
    }

    fn chance(&mut self, p: f64) -> bool {
        (self.next() as f64 / u64::MAX as f64) < p
    }
}

fn run_seed(seed: u64) -> Result<(), String> {
    let mut rng = Rng(seed | 1);
    let promotion_age = 1 + rng.below(3) as u32;
    let mut h = Runtime::new(Config {
        capacity: 4096,
        promotion_age,
        max_edge_slots: 32,
    })
    .map_err(|e| format!("config: {e}"))?;

    let object_count = 6 + rng.below(10);
    let mut handles = Vec::new();
    for _ in 0..object_count {
        let byte_len = 1 + rng.below(10);
        let edge_slots = rng.below(4);
        let bytes: Vec<u8> = (0..byte_len)
            .map(|i| ((rng.next() % 256) as u8) | if i == 0 { 1 } else { 0 })
            .collect();
        handles.push(
            h.allocate(Allocation::new(&bytes, edge_slots))
                .map_err(|e| format!("allocate: {e}"))?,
        );
    }

    for &source in &handles {
        let slots = h.object(source).unwrap().edge_slots;
        for slot in 0..slots {
            if rng.chance(0.5) {
                let target = handles[rng.below(handles.len() as u64)];
                h.set_edge(source, slot, Some(target)).map_err(|e| format!("edge: {e}"))?;
            }
        }
    }

    let mut roots = Vec::new();
    for &handle in &handles {
        if rng.chance(0.45) {
            roots.push(h.add_root(handle, None).map_err(|e| format!("root: {e}"))?);
        }
    }

    for _ in 0..rng.below(7) {
        let holder = handles[rng.below(handles.len() as u64)];
        let key = handles[rng.below(handles.len() as u64)];
        let value = handles[rng.below(handles.len() as u64)];
        h.register_conditional(holder, key, value)
            .map_err(|e| format!("conditional: {e}"))?;
    }

    // Warmup cycles age objects into the old generation and exercise the
    // remembered set and conditional reconciliation across rounds.
    for _ in 0..rng.below(3) {
        if !rng.chance(0.7) {
            continue;
        }
        h.collect(CollectionOptions::young()).map_err(|e| format!("warmup collect: {e}"))?;
        for _ in 0..rng.below(4) {
            let source = handles[rng.below(handles.len() as u64)];
            if !h.contains(source) {
                continue;
            }
            let slots = h.object(source).unwrap().edge_slots;
            if slots > 0 && rng.chance(0.6) {
                let slot = rng.below(slots as u64);
                let target = if rng.chance(0.7) {
                    let candidate = handles[rng.below(handles.len() as u64)];
                    h.contains(candidate).then_some(candidate)
                } else {
                    None
                };
                h.set_edge(source, slot, target).map_err(|e| format!("mutate edge: {e}"))?;
            }
        }
        if rng.chance(0.3) && !roots.is_empty() {
            let index = rng.below(roots.len() as u64);
            let root = roots.remove(index);
            h.remove_root(root).map_err(|e| format!("remove root: {e}"))?;
        }
        if rng.chance(0.25) {
            let handle = handles[rng.below(handles.len() as u64)];
            if h.contains(handle) {
                roots.push(h.add_root(handle, None).map_err(|e| format!("add root: {e}"))?);
            }
        }
    }

    let kind = if rng.chance(0.5) { CollectionKind::Young } else { CollectionKind::Full };
    let compact = rng.chance(0.5);
    let before = h.snapshot();
    let options = match kind {
        CollectionKind::Young => CollectionOptions::young(),
        CollectionKind::Full => CollectionOptions::full(),
    };
    let options = if compact { options.compact() } else { options };
    let report = h.collect(options).map_err(|e| format!("final collect: {e}"))?;
    let after = h.snapshot();

    let audit = before.audit_collection(&after, &report);
    if !audit.passed() {
        return Err(format!(
            "seed={seed} kind={kind:?} compact={compact} promotion_age={promotion_age} \
             issues={:?} retired={:?} conditional_cleared={}",
            audit.issues,
            report
                .retired
                .iter()
                .map(Handle::to_string)
                .collect::<Vec<_>>()
                .join(","),
            report.conditional_cleared.len(),
        ));
    }
    h.verify().map_err(|e| format!("verify: {e}"))?;

    let oracle = before.reachability(kind);
    let actual: std::collections::BTreeSet<Handle> = after.objects.keys().copied().collect();
    if oracle.survivors != actual {
        return Err(format!(
            "seed={seed} {kind:?} survivor mismatch\noracle={:?}\nactual={:?}",
            oracle.survivors, actual
        ));
    }
    Ok(())
}

#[test]
fn randomized_graphs_agree_with_independent_verifier() {
    let mut failures = Vec::new();
    for seed in 1..=300u64 {
        if let Err(message) = run_seed(seed * 7919 + 13) {
            failures.push(message);
            if failures.len() >= 5 {
                break;
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}
