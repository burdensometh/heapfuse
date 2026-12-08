use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::{barrier::RememberedEdge, CollectionKind, Generation, Handle};

use super::Snapshot;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Seed {
    Root(u64),
    Pin(u64),
    OldObject(Handle),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PathStep {
    pub source: Handle,
    pub slot: usize,
    pub target: Handle,
}

/// A conditional edge traversed while reconstructing a retention path. The
/// conditional retains `value` only while `holder` and `key` are both live;
/// the path continues through the holder's own retention chain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConditionalPathStep {
    pub id: u64,
    pub holder: Handle,
    pub key: Handle,
    pub value: Handle,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetentionPath {
    pub seed: Seed,
    pub origin: Handle,
    pub steps: Vec<PathStep>,
    pub conditional_steps: Vec<ConditionalPathStep>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Origin {
    Seed(Seed),
    Edge(PathStep),
    Conditional { id: u64, holder: Handle, key: Handle },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Reachability {
    pub survivors: BTreeSet<Handle>,
    pub unreachable: BTreeSet<Handle>,
    origins: BTreeMap<Handle, Origin>,
}

impl Reachability {
    pub fn path_to(&self, target: Handle) -> Option<RetentionPath> {
        let mut handle = target;
        let mut steps = Vec::new();
        let mut conditional_steps = Vec::new();
        loop {
            match self.origins.get(&handle)? {
                Origin::Seed(seed) => {
                    steps.reverse();
                    conditional_steps.reverse();
                    return Some(RetentionPath {
                        seed: *seed,
                        origin: handle,
                        steps,
                        conditional_steps,
                    });
                }
                Origin::Edge(step) => {
                    steps.push(*step);
                    handle = step.source;
                }
                Origin::Conditional { id, holder, key } => {
                    conditional_steps.push(ConditionalPathStep {
                        id: *id,
                        holder: *holder,
                        key: *key,
                        value: handle,
                    });
                    // The conditional is justified by its holder condition;
                    // follow the holder's retention chain.
                    handle = *holder;
                }
            }
        }
    }

    pub fn retained_bytes(&self, snapshot: &Snapshot) -> usize {
        self.survivors.iter().filter_map(|handle| snapshot.objects.get(handle))
            .map(|object| object.bytes.len()).sum()
    }
}

#[derive(Default)]
struct Walk {
    queue: VecDeque<Handle>,
    origins: BTreeMap<Handle, Origin>,
}

impl Walk {
    fn enqueue(&mut self, handle: Handle, origin: Origin) {
        if let std::collections::btree_map::Entry::Vacant(entry) = self.origins.entry(handle) {
            entry.insert(origin);
            self.queue.push_back(handle);
        }
    }
}

impl Snapshot {
    /// Compute survivors from raw objects and strong roots. A young collection
    /// treats every old object as a seed, by definition of its collection set.
    /// This deliberately does not consult the runtime remembered index.
    ///
    /// Conditional slots are evaluated as a least fixed point over the same
    /// seeds: a slot whose holder and key are both currently live adds its
    /// value as a conditional edge. Strong edges out of that value may mark a
    /// later slot's key within the same round, and the round loop keeps
    /// fulfilling such conditions until no slot can fire. Conditional edges
    /// never feed liveness back into holder or key, so a cluster with no
    /// external seed stays unreachable.
    pub fn reachability(&self, kind: CollectionKind) -> Reachability {
        let mut walk = Walk::default();
        let mut seeds = Vec::new();
        seeds.extend(self.roots.iter().map(|root| (Seed::Root(root.id), root.target)));
        seeds.extend(self.pins.iter().map(|pin| (Seed::Pin(pin.id), pin.target)));
        if kind == CollectionKind::Young {
            seeds.extend(self.objects.iter().filter_map(|(&handle, object)| {
                (object.info.generation == Generation::Old).then_some((Seed::OldObject(handle), handle))
            }));
        }
        seeds.sort_unstable();
        for (seed, handle) in seeds {
            if self.objects.contains_key(&handle) {
                walk.enqueue(handle, Origin::Seed(seed));
            }
        }

        // Active conditional images, in identity order. Cleared slots carry no
        // value and participate in no liveness decision.
        let conditionals: Vec<&super::ConditionalImage> =
            self.conditionals.iter().filter(|item| item.value.is_some()).collect();
        let mut fired: BTreeSet<u64> = BTreeSet::new();

        loop {
            // Drain the strong graph from every handle discovered so far,
            // including values added by conditional edges in earlier passes.
            while let Some(source) = walk.queue.pop_front() {
                for (slot, target) in self.objects[&source].edges.iter().copied().enumerate() {
                    if let Some(target) = target.filter(|target| self.objects.contains_key(target)) {
                        walk.enqueue(target, Origin::Edge(PathStep { source, slot, target }));
                    }
                }
            }

            let mut fired_this_pass = false;
            for conditional in &conditionals {
                if fired.contains(&conditional.id) {
                    continue;
                }
                let value = conditional.value.expect("filtered to active slots");
                // Exact stamp-aware map membership: a reused slot with a new
                // stamp is a different object and never satisfies the condition.
                if walk.origins.contains_key(&conditional.holder)
                    && walk.origins.contains_key(&conditional.key)
                    && self.objects.contains_key(&value)
                {
                    fired.insert(conditional.id);
                    fired_this_pass = true;
                    walk.enqueue(
                        value,
                        Origin::Conditional {
                            id: conditional.id,
                            holder: conditional.holder,
                            key: conditional.key,
                        },
                    );
                }
            }

            if !fired_this_pass {
                break;
            }
        }

        let survivors = walk.origins.keys().copied().collect();
        let unreachable = self.objects.keys().copied().filter(|handle| !walk.origins.contains_key(handle)).collect();
        Reachability { survivors, unreachable, origins: walk.origins }
    }

    pub fn expected_remembered(&self) -> Vec<RememberedEdge> {
        let mut expected = Vec::new();
        for (&source, object) in &self.objects {
            if object.info.generation != Generation::Old {
                continue;
            }
            for (slot, target) in object.edges.iter().copied().enumerate() {
                if let Some(target) = target {
                    if self.objects.get(&target).is_some_and(|item| item.info.generation == Generation::Young) {
                        expected.push(RememberedEdge { source, slot, target });
                    }
                }
            }
        }
        expected
    }

    pub(super) fn check_graph(&self, issues: &mut Vec<String>) {
        let mut slots = BTreeSet::new();
        for (&handle, object) in &self.objects {
            if handle != object.info.handle || handle.stamp() == 0 || !slots.insert(handle.slot()) {
                issues.push(format!("invalid or duplicate identity for {handle}"));
            }
            if object.bytes.len() != object.info.location.size {
                issues.push(format!("object {handle} byte count differs from extent"));
            }
            if object.edges.len() != object.info.edge_slots || object.edges.len() > self.config.max_edge_slots {
                issues.push(format!("object {handle} edge slot count is invalid"));
            }
            let valid_age = match object.info.generation {
                Generation::Young => object.info.age < self.config.promotion_age,
                Generation::Old => object.info.age == self.config.promotion_age,
            };
            if !valid_age {
                issues.push(format!("object {handle} generation is inconsistent with its age"));
            }
            for (slot, &target) in object.edges.iter().enumerate() {
                if let Some(target) = target.filter(|target| !self.objects.contains_key(target)) {
                    issues.push(format!("object {handle} edge {slot} targets absent object {target}"));
                }
            }
        }
        if self.expected_remembered() != self.remembered {
            issues.push("remembered edges disagree with the raw graph".into());
        }
    }
}

