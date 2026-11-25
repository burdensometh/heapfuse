use std::collections::{BTreeMap, BTreeSet};

use crate::{CollectionKind, Generation, Handle};

use super::{Seed, Snapshot};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dominator {
    pub handle: Handle,
    /// None denotes the common virtual source of all root and pin entries.
    pub parent: Option<Handle>,
    pub shallow_bytes: usize,
    pub retained_bytes: usize,
    pub retained_objects: usize,
    pub children: Vec<Handle>,
    pub direct_seeds: Vec<Seed>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetentionTree {
    pub kind: CollectionKind,
    pub roots: Vec<Handle>,
    pub nodes: BTreeMap<Handle, Dominator>,
    pub unreachable: BTreeSet<Handle>,
}

impl RetentionTree {
    /// Entry whose removal would disconnect the most bytes. Ties choose the
    /// smaller handle so consecutive equivalent images rank identically.
    pub fn largest(&self) -> Option<&Dominator> {
        self.nodes.values().max_by(|left, right| {
            left.retained_bytes.cmp(&right.retained_bytes).then_with(|| right.handle.cmp(&left.handle))
        })
    }

    pub fn domination_chain(&self, handle: Handle) -> Option<Vec<Handle>> {
        let mut chain = Vec::new();
        let mut cursor = Some(handle);
        while let Some(handle) = cursor {
            chain.push(handle);
            cursor = self.nodes.get(&handle)?.parent;
        }
        chain.reverse();
        Some(chain)
    }
}

struct FlowGraph {
    // Node zero represents all entry points. Other nodes are dense and
    // correspond to handles in ascending order.
    handles: Vec<Handle>,
    outgoing: Vec<Vec<usize>>,
    incoming: Vec<Vec<usize>>,
    seeds: BTreeMap<Handle, Vec<Seed>>,
}

impl FlowGraph {
    fn build(snapshot: &Snapshot, kind: CollectionKind) -> Self {
        let handles: Vec<_> = snapshot.objects.keys().copied().collect();
        let ids: BTreeMap<_, _> = handles.iter().copied().enumerate()
            .map(|(index, handle)| (handle, index + 1)).collect();
        let mut seeds = BTreeMap::<Handle, Vec<Seed>>::new();
        let mut register = |seed, handle| {
            if ids.contains_key(&handle) {
                seeds.entry(handle).or_default().push(seed);
            }
        };
        for entry in &snapshot.roots {
            register(Seed::Root(entry.id), entry.target);
        }
        for pin in &snapshot.pins {
            register(Seed::Pin(pin.id), pin.target);
        }
        if kind == CollectionKind::Young {
            for (&handle, object) in &snapshot.objects {
                if object.info.generation == Generation::Old {
                    register(Seed::OldObject(handle), handle);
                }
            }
        }
        for origins in seeds.values_mut() {
            origins.sort_unstable();
        }

        let mut outgoing = vec![Vec::new(); handles.len() + 1];
        outgoing[0] = seeds.keys().map(|handle| ids[handle]).collect();
        for (&handle, object) in &snapshot.objects {
            let mut targets: Vec<_> = object.edges.iter().flatten().filter_map(|target| ids.get(target).copied()).collect();
            targets.sort_unstable();
            targets.dedup();
            outgoing[ids[&handle]] = targets;
        }
        let mut incoming = vec![Vec::new(); handles.len() + 1];
        for (source, targets) in outgoing.iter().enumerate() {
            for &target in targets {
                incoming[target].push(source);
            }
        }
        Self { handles, outgoing, incoming, seeds }
    }

    fn reverse_postorder(&self) -> Vec<usize> {
        let mut seen = vec![false; self.outgoing.len()];
        let mut stack = vec![(0, 0)];
        let mut order = Vec::new();
        seen[0] = true;
        // Use explicit frames to bound native stack use on long chains.
        while let Some((node, next_edge)) = stack.last_mut() {
            if let Some(&next) = self.outgoing[*node].get(*next_edge) {
                *next_edge += 1;
                if !seen[next] {
                    seen[next] = true;
                    stack.push((next, 0));
                }
            } else {
                order.push(*node);
                stack.pop();
            }
        }
        order.reverse();
        order
    }

    fn dominators(&self, order: &[usize]) -> Vec<Option<usize>> {
        let mut rank = vec![usize::MAX; self.outgoing.len()];
        for (index, &node) in order.iter().enumerate() {
            rank[node] = index;
        }
        let mut immediate = vec![None; self.outgoing.len()];
        immediate[0] = Some(0);
        loop {
            let mut changed = false;
            for &node in &order[1..] {
                let candidate = self.incoming[node].iter().copied()
                    .filter(|&predecessor| immediate[predecessor].is_some())
                    .reduce(|left, right| ancestor(left, right, &rank, &immediate));
                if immediate[node] != candidate {
                    immediate[node] = candidate;
                    changed = true;
                }
            }
            if !changed {
                return immediate;
            }
        }
    }

    fn handle(&self, node: usize) -> Option<Handle> {
        node.checked_sub(1).map(|index| self.handles[index])
    }
}

fn ancestor(
    mut left: usize,
    mut right: usize,
    rank: &[usize],
    parents: &[Option<usize>],
) -> usize {
    while left != right {
        if rank[left] > rank[right] {
            left = parents[left].expect("known predecessor reaches entry");
        } else {
            right = parents[right].expect("known predecessor reaches entry");
        }
    }
    left
}

impl Snapshot {
    /// Build the immediate dominator tree of the observed strong graph. For a
    /// young collection, old objects are additional entry points.
    pub fn retention_tree(&self, kind: CollectionKind) -> RetentionTree {
        let graph = FlowGraph::build(self, kind);
        let order = graph.reverse_postorder();
        let immediate = graph.dominators(&order);
        let mut totals = vec![(0, 0); graph.outgoing.len()];
        let mut nodes = BTreeMap::new();
        let mut roots = Vec::new();

        // A dominator precedes the dominated node in reverse postorder.
        for &node in order[1..].iter().rev() {
            let handle = graph.handle(node).unwrap();
            let shallow_bytes = self.objects[&handle].bytes.len();
            let parent = immediate[node].expect("reachable object has immediate dominator");
            let (subtree_bytes, subtree_objects) = totals[node];
            let retained_bytes = subtree_bytes + shallow_bytes;
            let retained_objects = subtree_objects + 1;
            if parent != 0 {
                totals[parent].0 += retained_bytes;
                totals[parent].1 += retained_objects;
            } else {
                roots.push(handle);
            }
            nodes.insert(handle, Dominator {
                handle,
                parent: graph.handle(parent),
                shallow_bytes,
                retained_bytes,
                retained_objects,
                children: Vec::new(),
                direct_seeds: graph.seeds.get(&handle).cloned().unwrap_or_default(),
            });
        }
        let links: Vec<_> = nodes.values().filter_map(|node| Some((node.parent?, node.handle))).collect();
        for (parent, child) in links {
            nodes.get_mut(&parent).unwrap().children.push(child);
        }
        roots.sort_unstable();
        let unreachable = graph.handles.iter().copied().filter(|handle| !nodes.contains_key(handle)).collect();
        RetentionTree { kind, roots, nodes, unreachable }
    }
}

