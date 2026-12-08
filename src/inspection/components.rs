use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::{CollectionKind, Handle};

use super::Snapshot;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Component {
    pub id: Handle,
    pub members: Vec<Handle>,
    pub bytes: usize,
    pub cyclic: bool,
    pub outgoing: Vec<Handle>,
    pub incoming: Vec<Handle>,
    pub retained: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Components {
    pub kind: CollectionKind,
    pub groups: BTreeMap<Handle, Component>,
    owners: BTreeMap<Handle, Handle>,
}

impl Components {
    pub fn owner(&self, handle: Handle) -> Option<&Component> {
        self.owners.get(&handle).and_then(|owner| self.groups.get(owner))
    }

    pub fn unreachable_cycles(&self) -> impl Iterator<Item = &Component> {
        self.groups.values().filter(|component| component.cyclic && !component.retained)
    }

    /// Follow component edges, starting with the group containing the object.
    pub fn downstream(&self, handle: Handle) -> Option<BTreeSet<Handle>> {
        let start = self.owner(handle)?.id;
        let mut groups = BTreeSet::from([start]);
        let mut queue = VecDeque::from([start]);
        while let Some(id) = queue.pop_front() {
            for &target in &self.groups[&id].outgoing {
                if groups.insert(target) {
                    queue.push_back(target);
                }
            }
        }
        Some(groups)
    }
}

struct Adjacency {
    graph: BTreeMap<Handle, Vec<Handle>>,
    reversed: BTreeMap<Handle, Vec<Handle>>,
}

impl Adjacency {
    fn from_snapshot(snapshot: &Snapshot) -> Self {
        let mut graph: BTreeMap<Handle, Vec<Handle>> = BTreeMap::new();
        let mut reversed: BTreeMap<Handle, Vec<Handle>> =
            snapshot.objects.keys().copied().map(|handle| (handle, Vec::new())).collect();
        for (&source, object) in &snapshot.objects {
            let targets: BTreeSet<_> = object.edges.iter().flatten().copied()
                .filter(|target| snapshot.objects.contains_key(target)).collect();
            for &target in &targets {
                reversed.get_mut(&target).unwrap().push(source);
            }
            graph.insert(source, targets.into_iter().collect());
        }
        // Conditional slots are retaining relations too. For structural cycle
        // discovery, each active slot contributes dependency edges from its
        // holder and its key to its value. The precise liveness decision (the
        // conjunctive fixed point) lives in Snapshot::reachability; this graph
        // is an over-approximation used only for component condensation.
        for conditional in &snapshot.conditionals {
            let Some(value) = conditional.value else { continue };
            if !snapshot.objects.contains_key(&value) {
                continue;
            }
            for condition in [conditional.holder, conditional.key] {
                if !snapshot.objects.contains_key(&condition) {
                    continue;
                }
                graph.entry(condition).or_default().push(value);
                reversed.entry(value).or_default().push(condition);
            }
        }
        for targets in graph.values_mut() {
            targets.sort_unstable();
            targets.dedup();
        }
        for incoming in reversed.values_mut() {
            incoming.sort_unstable();
            incoming.dedup();
        }
        Self { graph, reversed }
    }

    fn finishing_order(&self) -> Vec<Handle> {
        let mut seen = BTreeSet::new();
        let mut order = Vec::with_capacity(self.graph.len());
        for &root in self.graph.keys() {
            if !seen.insert(root) {
                continue;
            }
            let mut stack = vec![(root, 0)];
            while let Some((handle, next)) = stack.last_mut() {
                if let Some(&target) = self.graph[handle].get(*next) {
                    *next += 1;
                    if seen.insert(target) {
                        stack.push((target, 0));
                    }
                } else {
                    order.push(*handle);
                    stack.pop();
                }
            }
        }
        order
    }

    fn memberships(&self) -> BTreeMap<Handle, Vec<Handle>> {
        let mut seen = BTreeSet::new();
        let mut groups = BTreeMap::new();
        for root in self.finishing_order().into_iter().rev() {
            if !seen.insert(root) {
                continue;
            }
            let mut pending = vec![root];
            let mut members = Vec::new();
            while let Some(handle) = pending.pop() {
                members.push(handle);
                for &previous in &self.reversed[&handle] {
                    if seen.insert(previous) {
                        pending.push(previous);
                    }
                }
            }
            members.sort_unstable();
            groups.insert(members[0], members);
        }
        groups
    }
}

impl Snapshot {
    /// Condense mutually retaining objects into components. This exposes
    /// unreachable cycles and gives operators a manageable dependency graph.
    pub fn components(&self, kind: CollectionKind) -> Components {
        let adjacency = Adjacency::from_snapshot(self);
        let memberships = adjacency.memberships();
        let owners: BTreeMap<_, _> = memberships.iter().flat_map(|(&owner, members)| {
            members.iter().map(move |&member| (member, owner))
        }).collect();
        let survivors = self.reachability(kind).survivors;
        let groups = memberships.into_iter().map(|(id, members)| {
            let mut outgoing = BTreeSet::new();
            let mut incoming = BTreeSet::new();
            for handle in &members {
                outgoing.extend(adjacency.graph[handle].iter()
                    .map(|target| owners[target]).filter(|target| *target != id));
                incoming.extend(adjacency.reversed[handle].iter()
                    .map(|source| owners[source]).filter(|source| *source != id));
            }
            let bytes = members.iter().map(|handle| self.objects[handle].bytes.len()).sum();
            let retained = survivors.contains(&id);
            let cyclic = members.len() > 1 || adjacency.graph[&id].contains(&id);
            let component = Component {
                id,
                members,
                bytes,
                cyclic,
                outgoing: outgoing.into_iter().collect(),
                incoming: incoming.into_iter().collect(),
                retained,
            };
            (id, component)
        }).collect();
        Components { kind, groups, owners }
    }
}

