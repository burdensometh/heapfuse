mod components;
mod diff;
mod format;
mod graph;
mod history;
mod layout;
mod receipt;
mod relocation;
mod retention;

use std::{collections::BTreeMap, ops::Range};

use crate::{barrier::RememberedEdge, Config, Handle, Location, ObjectInfo, Result, Runtime};

pub use components::{Component, Components};
pub use diff::{ByteChange, EdgeChange, ObjectChange, SlotReuse, SnapshotDelta, ValueChange};
pub use format::{decode_snapshot, encode_snapshot, DecodeLimits};
pub use graph::{ConditionalPathStep, PathStep, Reachability, RetentionPath, Seed};
pub use history::{FootprintPoint, History, HistoryError, Observation, ObservationId, Persistence, RetentionSeries};
pub use layout::{Fit, Fragmentation, LayoutError};
pub use receipt::{CollectionAudit, ReceiptIssue};
pub use relocation::{RelocationAudit, RelocationIssue};
pub use retention::{Dominator, RetentionTree};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObjectImage {
    pub info: ObjectInfo,
    pub bytes: Vec<u8>,
    pub edges: Vec<Option<Handle>>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RootImage {
    pub id: u64,
    pub target: Handle,
    pub scope: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ScopeImage {
    pub id: u64,
    pub parent: Option<u64>,
    pub direct_roots: usize,
    pub direct_children: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PinImage {
    pub id: u64,
    pub target: Handle,
    pub location: Location,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct WeakImage {
    pub id: u64,
    pub target: Option<Handle>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ConditionalImage {
    pub id: u64,
    pub holder: Handle,
    pub key: Handle,
    /// `Some(value)` for an active slot; `None` after sweep invalidation.
    pub value: Option<Handle>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EventImage {
    pub id: u64,
    pub former_target: Handle,
    pub collection: u64,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ConditionalEventImage {
    pub id: u64,
    pub collection: u64,
    pub holder: Handle,
    pub key: Handle,
    pub value: Handle,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Snapshot {
    pub config: Config,
    pub revision: u64,
    pub collection: u64,
    pub objects: BTreeMap<Handle, ObjectImage>,
    pub roots: Vec<RootImage>,
    pub scopes: Vec<ScopeImage>,
    pub pins: Vec<PinImage>,
    pub weak: Vec<WeakImage>,
    pub events: Vec<EventImage>,
    pub conditionals: Vec<ConditionalImage>,
    pub conditional_events: Vec<ConditionalEventImage>,
    pub remembered: Vec<RememberedEdge>,
    pub free: Vec<Range<usize>>,
}

impl Runtime {
    /// Capture raw runtime observations for analysis after the heap changes.
    pub fn snapshot(&self) -> Snapshot {
        let objects = self.arena.objects().map(|object| {
            let handle = object.handle;
            (
                handle,
                ObjectImage {
                    info: object.info(),
                    bytes: self.arena.payload(handle).expect("object in arena").to_vec(),
                    edges: object.edges.clone(),
                },
            )
        }).collect();
        Snapshot {
            config: self.config,
            revision: self.revision,
            collection: self.collection,
            objects,
            roots: self.roots.roots().map(|root| RootImage {
                id: root.id.value(),
                target: root.target,
                scope: root.scope.map(|id| id.value()),
            }).collect(),
            scopes: self.roots.scopes().map(|scope| ScopeImage {
                id: scope.id.value(),
                parent: scope.parent.map(|id| id.value()),
                direct_roots: scope.direct_roots,
                direct_children: scope.direct_children,
            }).collect(),
            pins: self.roots.pins().map(|pin| PinImage {
                id: pin.id.value(),
                target: pin.target,
                location: pin.location,
            }).collect(),
            weak: self.weak.entries().map(|entry| WeakImage {
                id: entry.id.value(),
                target: entry.target,
            }).collect(),
            events: self.weak.events().map(|event| EventImage {
                id: event.id.value(),
                former_target: event.former_target,
                collection: event.collection,
            }).collect(),
            conditionals: self.conditionals.entries().map(|entry| ConditionalImage {
                id: entry.id.value(),
                holder: entry.holder,
                key: entry.key,
                value: entry.value,
            }).collect(),
            conditional_events: self.conditionals.events().map(|event| ConditionalEventImage {
                id: event.id.value(),
                collection: event.collection,
                holder: event.holder,
                key: event.key,
                value: event.value,
            }).collect(),
            remembered: self.remembered.edges().collect(),
            free: self.arena.free_ranges().collect(),
        }
    }

    /// Check both public observations and private index consistency.
    pub fn verify(&self) -> Result<()> {
        use crate::Error;
        self.roots.validate()?;
        self.weak.validate()?;
        self.conditionals.validate()?;
        if !self.arena.free_is_zeroed() {
            return Err(Error::Invariant("free arena bytes contain data".into()));
        }
        let problems = self.snapshot().invariants();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(Error::Invariant(problems.join("
")))
        }
    }
}

impl Snapshot {
    pub fn invariants(&self) -> Vec<String> {
        let mut issues = Vec::new();
        if let Err(error) = self.config.validate() {
            issues.push(error.to_string());
        }
        if self.collection > self.revision {
            issues.push("collection number exceeds revision".into());
        }
        if let Err(errors) = self.fragmentation() {
            issues.extend(errors.into_iter().map(|error| error.to_string()));
        }
        self.check_graph(&mut issues);
        self.check_roots(&mut issues);
        self.check_observers(&mut issues);
        self.check_conditionals(&mut issues);
        issues
    }

    fn check_roots(&self, issues: &mut Vec<String>) {
        use std::collections::BTreeSet;

        let mut root_ids = BTreeSet::new();
        let mut scope_sizes = BTreeMap::<u64, (usize, usize)>::new();
        let mut parents = BTreeMap::new();
        for scope in &self.scopes {
            if scope.id == 0 || parents.insert(scope.id, scope.parent).is_some() {
                issues.push(format!("invalid or duplicate scope {}", scope.id));
            }
            if let Some(parent) = scope.parent {
                scope_sizes.entry(parent).or_default().1 += 1;
            }
        }
        for root in &self.roots {
            if root.id == 0 || !root_ids.insert(root.id) {
                issues.push(format!("invalid or duplicate root {}", root.id));
            }
            if !self.objects.contains_key(&root.target) {
                issues.push(format!("root {} targets absent object {}", root.id, root.target));
            }
            if let Some(scope) = root.scope {
                if !parents.contains_key(&scope) {
                    issues.push(format!("root {} belongs to absent scope {scope}", root.id));
                }
                scope_sizes.entry(scope).or_default().0 += 1;
            }
        }
        for scope in &self.scopes {
            let size = scope_sizes.get(&scope.id).copied().unwrap_or_default();
            if size != (scope.direct_roots, scope.direct_children) {
                issues.push(format!("scope {} counts disagree with observed membership", scope.id));
            }
        }
        check_scope_forest(&parents, issues);
        let mut pin_ids = BTreeSet::new();
        for pin in &self.pins {
            if pin.id == 0 || !pin_ids.insert(pin.id) {
                issues.push(format!("invalid or duplicate pin {}", pin.id));
            }
            match self.objects.get(&pin.target) {
                Some(object) if object.info.location == pin.location => {}
                Some(_) => issues.push(format!("pin {} no longer matches object location", pin.id)),
                None => issues.push(format!("pin {} targets absent object {}", pin.id, pin.target)),
            }
        }
    }

    fn check_observers(&self, issues: &mut Vec<String>) {
        use std::collections::BTreeSet;
        let mut ids = BTreeSet::new();
        for weak in &self.weak {
            if weak.id == 0 || !ids.insert(weak.id) {
                issues.push(format!("invalid or duplicate weak id {}", weak.id));
            }
            if weak.target.is_some_and(|target| !self.objects.contains_key(&target)) {
                issues.push(format!("weak id {} points to an absent object", weak.id));
            }
        }
        let mut previous = None;
        for event in &self.events {
            let key = (event.collection, event.id);
            if event.id == 0
                || event.collection == 0
                || event.collection > self.collection
                || previous.is_some_and(|previous| previous >= key)
                || self.objects.contains_key(&event.former_target)
            {
                issues.push(format!("invalid weak event {event:?}"));
            }
            previous = Some(key);
        }
    }

    fn check_conditionals(&self, issues: &mut Vec<String>) {
        use std::collections::BTreeSet;
        let mut ids = BTreeSet::new();
        for conditional in &self.conditionals {
            if conditional.id == 0 || !ids.insert(conditional.id) {
                issues.push(format!("invalid or duplicate conditional id {}", conditional.id));
            }
            // Only active slots must resolve every role with an exact
            // slot:stamp identity. A cleared slot keeps its last triple for
            // history but is inert and may reference retired handles.
            if let Some(value) = conditional.value {
                for (role, handle) in [
                    ("holder", conditional.holder),
                    ("key", conditional.key),
                    ("value", value),
                ] {
                    if !self.objects.contains_key(&handle) {
                        issues.push(format!(
                            "conditional {} {role} targets absent object {handle}",
                            conditional.id
                        ));
                    }
                }
            }
        }
        let mut previous = None;
        for event in &self.conditional_events {
            let key = (event.collection, event.id);
            if event.id == 0
                || event.collection == 0
                || event.collection > self.collection
                || previous.is_some_and(|previous| previous >= key)
            {
                issues.push(format!("invalid conditional event {event:?}"));
            }
            previous = Some(key);
        }
    }
}

fn check_scope_forest(parents: &BTreeMap<u64, Option<u64>>, issues: &mut Vec<String>) {
    use std::collections::BTreeSet;

    let mut completed = BTreeSet::new();
    for &id in parents.keys() {
        if completed.contains(&id) {
            continue;
        }
        let mut cursor = Some(id);
        let mut chain = BTreeSet::new();
        while let Some(current) = cursor {
            if completed.contains(&current) {
                break;
            }
            if !chain.insert(current) {
                issues.push(format!("root scope {id} has a parent cycle at {current}"));
                break;
            }
            match parents.get(&current) {
                Some(parent) => cursor = *parent,
                None => {
                    issues.push(format!("root scope {id} has an absent ancestor {current}"));
                    break;
                }
            }
        }
        completed.extend(chain);
    }
}

