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
pub use graph::{PathStep, Reachability, RetentionPath, Seed};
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReservationImage {
    pub id: u64,
    pub start: usize,
    pub end: usize,
    pub alignment: usize,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct WeakImage {
    pub id: u64,
    pub target: Option<Handle>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EventImage {
    pub id: u64,
    pub former_target: Handle,
    pub collection: u64,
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
    pub remembered: Vec<RememberedEdge>,
    pub free: Vec<Range<usize>>,
    pub reservations: Vec<ReservationImage>,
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
            remembered: self.remembered.edges().collect(),
            free: self.arena.free_ranges().collect(),
            reservations: self
                .arena
                .reservation_records()
                .values()
                .map(|record| ReservationImage {
                    id: record.id.value(),
                    start: record.range.start,
                    end: record.range.end,
                    alignment: record.alignment,
                })
                .collect(),
        }
    }

    /// Check both public observations and private index consistency.
    pub fn verify(&self) -> Result<()> {
        use crate::Error;
        self.roots.validate()?;
        self.weak.validate()?;
        if !self.arena.free_is_zeroed() {
            return Err(Error::Invariant("free arena bytes contain data".into()));
        }
        if !self.arena.reserved_is_zeroed() {
            return Err(Error::Invariant("reserved window bytes contain data".into()));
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
        self.check_reservations(&mut issues);
        issues
    }

    fn check_reservations(&self, issues: &mut Vec<String>) {
        use std::collections::BTreeSet;

        let mut ids = BTreeSet::new();
        let mut ranges = Vec::new();
        for reservation in &self.reservations {
            if reservation.id == 0 || !ids.insert(reservation.id) {
                issues.push(format!(
                    "invalid or duplicate window reservation {}",
                    reservation.id
                ));
            }
            let valid_extent = reservation.start < reservation.end
                && reservation.end <= self.config.capacity
                && reservation.alignment.is_power_of_two()
                && reservation.start % reservation.alignment == 0;
            if !valid_extent {
                issues.push(format!(
                    "reservation {} has invalid extent {}..{} aligned to {}",
                    reservation.id, reservation.start, reservation.end, reservation.alignment
                ));
            }
            for object in self.objects.values() {
                let location = object.info.location;
                let overlaps_object = reservation.start < location.end().unwrap_or(usize::MAX)
                    && location.offset < reservation.end;
                if overlaps_object {
                    issues.push(format!(
                        "reservation {} overlaps object {} at {:?}",
                        reservation.id, object.info.handle, location
                    ));
                }
            }
            ranges.push(reservation.start..reservation.end);
        }
        ranges.sort_unstable_by_key(|range| range.start);
        for pair in ranges.windows(2) {
            if pair[0].end > pair[1].start {
                issues.push(format!(
                    "reservations overlap at {:?} and {:?}",
                    pair[0], pair[1]
                ));
            }
        }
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

