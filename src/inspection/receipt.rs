use std::collections::{BTreeMap, BTreeSet};

use crate::{collector::Move, CollectionKind, CollectionReport, Generation, Handle, Location};

use super::{
    ConditionalEventImage, ConditionalImage, EventImage, Snapshot, WeakImage,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReceiptIssue {
    ConfigChanged,
    Revision,
    CollectionSequence,
    InvalidBefore,
    InvalidAfter,
    BeforeStats,
    AfterStats,
    UnexpectedSurvivor(Handle),
    MissingSurvivor(Handle),
    RetiredSet,
    TracedSet,
    PromotedSet,
    UnexpectedObjectChange(Handle),
    WrongAge(Handle),
    FixedObjectMoved(Handle),
    MovementSet,
    MoverByteCount,
    RelocationSequence,
    RelocationSpace,
    RootState,
    WeakState,
    ClearedEvents,
    EventQueue,
    ConditionalState,
    ConditionalEvents,
    ConditionalEventQueue,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CollectionAudit {
    pub issues: Vec<ReceiptIssue>,
    pub retained_bytes: usize,
    pub reclaimed_bytes: usize,
}

impl CollectionAudit {
    pub fn passed(&self) -> bool {
        self.issues.is_empty()
    }

    fn require(&mut self, valid: bool, issue: ReceiptIssue) {
        if !valid {
            self.issues.push(issue);
        }
    }
}

struct Expectations {
    survive: BTreeSet<Handle>,
    retire: BTreeSet<Handle>,
    traced: BTreeSet<Handle>,
    promotions: BTreeSet<Handle>,
    observers: Vec<WeakImage>,
    events: Vec<EventImage>,
    conditionals: Vec<ConditionalImage>,
    conditional_events: Vec<ConditionalEventImage>,
}

impl Expectations {
    fn derive(before: &Snapshot, kind: CollectionKind, collection: u64) -> Self {
        let reachability = before.reachability(kind);
        let traced: BTreeSet<_> = reachability.survivors.iter().copied().filter(|handle| {
            kind == CollectionKind::Full || before.objects[handle].info.generation == Generation::Young
        }).collect();
        let promotions = traced.iter().copied().filter(|handle| {
            let info = before.objects[handle].info;
            info.generation == Generation::Young
                && info.age.checked_add(1) == Some(before.config.promotion_age)
        }).collect();
        let mut observers = before.weak.clone();
        let mut events = Vec::new();
        for observer in &mut observers {
            if let Some(former_target) = observer.target.filter(|target| reachability.unreachable.contains(target)) {
                observer.target = None;
                events.push(EventImage { id: observer.id, former_target, collection });
            }
        }
        events.sort_unstable_by_key(|event| event.id);

        // Reproduce the collector's conditional reconciliation: an active
        // slot is invalidated exactly when one of its exact identities is in
        // the retired set, which the audit has already equated with the
        // independent walk's unreachable set.
        let mut conditionals = before.conditionals.clone();
        let mut conditional_events = Vec::new();
        for conditional in &mut conditionals {
            let Some(value) = conditional.value else { continue };
            let lost = reachability.unreachable.contains(&conditional.holder)
                || reachability.unreachable.contains(&conditional.key)
                || reachability.unreachable.contains(&value);
            if lost {
                conditional_events.push(ConditionalEventImage {
                    id: conditional.id,
                    collection,
                    holder: conditional.holder,
                    key: conditional.key,
                    value,
                });
                conditional.value = None;
            }
        }
        conditional_events.sort_unstable_by_key(|event| event.id);
        Self {
            survive: reachability.survivors,
            retire: reachability.unreachable,
            traced,
            promotions,
            observers,
            events,
            conditionals,
            conditional_events,
        }
    }
}

fn has_exact_handles(reported: &[Handle], expected: &BTreeSet<Handle>) -> bool {
    reported.len() == expected.len() && reported.iter().copied().collect::<BTreeSet<_>>() == *expected
}

fn same_geometry(before: Location, after: Location) -> bool {
    before.size == after.size && before.alignment == after.alignment
}

fn compare_objects(
    before: &Snapshot,
    after: &Snapshot,
    expected: &Expectations,
    audit: &mut CollectionAudit,
) -> BTreeMap<Handle, Move> {
    let actual: BTreeSet<_> = after.objects.keys().copied().collect();
    let fixed: BTreeSet<_> = before.pins.iter().map(|entry| entry.target).collect();
    let mut moves = BTreeMap::new();
    for &handle in actual.difference(&expected.survive) {
        audit.issues.push(ReceiptIssue::UnexpectedSurvivor(handle));
    }
    for &handle in expected.survive.difference(&actual) {
        audit.issues.push(ReceiptIssue::MissingSurvivor(handle));
    }
    for &handle in expected.survive.intersection(&actual) {
        let old = &before.objects[&handle];
        let new = &after.objects[&handle];
        audit.require(
            old.bytes == new.bytes && old.edges == new.edges
                && same_geometry(old.info.location, new.info.location),
            ReceiptIssue::UnexpectedObjectChange(handle),
        );
        let young = old.info.generation == Generation::Young;
        let age = old.info.age.checked_add(if young { 1 } else { 0 });
        let generation = if expected.promotions.contains(&handle) { Generation::Old } else { old.info.generation };
        audit.require(age == Some(new.info.age) && generation == new.info.generation, ReceiptIssue::WrongAge(handle));
        if old.info.location != new.info.location {
            audit.require(!fixed.contains(&handle), ReceiptIssue::FixedObjectMoved(handle));
            moves.insert(handle, Move { handle, before: old.info.location, after: new.info.location });
        }
    }
    moves
}

fn compare_space(
    before: &Snapshot,
    after: &Snapshot,
    report: &CollectionReport,
    audit: &mut CollectionAudit,
) {
    let before_layout = before.fragmentation().ok();
    let after_layout = after.fragmentation().ok();
    audit.require(before_layout.as_ref().is_some_and(|layout| layout.stats == report.before), ReceiptIssue::BeforeStats);
    audit.require(after_layout.as_ref().is_some_and(|layout| layout.stats == report.after), ReceiptIssue::AfterStats);
    if let (Some(before_layout), Some(after_layout)) = (before_layout, after_layout) {
        audit.retained_bytes = after_layout.stats.allocated;
        audit.reclaimed_bytes = before_layout.stats.allocated.saturating_sub(audit.retained_bytes);
    }
}

fn compare_moves(
    after: &Snapshot,
    report: &CollectionReport,
    moves: BTreeMap<Handle, Move>,
    audit: &mut CollectionAudit,
) {
    let Some(relocation) = &report.relocation else {
        audit.require(moves.is_empty(), ReceiptIssue::MovementSet);
        return;
    };
    let reported: BTreeMap<_, _> = relocation.moved.iter().map(|entry| (entry.handle, *entry)).collect();
    audit.require(reported.len() == relocation.moved.len() && reported == moves, ReceiptIssue::MovementSet);
    // Reported writes include the moved bytes and can include extra live
    // bytes when a mover reconstructs the arena. Check the possible range.
    let minimum = moves.values().map(|entry| entry.before.size).sum::<usize>();
    audit.require(
        relocation.copied_bytes >= minimum
            && relocation.copied_bytes <= audit.retained_bytes
            && (!moves.is_empty() || relocation.copied_bytes == 0),
        ReceiptIssue::MoverByteCount,
    );
    audit.require(
        relocation.from_revision == report.from_revision && relocation.to_revision == report.to_revision,
        ReceiptIssue::RelocationSequence,
    );
    let mut previous_layout = after.clone();
    for (handle, movement) in moves {
        previous_layout.objects.get_mut(&handle).unwrap().info.location = movement.before;
    }
    previous_layout.free = complement(&previous_layout);
    audit.require(
        relocation.after == report.after
            && previous_layout.fragmentation().ok().is_some_and(|layout| layout.stats == relocation.before),
        ReceiptIssue::RelocationSpace,
    );
}

fn complement(snapshot: &Snapshot) -> Vec<std::ops::Range<usize>> {
    let mut extents: Vec<_> = snapshot.objects.values().map(|object| object.info.location).collect();
    extents.sort_unstable_by_key(|extent| extent.offset);
    let mut holes = Vec::new();
    let mut end = 0;
    for extent in extents {
        if end < extent.offset {
            holes.push(end..extent.offset);
        }
        end = end.max(extent.end().unwrap_or(snapshot.config.capacity));
    }
    if end < snapshot.config.capacity {
        holes.push(end..snapshot.config.capacity);
    }
    holes
}

impl Snapshot {
    /// Verify a report with pre/post observations and an independent live-graph walk.
    pub fn audit_collection(&self, after: &Snapshot, report: &CollectionReport) -> CollectionAudit {
        let mut audit = CollectionAudit::default();
        audit.require(self.config == after.config, ReceiptIssue::ConfigChanged);
        audit.require(self.invariants().is_empty(), ReceiptIssue::InvalidBefore);
        audit.require(after.invariants().is_empty(), ReceiptIssue::InvalidAfter);
        audit.require(
            self.revision == report.from_revision && after.revision == report.to_revision
                && self.revision.checked_add(1) == Some(after.revision),
            ReceiptIssue::Revision,
        );
        audit.require(
            after.collection == report.collection && self.collection.checked_add(1) == Some(after.collection),
            ReceiptIssue::CollectionSequence,
        );
        compare_space(self, after, report, &mut audit);

        let expected = Expectations::derive(self, report.kind, report.collection);
        audit.require(has_exact_handles(&report.retired, &expected.retire), ReceiptIssue::RetiredSet);
        audit.require(has_exact_handles(&report.traced, &expected.traced), ReceiptIssue::TracedSet);
        audit.require(has_exact_handles(&report.promoted, &expected.promotions), ReceiptIssue::PromotedSet);
        let moves = compare_objects(self, after, &expected, &mut audit);
        compare_moves(after, report, moves, &mut audit);
        audit.require(self.roots == after.roots && self.scopes == after.scopes && self.pins == after.pins, ReceiptIssue::RootState);
        audit.require(expected.observers == after.weak, ReceiptIssue::WeakState);
        let observed_events: Vec<_> = report.weak_cleared.iter().map(|event| EventImage {
            id: event.id.value(),
            former_target: event.former_target,
            collection: event.collection,
        }).collect();
        audit.require(expected.events == observed_events, ReceiptIssue::ClearedEvents);
        let pending: Vec<_> = self.events.iter().chain(&expected.events).copied().collect();
        audit.require(pending == after.events, ReceiptIssue::EventQueue);
        audit.require(expected.conditionals == after.conditionals, ReceiptIssue::ConditionalState);
        let observed_conditional_events: Vec<_> = report.conditional_cleared.iter().map(|event| {
            ConditionalEventImage {
                id: event.id.value(),
                collection: event.collection,
                holder: event.holder,
                key: event.key,
                value: event.value,
            }
        }).collect();
        audit.require(
            expected.conditional_events == observed_conditional_events,
            ReceiptIssue::ConditionalEvents,
        );
        let conditional_pending: Vec<_> = self.conditional_events
            .iter()
            .chain(&expected.conditional_events)
            .copied()
            .collect();
        audit.require(
            conditional_pending == after.conditional_events,
            ReceiptIssue::ConditionalEventQueue,
        );
        audit
    }
}

