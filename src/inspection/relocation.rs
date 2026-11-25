use std::collections::{BTreeMap, BTreeSet};

use crate::collector::{Move, RelocationReport};
use crate::{Handle, Location};

use super::Snapshot;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RelocationIssue {
    BeforeImageInvalid,
    AfterImageInvalid,
    MissingObject(Handle),
    ExtraObject(Handle),
    InvalidReportedMove(Handle),
    UnreportedMove(Handle),
    DuplicateReportedMove(Handle),
    ObjectBytesChanged(Handle),
    ObjectGraphChanged(Handle),
    ObjectGeometryChanged(Handle),
    FixedObjectMoved(Handle),
    RootLeasesChanged,
    PinLeasesChanged,
    WeakObservationsChanged,
    RememberedIndexChanged,
    ConfigurationChanged,
    CollectionAdvanced,
    IncorrectSpaceBefore,
    IncorrectSpaceAfter,
    IncorrectSequence,
    IncorrectCopyCount,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RelocationAudit {
    pub issues: Vec<RelocationIssue>,
    pub moved_objects: usize,
    pub moved_bytes: u128,
    pub unchanged_objects: usize,
    pub largest_gap_before: Option<usize>,
    pub largest_gap_after: Option<usize>,
}

impl RelocationAudit {
    pub fn passed(&self) -> bool {
        self.issues.is_empty()
    }

    fn require(&mut self, condition: bool, issue: RelocationIssue) {
        if !condition {
            self.issues.push(issue);
        }
    }

    fn check_before(&mut self, before: &Snapshot, report: &RelocationReport) {
        self.require(
            before.invariants().is_empty(),
            RelocationIssue::BeforeImageInvalid,
        );
        if let Ok(layout) = before.fragmentation() {
            self.largest_gap_before = Some(layout.stats.largest_free);
            self.require(
                layout.stats == report.before,
                RelocationIssue::IncorrectSpaceBefore,
            );
        }
    }

    fn check_after(&mut self, after: &Snapshot, report: &RelocationReport) {
        self.require(
            after.invariants().is_empty(),
            RelocationIssue::AfterImageInvalid,
        );
        if let Ok(layout) = after.fragmentation() {
            self.largest_gap_after = Some(layout.stats.largest_free);
            self.require(
                layout.stats == report.after,
                RelocationIssue::IncorrectSpaceAfter,
            );
        }
    }

    fn record_move(
        &mut self,
        movement: Move,
        fixed: &BTreeSet<Handle>,
        reported: &mut BTreeMap<Handle, &Move>,
    ) {
        let handle = movement.handle;
        if let Some(actual) = reported.remove(&handle) {
            self.require(
                *actual == movement,
                RelocationIssue::InvalidReportedMove(handle),
            );
        } else {
            self.issues.push(RelocationIssue::UnreportedMove(handle));
        }
        self.require(!fixed.contains(&handle), RelocationIssue::FixedObjectMoved(handle));
        self.moved_objects += 1;
        self.moved_bytes += movement.before.size as u128;
    }

    fn check_objects(&mut self, before: &Snapshot, after: &Snapshot, report: &RelocationReport) {
        let mut reported = BTreeMap::new();
        for movement in &report.moved {
            if reported.insert(movement.handle, movement).is_some() {
                self.issues.push(RelocationIssue::DuplicateReportedMove(movement.handle));
            }
        }
        let fixed: BTreeSet<_> = before.pins.iter().map(|pin| pin.target).collect();
        for (&handle, previous) in &before.objects {
            let Some(next) = after.objects.get(&handle) else {
                self.issues.push(RelocationIssue::MissingObject(handle));
                continue;
            };
            self.require(
                previous.bytes == next.bytes,
                RelocationIssue::ObjectBytesChanged(handle),
            );
            self.require(
                previous.edges == next.edges
                    && previous.info.edge_slots == next.info.edge_slots
                    && previous.info.age == next.info.age
                    && previous.info.generation == next.info.generation,
                RelocationIssue::ObjectGraphChanged(handle),
            );
            let origin = previous.info.location;
            let destination = next.info.location;
            self.require(
                same_extent_shape(origin, destination),
                RelocationIssue::ObjectGeometryChanged(handle),
            );
            if origin.offset == destination.offset {
                self.unchanged_objects += 1;
            } else {
                let movement = Move { handle, before: origin, after: destination };
                self.record_move(movement, &fixed, &mut reported);
            }
        }
        for handle in reported.into_keys() {
            self.issues.push(RelocationIssue::InvalidReportedMove(handle));
        }
        for &handle in after.objects.keys() {
            if !before.objects.contains_key(&handle) {
                self.issues.push(RelocationIssue::ExtraObject(handle));
            }
        }
    }

    fn check_metadata(&mut self, before: &Snapshot, after: &Snapshot, report: &RelocationReport) {
        self.require(before.config == after.config, RelocationIssue::ConfigurationChanged);
        self.require(before.collection == after.collection, RelocationIssue::CollectionAdvanced);
        self.require(
            before.roots == after.roots && before.scopes == after.scopes,
            RelocationIssue::RootLeasesChanged,
        );
        self.require(before.pins == after.pins, RelocationIssue::PinLeasesChanged);
        self.require(
            before.weak == after.weak && before.events == after.events,
            RelocationIssue::WeakObservationsChanged,
        );
        self.require(
            before.remembered == after.remembered,
            RelocationIssue::RememberedIndexChanged,
        );

        let has_moves = self.moved_objects != 0;
        let wanted = if has_moves {
            before.revision.checked_add(1)
        } else {
            Some(before.revision)
        };
        self.require(
            report.from_revision == before.revision
                && report.to_revision == after.revision
                && wanted == Some(after.revision),
            RelocationIssue::IncorrectSequence,
        );
        self.require(
            (!has_moves && report.copied_bytes == 0)
                || (has_moves
                    && (report.copied_bytes as u128) >= self.moved_bytes
                    && report.copied_bytes <= report.after.allocated),
            RelocationIssue::IncorrectCopyCount,
        );
    }
}

fn same_extent_shape(left: Location, right: Location) -> bool {
    left.size == right.size && left.alignment == right.alignment
}

impl Snapshot {
    /// Reconcile a direct compaction receipt with raw snapshots. This checks
    /// movement evidence and preserved state without calling the planner.
    pub fn audit_relocation(&self, after: &Snapshot, report: &RelocationReport) -> RelocationAudit {
        let mut audit = RelocationAudit::default();
        audit.check_before(self, report);
        audit.check_after(after, report);
        audit.check_objects(self, after, report);
        audit.check_metadata(self, after, report);
        audit
    }
}

