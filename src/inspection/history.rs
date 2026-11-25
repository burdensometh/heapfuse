use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
};

use crate::{CollectionKind, CollectionReport, Handle};

use super::{CollectionAudit, Snapshot, SnapshotDelta};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ObservationId(u64);

impl ObservationId {
    pub fn value(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HistoryError {
    ZeroCapacity,
    Exhausted,
    Absent(ObservationId),
    InvalidSnapshot(Vec<String>),
    RevisionReversed,
    ConfigChanged,
    CollectionMismatch,
    ContemporaneousConflict,
}

impl fmt::Display for HistoryError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCapacity => write!(out, "history capacity must be positive"),
            Self::Exhausted => write!(out, "observation identity exhausted"),
            Self::Absent(id) => write!(out, "observation {} is unavailable", id.value()),
            Self::InvalidSnapshot(issues) => write!(out, "invalid observation: {}", issues.join(", ")),
            Self::RevisionReversed => write!(out, "observation revision went backwards"),
            Self::ConfigChanged => write!(out, "observation configuration changed"),
            Self::CollectionMismatch => write!(out, "collection numbers do not match observation order"),
            Self::ContemporaneousConflict => write!(out, "observations disagree at the same revision"),
        }
    }
}

impl std::error::Error for HistoryError {}

type HistoryResult<T> = std::result::Result<T, HistoryError>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Observation {
    pub id: ObservationId,
    pub snapshot: Snapshot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FootprintPoint {
    pub observation: ObservationId,
    pub revision: u64,
    pub collection: u64,
    pub total_bytes: usize,
    pub retained_bytes: usize,
    pub pinned_bytes: usize,
    pub largest_free: usize,
    pub unreachable_objects: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Persistence {
    pub handle: Handle,
    pub first: ObservationId,
    pub last: ObservationId,
    pub observations: usize,
    pub observed_reachable: usize,
    pub first_bytes: usize,
    pub last_bytes: usize,
    pub locations_changed: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetentionSeries {
    pub observations: Vec<FootprintPoint>,
    pub persistence: BTreeMap<Handle, Persistence>,
}

impl RetentionSeries {
    pub fn continuously_reachable(&self) -> impl Iterator<Item = &Persistence> + '_ {
        self.persistence.values().filter(|item| item.observed_reachable == self.observations.len())
    }
}

/// Bounded observations of one heap, kept independently of live arena bytes.
/// A capture that cannot be admitted leaves earlier observations untouched.
pub struct History {
    capacity: usize,
    last: u64,
    entries: VecDeque<Observation>,
}

impl History {
    pub fn new(capacity: usize) -> HistoryResult<Self> {
        if capacity == 0 {
            return Err(HistoryError::ZeroCapacity);
        }
        Ok(Self { capacity, last: 0, entries: VecDeque::new() })
    }

    pub fn entries(&self) -> impl DoubleEndedIterator<Item = &Observation> {
        self.entries.iter()
    }

    pub fn resize(&mut self, capacity: usize) -> HistoryResult<Vec<ObservationId>> {
        if capacity == 0 {
            return Err(HistoryError::ZeroCapacity);
        }
        self.capacity = capacity;
        let count = self.entries.len().saturating_sub(capacity);
        Ok(self.entries.drain(..count).map(|entry| entry.id).collect())
    }

    pub fn get(&self, id: ObservationId) -> HistoryResult<&Snapshot> {
        let first = self.entries.front().ok_or(HistoryError::Absent(id))?.id.0;
        let index = id.0.checked_sub(first).and_then(|value| usize::try_from(value).ok());
        index.and_then(|index| self.entries.get(index))
            .map(|entry| &entry.snapshot).ok_or(HistoryError::Absent(id))
    }

    pub fn capture(&mut self, snapshot: Snapshot) -> HistoryResult<ObservationId> {
        self.validate_next(&snapshot)?;
        if let Some(last) = self.entries.back() {
            if snapshot == last.snapshot {
                return Ok(last.id);
            }
        }
        let next = self.last.checked_add(1).ok_or(HistoryError::Exhausted)?;
        let id = ObservationId(next);
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.last = next;
        self.entries.push_back(Observation { id, snapshot });
        Ok(id)
    }

    fn validate_next(&self, next: &Snapshot) -> HistoryResult<()> {
        let issues = next.invariants();
        if !issues.is_empty() {
            return Err(HistoryError::InvalidSnapshot(issues));
        }
        let Some(previous) = self.entries.back().map(|entry| &entry.snapshot) else {
            return Ok(());
        };
        if next.config != previous.config {
            return Err(HistoryError::ConfigChanged);
        }
        let revisions = next.revision.checked_sub(previous.revision).ok_or(HistoryError::RevisionReversed)?;
        let collections = next.collection.checked_sub(previous.collection).ok_or(HistoryError::CollectionMismatch)?;
        if collections > revisions {
            return Err(HistoryError::CollectionMismatch);
        }
        if revisions == 0 && next != previous {
            return Err(HistoryError::ContemporaneousConflict);
        }
        Ok(())
    }

    pub fn diff(&self, earlier: ObservationId, later: ObservationId) -> HistoryResult<SnapshotDelta> {
        if earlier > later {
            return Err(HistoryError::RevisionReversed);
        }
        Ok(self.get(earlier)?.delta(self.get(later)?))
    }

    pub fn audit(
        &self,
        before: ObservationId,
        after: ObservationId,
        report: &CollectionReport,
    ) -> HistoryResult<CollectionAudit> {
        if before >= after {
            return Err(HistoryError::RevisionReversed);
        }
        Ok(self.get(before)?.audit_collection(self.get(after)?, report))
    }

    pub fn retention_series(&self, kind: CollectionKind) -> RetentionSeries {
        let mut observations = Vec::new();
        let mut persistence = BTreeMap::<Handle, Persistence>::new();
        let mut offsets = BTreeMap::new();
        for entry in &self.entries {
            let snapshot = &entry.snapshot;
            let reach = snapshot.reachability(kind);
            let layout = snapshot.fragmentation().expect("capture validated the layout");
            observations.push(FootprintPoint {
                observation: entry.id,
                revision: snapshot.revision,
                collection: snapshot.collection,
                total_bytes: layout.stats.allocated,
                retained_bytes: reach.retained_bytes(snapshot),
                pinned_bytes: layout.fixed_bytes,
                largest_free: layout.stats.largest_free,
                unreachable_objects: reach.unreachable.len(),
            });
            for (&handle, item) in &snapshot.objects {
                let bytes = item.bytes.len();
                let record = persistence.entry(handle).or_insert(Persistence {
                    handle,
                    first: entry.id,
                    last: entry.id,
                    observations: 0,
                    observed_reachable: 0,
                    first_bytes: bytes,
                    last_bytes: bytes,
                    locations_changed: 0,
                });
                let offset = item.info.location.offset;
                if offsets.insert(handle, offset).is_some_and(|before| before != offset) {
                    record.locations_changed += 1;
                }
                record.last = entry.id;
                record.last_bytes = bytes;
                record.observations += 1;
                if reach.survivors.contains(&handle) {
                    record.observed_reachable += 1;
                }
            }
        }
        RetentionSeries { observations, persistence }
    }
}

