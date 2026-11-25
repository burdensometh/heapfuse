use std::{collections::BTreeMap, fmt, sync::{Arc, Mutex, MutexGuard}};

use crate::inspection::Snapshot;
use crate::{Allocation, Batch, CollectionOptions, CollectionReport, Error, Generation, Handle, Location, Result, Runtime};

use super::MutationReceipt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitMode {
    SameRevision,
    SameObservedValues,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Conflict {
    Revision { expected: u64, actual: u64 },
    ObjectGone(Handle),
    Location { handle: Handle, expected: Location, actual: Location },
    Generation { handle: Handle, expected: Generation, actual: Generation },
    Edge { handle: Handle, slot: usize, expected: Option<Handle>, actual: Option<Handle> },
    Bytes { handle: Handle, offset: usize, expected: Vec<u8>, actual: Vec<u8> },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SharedError {
    Poisoned,
    WrongRuntime,
    Runtime(Error),
    Conflict(Conflict),
}

impl From<Error> for SharedError {
    fn from(value: Error) -> Self {
        Self::Runtime(value)
    }
}

impl fmt::Display for SharedError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Poisoned => write!(out, "shared heap lock is poisoned"),
            Self::WrongRuntime => write!(out, "prepared mutation belongs to a different shared heap"),
            Self::Runtime(error) => fmt::Display::fmt(error, out),
            Self::Conflict(conflict) => write!(out, "prepared mutation conflict: {conflict:?}"),
        }
    }
}

impl std::error::Error for SharedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(error) => Some(error),
            _ => None,
        }
    }
}

type SharedResult<T> = std::result::Result<T, SharedError>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Observe {
    Location(Handle),
    Generation(Handle),
    Edge { handle: Handle, slot: usize },
    Bytes { handle: Handle, offset: usize, len: usize },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Observed {
    Location { handle: Handle, location: Location },
    Generation { handle: Handle, generation: Generation },
    Edge { handle: Handle, slot: usize, target: Option<Handle> },
    Bytes { handle: Handle, offset: usize, values: Vec<u8> },
}

impl Observed {
    fn capture(runtime: &Runtime, request: &Observe) -> Result<Self> {
        Ok(match *request {
            Observe::Location(handle) => Self::Location {
                handle,
                location: runtime.object(handle)?.location,
            },
            Observe::Generation(handle) => Self::Generation {
                handle,
                generation: runtime.object(handle)?.generation,
            },
            Observe::Edge { handle, slot } => Self::Edge {
                handle,
                slot,
                target: runtime.edge(handle, slot)?,
            },
            Observe::Bytes { handle, offset, len } => Self::Bytes {
                handle,
                offset,
                values: bytes_at(runtime, handle, offset, len)?.to_vec(),
            },
        })
    }

    fn handle(&self) -> Handle {
        match self {
            Self::Location { handle, .. } | Self::Generation { handle, .. }
            | Self::Edge { handle, .. } | Self::Bytes { handle, .. } => *handle,
        }
    }

    fn conflict(&self, runtime: &Runtime) -> Result<Option<Conflict>> {
        let handle = self.handle();
        if !runtime.contains(handle) {
            return Ok(Some(Conflict::ObjectGone(handle)));
        }
        Ok(match self {
            Self::Location { location, .. } => {
                let actual = runtime.object(handle)?.location;
                (actual != *location).then_some(Conflict::Location { handle, expected: *location, actual })
            }
            Self::Generation { generation, .. } => {
                let actual = runtime.object(handle)?.generation;
                (actual != *generation).then_some(Conflict::Generation { handle, expected: *generation, actual })
            }
            Self::Edge { slot, target, .. } => {
                let actual = runtime.edge(handle, *slot)?;
                (actual != *target).then_some(Conflict::Edge { handle, slot: *slot, expected: *target, actual })
            }
            Self::Bytes { offset, values, .. } => {
                let actual = bytes_at(runtime, handle, *offset, values.len())?;
                (actual != values.as_slice()).then(|| Conflict::Bytes {
                    handle,
                    offset: *offset,
                    expected: values.clone(),
                    actual: actual.to_vec(),
                })
            }
        })
    }
}

fn bytes_at(runtime: &Runtime, handle: Handle, offset: usize, len: usize) -> Result<&[u8]> {
    runtime.arena.byte_range(handle, offset, len)?;
    Ok(&runtime.bytes(handle)?[offset..offset + len])
}

/// Mutation prepared from a consistent read. Preparing does not acquire a
/// root lease. Objects may retire before an edit is submitted.
pub struct PreparedEdit {
    heap_id: u64,
    revision: u64,
    observations: Vec<Observed>,
    batch: Batch,
}

impl PreparedEdit {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn observations(&self) -> &[Observed] {
        &self.observations
    }

    pub fn batch(&mut self) -> &mut Batch {
        &mut self.batch
    }

    pub fn observed_edges(&self, source: Handle) -> BTreeMap<usize, Option<Handle>> {
        self.observations.iter().filter_map(|observation| match observation {
            Observed::Edge { handle, slot, target } if *handle == source => Some((*slot, *target)),
            _ => None,
        }).collect()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedReceipt {
    pub observed_revision: u64,
    pub committed_over: u64,
    pub mutation: MutationReceipt,
}

#[derive(Clone)]
pub struct SharedRuntime {
    inner: Arc<Mutex<Runtime>>,
}

impl SharedRuntime {
    pub fn new(runtime: Runtime) -> Self {
        Self { inner: Arc::new(Mutex::new(runtime)) }
    }

    fn lock(&self) -> SharedResult<MutexGuard<'_, Runtime>> {
        self.inner.lock().map_err(|_| SharedError::Poisoned)
    }

    /// Run an operation under the same exclusive gate used by writes and
    /// collection. Host callbacks must not reenter this shared runtime.
    pub fn access<T>(&self, operation: impl FnOnce(&mut Runtime) -> Result<T>) -> SharedResult<T> {
        let mut runtime = self.lock()?;
        Ok(operation(&mut runtime)?)
    }

    pub fn allocate(&self, request: Allocation<'_>) -> SharedResult<Handle> {
        self.access(|runtime| runtime.allocate(request))
    }

    pub fn snapshot(&self) -> SharedResult<Snapshot> {
        Ok(self.lock()?.snapshot())
    }

    pub fn collect(&self, options: CollectionOptions) -> SharedResult<CollectionReport> {
        self.access(|runtime| runtime.collect(options))
    }

    pub fn prepare(&self, requests: &[Observe]) -> SharedResult<PreparedEdit> {
        let runtime = self.lock()?;
        let observations = requests.iter().map(|request| Observed::capture(&runtime, request)).collect::<Result<_>>()?;
        Ok(PreparedEdit {
            heap_id: runtime.id,
            revision: runtime.revision(),
            observations,
            batch: Batch::new(),
        })
    }

    /// Compare the chosen observation contract and apply the whole batch
    /// while holding the same lock. Conflicts leave heap state untouched.
    pub fn commit(&self, edit: &PreparedEdit, mode: CommitMode) -> SharedResult<SharedReceipt> {
        let mut runtime = self.lock()?;
        if edit.heap_id != runtime.id {
            return Err(SharedError::WrongRuntime);
        }
        let current = runtime.revision();
        match mode {
            CommitMode::SameRevision if edit.revision != current => {
                return Err(SharedError::Conflict(Conflict::Revision { expected: edit.revision, actual: current }));
            }
            CommitMode::SameObservedValues => {
                for observation in &edit.observations {
                    if let Some(conflict) = observation.conflict(&runtime)? {
                        return Err(SharedError::Conflict(conflict));
                    }
                }
            }
            CommitMode::SameRevision => {}
        }
        let mutation = runtime.apply_batch(&edit.batch)?;
        Ok(SharedReceipt { observed_revision: edit.revision, committed_over: current, mutation })
    }

    /// Retry a short edit against fresh observations. The builder may be
    /// called more than once and should only populate the prepared batch.
    pub fn retry(
        &self,
        requests: &[Observe],
        mode: CommitMode,
        retries: usize,
        mut build: impl FnMut(&mut PreparedEdit) -> Result<()>,
    ) -> SharedResult<SharedReceipt> {
        for attempt in 0..=retries {
            let mut edit = self.prepare(requests)?;
            build(&mut edit)?;
            match self.commit(&edit, mode) {
                Err(SharedError::Conflict(_)) if attempt < retries => {}
                result => return result,
            }
        }
        unreachable!("retry range always contains the final attempt")
    }
}

