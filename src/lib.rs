#![forbid(unsafe_code)]

//! Byte-backed managed objects, stable handles, and explicit collection.
//!
//! The host controls safepoints. A handle can be copied freely, but only an
//! explicit root or a pin guarantees that the object survives collection.

pub mod barrier;
pub mod collector;
pub mod heap;
pub mod inspection;
pub mod references;
pub mod roots;

use std::{error::Error as StdError, fmt, ops::Range};

pub use barrier::{Batch, MutationReceipt, RememberedEdge};
pub use collector::{CollectionKind, CollectionOptions, CollectionReport, FaultPoint, MovePlan};
pub use heap::{
    Allocation, Generation, Handle, Location, ObjectInfo, ReservedWindow, SpaceStats, WindowHandle,
    WindowId, WindowLease, WindowMove, WindowReservation, WindowRequest, ReservationId,
};
pub use references::{WeakEvent, WeakId};
pub use roots::{PinId, RootId, ScopeId};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidConfig(&'static str),
    InvalidSize(usize),
    InvalidAlignment(usize),
    TooManyEdges {
        requested: usize,
        limit: usize,
    },
    OutOfSpace {
        size: usize,
        alignment: usize,
        free: usize,
    },
    UnknownObject(Handle),
    UnknownRoot(RootId),
    UnknownScope(ScopeId),
    UnknownPin(PinId),
    UnknownWeak(WeakId),
    EdgeOutOfBounds {
        source: Handle,
        slot: usize,
        len: usize,
    },
    BytesOutOfBounds {
        object: Handle,
        offset: usize,
        len: usize,
        size: usize,
    },
    IdExhausted(&'static str),
    StalePlan,
    Injected(FaultPoint),
    Invariant(String),
    InvalidSnapshot {
        line: usize,
        message: String,
    },
    UnknownWindow(WindowId),
    WindowUnalignedStart {
        start: usize,
        alignment: usize,
    },
    WindowRangeOutOfBounds {
        range: Range<usize>,
        capacity: usize,
    },
    WindowOverlapsReservation {
        requested: Range<usize>,
        existing: Range<usize>,
        id: WindowId,
    },
    WindowBlocked {
        window: Range<usize>,
        handle: Handle,
        location: Location,
    },
    WindowEvacuationFull {
        window: Range<usize>,
        required: usize,
        free_outside: usize,
    },
    WindowAllocationTooLarge {
        id: WindowId,
        window: Range<usize>,
        size: usize,
        alignment: usize,
        available: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(out, "{message}"),
            Self::Invariant(message) => write!(out, "{message}"),
            Self::InvalidSize(size) => write!(out, "invalid object size {size}"),
            Self::InvalidAlignment(alignment) => write!(out, "invalid alignment {alignment}"),
            Self::TooManyEdges { requested, limit } => {
                write!(out, "{requested} edge slots exceed limit {limit}")
            }
            Self::OutOfSpace { size, alignment, free } => {
                write!(out, "cannot place {size} bytes aligned to {alignment} ({free} bytes free)")
            }
            Self::UnknownObject(handle) => write!(out, "unknown object {handle}"),
            Self::UnknownRoot(id) => write!(out, "unknown root {id}"),
            Self::UnknownScope(id) => write!(out, "unknown root scope {id}"),
            Self::UnknownPin(id) => write!(out, "unknown pin {id}"),
            Self::UnknownWeak(id) => write!(out, "unknown weak reference {id}"),
            Self::EdgeOutOfBounds { source, slot, len } => {
                write!(out, "slot {slot} is outside {source}'s {len} edge slots")
            }
            Self::BytesOutOfBounds { object, offset, len, size } => {
                write!(out, "byte range {offset}+{len} is outside {object}'s {size} bytes")
            }
            Self::IdExhausted(kind) => write!(out, "{kind} identity space exhausted"),
            Self::StalePlan => write!(out, "relocation plan is stale or belongs to another heap"),
            Self::Injected(point) => write!(out, "collection interrupted at {point:?}"),
            Self::InvalidSnapshot { line, message } => write!(out, "snapshot line {line}: {message}"),
            Self::UnknownWindow(id) => write!(out, "unknown or consumed window reservation {id}"),
            Self::WindowUnalignedStart { start, alignment } => write!(
                out,
                "window start {start} is not aligned to {alignment}"
            ),
            Self::WindowRangeOutOfBounds { range, capacity } => write!(
                out,
                "window {range:?} is outside heap capacity {capacity}"
            ),
            Self::WindowOverlapsReservation { requested, existing, id } => write!(
                out,
                "requested window {requested:?} overlaps active reservation {id} at {existing:?}"
            ),
            Self::WindowBlocked { window, handle, location } => write!(
                out,
                "window {window:?} cannot be emptied: fixed object {handle} at {location:?} intersects it"
            ),
            Self::WindowEvacuationFull { window, required, free_outside } => write!(
                out,
                "window {window:?} evacuation needs {required} bytes outside it but only {free_outside} are free"
            ),
            Self::WindowAllocationTooLarge { id, window, size, alignment, available } => write!(
                out,
                "allocation of {size} bytes aligned to {alignment} does not fit in reservation {id} at {window:?} ({available} bytes available at the aligned start)"
            ),
        }
    }
}

impl StdError for Error {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Config {
    pub capacity: usize,
    pub promotion_age: u32,
    pub max_edge_slots: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            capacity: 64 * 1024,
            promotion_age: 2,
            max_edge_slots: 4096,
        }
    }
}

impl Config {
    fn validate(self) -> Result<Self> {
        if self.capacity == 0 {
            return Err(Error::InvalidConfig("heap capacity must be positive"));
        }
        if self.promotion_age == 0 {
            return Err(Error::InvalidConfig("promotion age must be positive"));
        }
        if self.max_edge_slots == 0 {
            return Err(Error::InvalidConfig("edge slot limit must be positive"));
        }
        Ok(self)
    }
}

pub struct Runtime {
    pub(crate) arena: heap::Arena,
    pub(crate) roots: roots::RootTable,
    pub(crate) remembered: barrier::RememberedSet,
    pub(crate) weak: references::WeakTable,
    config: Config,
    id: u64,
    revision: u64,
    collection: u64,
}

impl Runtime {
    pub fn new(config: Config) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_HEAP: AtomicU64 = AtomicU64::new(1);

        let config = config.validate()?;
        let arena = heap::Arena::new(config.capacity)?;
        let id = NEXT_HEAP
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
            .map_err(|_| Error::IdExhausted("heap"))?;
        Ok(Self {
            arena,
            roots: roots::RootTable::default(),
            remembered: barrier::RememberedSet::default(),
            weak: references::WeakTable::default(),
            config,
            id,
            revision: 0,
            collection: 0,
        })
    }

    pub fn config(&self) -> Config {
        self.config
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn collection_number(&self) -> u64 {
        self.collection
    }

    fn next_revision(&self) -> Result<u64> {
        self.revision.checked_add(1).ok_or(Error::IdExhausted("revision"))
    }

    pub fn allocate(&mut self, allocation: Allocation<'_>) -> Result<Handle> {
        if allocation.edge_slots > self.config.max_edge_slots {
            return Err(Error::TooManyEdges {
                requested: allocation.edge_slots,
                limit: self.config.max_edge_slots,
            });
        }
        let revision = self.next_revision()?;
        let handle = self.arena.allocate(allocation)?;
        self.revision = revision;
        Ok(handle)
    }

    pub fn contains(&self, handle: Handle) -> bool {
        self.arena.get(handle).is_ok()
    }

    pub fn object(&self, handle: Handle) -> Result<ObjectInfo> {
        Ok(self.arena.get(handle)?.info())
    }

    pub fn bytes(&self, handle: Handle) -> Result<&[u8]> {
        self.arena.payload(handle)
    }

    pub fn edges(&self, handle: Handle) -> Result<&[Option<Handle>]> {
        Ok(&self.arena.get(handle)?.edges)
    }

    pub fn handles(&self) -> impl Iterator<Item = Handle> + '_ {
        self.arena.objects().map(|object| object.handle)
    }

    pub fn space(&self) -> SpaceStats {
        self.arena.stats()
    }
}

