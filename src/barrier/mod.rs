pub mod shared;

use std::{collections::{BTreeMap, BTreeSet}, ops::Range};

use crate::{heap::Arena, Error, Generation, Handle, Result, Runtime};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RememberedEdge {
    pub source: Handle,
    pub slot: usize,
    pub target: Handle,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Mutation {
    Link {
        source: Handle,
        slot: usize,
        target: Option<Handle>,
    },
    CompareLink {
        source: Handle,
        slot: usize,
        expected: Option<Handle>,
        target: Option<Handle>,
    },
    Write {
        object: Handle,
        offset: usize,
        bytes: Vec<u8>,
    },
    CompareBytes {
        object: Handle,
        offset: usize,
        expected: Vec<u8>,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Batch {
    mutations: Vec<Mutation>,
}

impl Batch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, mutation: Mutation) -> &mut Self {
        self.mutations.push(mutation);
        self
    }

    pub fn link(&mut self, source: Handle, slot: usize, target: Option<Handle>) -> &mut Self {
        self.push(Mutation::Link { source, slot, target })
    }

    pub fn compare_link(
        &mut self,
        source: Handle,
        slot: usize,
        expected: Option<Handle>,
        target: Option<Handle>,
    ) -> &mut Self {
        self.push(Mutation::CompareLink { source, slot, expected, target })
    }

    pub fn write(&mut self, object: Handle, offset: usize, bytes: impl Into<Vec<u8>>) -> &mut Self {
        self.push(Mutation::Write { object, offset, bytes: bytes.into() })
    }

    pub fn compare_bytes(
        &mut self,
        object: Handle,
        offset: usize,
        expected: impl Into<Vec<u8>>,
    ) -> &mut Self {
        self.push(Mutation::CompareBytes { object, offset, expected: expected.into() })
    }

    pub fn operations(&self) -> &[Mutation] {
        &self.mutations
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MutationReceipt {
    pub revision: u64,
    pub edge_updates: usize,
    pub bytes_written: usize,
    pub old_sources_refreshed: usize,
    pub remembered_slots_examined: usize,
}

#[derive(Clone, Default)]
pub(crate) struct RememberedSet {
    sources: BTreeMap<Handle, BTreeMap<usize, Handle>>,
}

impl RememberedSet {
    pub fn replace_source(&mut self, arena: &Arena, source: Handle) -> usize {
        let Ok(object) = arena.get(source) else {
            self.sources.remove(&source);
            return 0;
        };
        if object.generation != Generation::Old {
            self.sources.remove(&source);
            return 0;
        }
        let edges = object.edges.iter().copied().enumerate().filter_map(|(slot, target)| {
            let target = target?;
            matches!(arena.get(target), Ok(target) if target.generation == Generation::Young)
                .then_some((slot, target))
        }).collect::<BTreeMap<_, _>>();
        if edges.is_empty() {
            self.sources.remove(&source);
        } else {
            self.sources.insert(source, edges);
        }
        object.edges.len()
    }

    pub fn rebuild(arena: &Arena) -> Self {
        let mut set = Self::default();
        for source in arena.objects().filter(|object| object.generation == Generation::Old) {
            set.replace_source(arena, source.handle);
        }
        set
    }

    pub fn source_handles(&self) -> impl Iterator<Item = Handle> + '_ {
        self.sources.keys().copied()
    }

    pub fn edges(&self) -> impl Iterator<Item = RememberedEdge> + '_ {
        self.sources.iter().flat_map(|(&source, edges)| {
            edges.iter().map(move |(&slot, &target)| RememberedEdge { source, slot, target })
        })
    }
}

struct Prepared<'a> {
    links: BTreeMap<(Handle, usize), Option<Handle>>,
    writes: Vec<(Range<usize>, &'a [u8])>,
    // Sparse bytes are kept only during validation when a comparison reads
    // the logical contents after preceding operations in this batch.
    overlay: BTreeMap<usize, u8>,
    receipt: MutationReceipt,
}

impl<'a> Prepared<'a> {
    fn prepare(arena: &Arena, batch: &'a Batch) -> Result<Self> {
        let mut plan = Self {
            links: BTreeMap::new(),
            writes: Vec::new(),
            overlay: BTreeMap::new(),
            receipt: MutationReceipt::default(),
        };
        let needs_overlay = batch.operations().iter().any(|op| matches!(op, Mutation::CompareBytes { .. }));
        for op in batch.operations() {
            match op {
                Mutation::Link { source, slot, target } => plan.link(arena, *source, *slot, *target)?,
                Mutation::CompareLink { source, slot, expected, target } => {
                    let old = arena.edge(*source, *slot)?;
                    let current = plan.links.get(&(*source, *slot)).copied().unwrap_or(old);
                    if current != *expected {
                        return Err(Error::Invariant(format!(
                            "batch edge comparison failed at {source}[{slot}]"
                        )));
                    }
                    plan.link(arena, *source, *slot, *target)?;
                }
                Mutation::Write { object, offset, bytes } => {
                    let range = arena.byte_range(*object, *offset, bytes.len())?;
                    if needs_overlay {
                        plan.overlay.extend(range.clone().zip(bytes.iter().copied()));
                    }
                    plan.writes.push((range, bytes));
                    plan.receipt.bytes_written += bytes.len();
                }
                Mutation::CompareBytes { object, offset, expected } => {
                    let range = arena.byte_range(*object, *offset, expected.len())?;
                    let before = arena.payload(*object)?;
                    let matches = range.zip(expected.iter().copied()).enumerate().all(
                        |(index, (address, byte))| {
                            plan.overlay.get(&address).copied().unwrap_or(before[*offset + index]) == byte
                        },
                    );
                    if !matches {
                        return Err(Error::Invariant(format!(
                            "batch byte comparison failed at {object}+{offset}"
                        )));
                    }
                }
            }
        }
        Ok(plan)
    }

    fn link(
        &mut self,
        arena: &Arena,
        source: Handle,
        slot: usize,
        target: Option<Handle>,
    ) -> Result<()> {
        arena.edge(source, slot)?;
        if let Some(handle) = target {
            arena.get(handle)?;
        }
        self.links.insert((source, slot), target);
        self.receipt.edge_updates += 1;
        Ok(())
    }

    fn commit(mut self, runtime: &mut Runtime) -> MutationReceipt {
        let mut old_sources = BTreeSet::new();
        for ((source, slot), target) in self.links {
            let object = runtime.arena.get_mut(source).expect("source was validated");
            object.edges[slot] = target;
            if object.generation == Generation::Old {
                old_sources.insert(source);
            }
            // Incremental-marking write barrier. Validation ran before any
            // mutation, so a failed batch never reaches this loop. Pure byte
            // writes are committed separately and deliberately carry no hook:
            // payload bytes contain no edges for the marker to re-read.
            if let Some(cycle) = runtime.incremental.as_mut() {
                cycle.note_edge_store(source, target).expect("handles were validated");
            }
        }
        for (range, bytes) in self.writes {
            runtime.arena.write_at(range, bytes);
        }
        for source in old_sources {
            self.receipt.old_sources_refreshed += 1;
            self.receipt.remembered_slots_examined += runtime.remembered.replace_source(&runtime.arena, source);
        }
        self.receipt
    }
}

impl Runtime {
    /// Validate the entire sequence before changing either arena or barrier state.
    /// Comparisons observe previous operations in the same batch.
    pub fn apply_batch(&mut self, batch: &Batch) -> Result<MutationReceipt> {
        let plan = Prepared::prepare(&self.arena, batch)?;
        if plan.links.is_empty() && plan.writes.is_empty() {
            return Ok(MutationReceipt { revision: self.revision, ..MutationReceipt::default() });
        }
        let revision = self.next_revision()?;
        let mut receipt = plan.commit(self);
        self.revision = revision;
        receipt.revision = revision;
        Ok(receipt)
    }

    pub fn set_edge(&mut self, source: Handle, slot: usize, target: Option<Handle>) -> Result<()> {
        let mut batch = Batch::new();
        batch.link(source, slot, target);
        self.apply_batch(&batch)?;
        Ok(())
    }

    pub fn edge(&self, source: Handle, slot: usize) -> Result<Option<Handle>> {
        self.arena.edge(source, slot)
    }

    pub fn write(&mut self, object: Handle, offset: usize, bytes: &[u8]) -> Result<()> {
        let mut batch = Batch::new();
        batch.write(object, offset, bytes);
        self.apply_batch(&batch)?;
        Ok(())
    }

    pub fn remembered_edges(&self) -> impl Iterator<Item = RememberedEdge> + '_ {
        self.remembered.edges()
    }
}

