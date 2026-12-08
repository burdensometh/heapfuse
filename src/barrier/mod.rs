pub mod shared;

use std::{collections::{BTreeMap, BTreeSet}, ops::Range};

use crate::{heap::{Arena, SlotReadMeter}, Error, Generation, Handle, Result, Runtime};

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
    /// Sparse index: old source -> (written slot -> young target).
    /// Only slots known to hold an old-to-young edge are stored; a source
    /// with no such slot is absent. Multiple slots (even in one source) may
    /// name the same young target; each slot is an independent entry so
    /// deleting one edge never releases the shared target while another
    /// entry survives.
    sources: BTreeMap<Handle, BTreeMap<usize, Handle>>,
}

impl RememberedSet {
    /// Install one committed slot edit into the sparse index. The arena cell
    /// already contains `target`; only this slot's membership changes, so a
    /// single-slot mutation costs one slot inspection (the validation read),
    /// never a scan of the source's whole edge table.
    pub(crate) fn apply_slot_edit(
        &mut self,
        arena: &Arena,
        source: Handle,
        slot: usize,
        target: Option<Handle>,
    ) {
        let source_is_old = arena
            .get(source)
            .is_ok_and(|object| object.generation == Generation::Old);
        if !source_is_old {
            // Young sources are not remembered: their edges are traced from
            // roots during young marking. Generations only change at a
            // safepoint, so a batch never observes a promoted source here.
            return;
        }
        let crosses_generation = target.is_some_and(|target| {
            arena
                .get(target)
                .is_ok_and(|object| object.generation == Generation::Young)
        });
        if crosses_generation {
            let target = target.expect("cross-generation edge has a target");
            self.sources.entry(source).or_default().insert(slot, target);
        } else if let Some(slots) = self.sources.get_mut(&source) {
            slots.remove(&slot);
            if slots.is_empty() {
                self.sources.remove(&source);
            }
        }
    }

    /// Advance the index across a collection safepoint.
    ///
    /// `arena` is the next-state clone after retirement, aging/promotion and
    /// layout. Identity transitions already computed by the collector prune
    /// or reclassify index entries without reading their slots:
    ///
    /// * entries whose target retired are dropped;
    /// * entries whose target promoted to old are old-to-old now and dropped;
    /// * maps of retired old sources are removed;
    /// * each newly promoted source is an old source from this round on, and
    ///   its own original slot table is scanned once to index its edges to
    ///   still-young targets (the one permitted whole-table scan).
    ///
    /// Returns the next index and the number of slots read by promotion
    /// scans, so the collector can fold the real reads into mark work.
    pub(crate) fn reconcile_after_collection(
        mut self,
        arena: &Arena,
        retired: &BTreeSet<Handle>,
        promoted: &[Handle],
        meter: &mut SlotReadMeter,
    ) -> Result<(Self, usize)> {
        let promoted_set: BTreeSet<Handle> = promoted.iter().copied().collect();

        for slots in self.sources.values_mut() {
            slots.retain(|_, target| {
                !retired.contains(&*target) && !promoted_set.contains(&*target)
            });
        }
        self.sources.retain(|_, slots| !slots.is_empty());

        for &source in retired {
            self.sources.remove(&source);
        }

        let mut promotion_slot_reads = 0;
        for &source in promoted {
            let object = arena.get(source)?;
            let mut slots = BTreeMap::new();
            for (slot, target) in object.edges.iter().copied().enumerate() {
                // Real slot-table walk of the promoted object's own edges.
                meter.record(1);
                promotion_slot_reads += 1;
                if let Some(target) = target {
                    if arena
                        .get(target)
                        .is_ok_and(|item| item.generation == Generation::Young)
                    {
                        slots.insert(slot, target);
                    }
                }
            }
            if slots.is_empty() {
                self.sources.remove(&source);
            } else {
                self.sources.insert(source, slots);
            }
        }
        Ok((self, promotion_slot_reads))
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
    fn prepare(arena: &Arena, meter: &mut SlotReadMeter, batch: &'a Batch) -> Result<Self> {
        let mut plan = Self {
            links: BTreeMap::new(),
            writes: Vec::new(),
            overlay: BTreeMap::new(),
            receipt: MutationReceipt::default(),
        };
        let needs_overlay = batch.operations().iter().any(|op| matches!(op, Mutation::CompareBytes { .. }));
        for op in batch.operations() {
            match op {
                Mutation::Link { source, slot, target } => {
                    plan.link(arena, meter, *source, *slot, *target)?
                }
                Mutation::CompareLink { source, slot, expected, target } => {
                    let old = arena.read_edge_slot(*source, *slot, meter)?;
                    let current = plan.links.get(&(*source, *slot)).copied().unwrap_or(old);
                    if current != *expected {
                        return Err(Error::Invariant(format!(
                            "batch edge comparison failed at {source}[{slot}]"
                        )));
                    }
                    plan.link(arena, meter, *source, *slot, *target)?;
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
        meter: &mut SlotReadMeter,
        source: Handle,
        slot: usize,
        target: Option<Handle>,
    ) -> Result<()> {
        arena.read_edge_slot(source, slot, meter)?;
        if let Some(handle) = target {
            arena.get(handle)?;
        }
        self.links.insert((source, slot), target);
        self.receipt.edge_updates += 1;
        Ok(())
    }

    fn commit(mut self, runtime: &mut Runtime) -> MutationReceipt {
        // Write every validated edge cell first and remember which old
        // sources/slots changed. The index is updated per slot afterwards;
        // no source table is rescanned.
        let mut old_sources = BTreeSet::new();
        let mut old_edits: Vec<(Handle, usize, Option<Handle>)> = Vec::new();
        for ((source, slot), target) in self.links {
            let object = runtime.arena.get_mut(source).expect("source was validated");
            object.edges[slot] = target;
            if object.generation == Generation::Old {
                old_sources.insert(source);
                old_edits.push((source, slot, target));
            }
        }
        for (range, bytes) in self.writes {
            runtime.arena.write_at(range, bytes);
        }
        for (source, slot, target) in old_edits {
            runtime
                .remembered
                .apply_slot_edit(&runtime.arena, source, slot, target);
        }
        for _source in &old_sources {
            self.receipt.old_sources_refreshed += 1;
        }
        self.receipt
    }
}

impl Runtime {
    /// Validate the entire sequence before changing either arena or barrier state.
    /// Comparisons observe previous operations in the same batch. A failed
    /// preparation returns before any arena edge or remembered-index cell is
    /// touched, so a rejected batch cannot dirty the index.
    pub fn apply_batch(&mut self, batch: &Batch) -> Result<MutationReceipt> {
        let reads_before = self.slot_meter.count();
        let plan = Prepared::prepare(&self.arena, &mut self.slot_meter, batch)?;
        if plan.links.is_empty() && plan.writes.is_empty() {
            return Ok(MutationReceipt { revision: self.revision, ..MutationReceipt::default() });
        }
        let revision = self.next_revision()?;
        let mut receipt = plan.commit(self);
        // The receipt reports the real old-slot inspections performed while
        // validating and applying this batch (one per touched old slot, plus
        // the explicit comparison reads); it is the meter delta for the call.
        receipt.remembered_slots_examined =
            (self.slot_meter.count().saturating_sub(reads_before)) as usize;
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

