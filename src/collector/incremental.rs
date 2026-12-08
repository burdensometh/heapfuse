//! Segmented incremental marking for major (full) collections.
//!
//! The host drives a cycle explicitly:
//!
//! 1. [`Runtime::begin_incremental_collection`](crate::Runtime::begin_incremental_collection)
//!    seeds an empty tri-color marker from the strong roots.
//! 2. [`Runtime::mark_step`](crate::Runtime::mark_step) scans at most a
//!    caller-chosen number of strong edge slots per call. A gray object keeps
//!    a per-object scan cursor, so one object with a huge fan-out can be
//!    suspended in the middle of its edge array and resumed on the next call.
//! 3. While the cycle is open, the mutator keeps working through the normal
//!    APIs. Write barriers keep the marker conservative:
//!    - a strong edge stored into a fully scanned (black) source re-grays the
//!      source so its new targets are discovered;
//!    - any root table change arms a root reseed for the next step;
//!    - objects allocated during the cycle are born marked.
//!
//!    Pure byte writes carry no references and never touch the marker, so
//!    repeated payload writes cannot make scanned edges scan again. Batches
//!    validate before mutating, which means a rejected batch cannot move the
//!    marking basis either.
//! 4. [`Runtime::commit_incremental_collection`](crate::Runtime::commit_incremental_collection)
//!    runs, at the quiet safepoint, an exact final closure through the same
//!    segmented engine starting from the roots as they exist at commit time.
//!    That remark removes any marks that outlived their last root or edge, so
//!    the committed live set is identical to running a full major collection
//!    at the commit revision: newly reachable chains survive and objects that
//!    became unreachable are retired.
//! 5. [`Runtime::cancel_incremental_collection`](crate::Runtime::cancel_incremental_collection)
//!    drops every marker structure. No object is retired and no weak
//!    reference is invalidated until a commit publishes.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    collector::{CollectionOptions, CollectionReport, MarkWork},
    roots::RootTable,
    Error, Handle, Result, Runtime,
};

/// Public progress view returned by each marking segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IncrementalProgress {
    /// Strong edge slots read during this segment.
    pub slots_scanned: usize,
    /// Distinct objects marked so far, including objects born marked.
    pub marked_objects: usize,
    /// Objects still holding an un-finished scan cursor.
    pub gray_objects: usize,
    /// Fully scanned objects whose edges changed afterwards and need a rescan.
    pub dirty_objects: usize,
    /// A root change happened since the last root reseed.
    pub roots_dirty: bool,
    /// Every reachable object has been scanned and nothing is waiting.
    pub complete: bool,
    /// Accumulated marking counters for the whole open cycle.
    pub work: MarkWork,
}

/// Marker state kept for one open incremental major collection.
///
/// `gray` doubles as the gray work queue: iteration order is deterministic and
/// each entry remembers the next edge slot to read. `black` is the set of
/// objects whose full edge array has been read at least once. `dirty` is the
/// subset of black objects whose edges changed after that read; they re-enter
/// `gray` with cursor zero on the next segment.
#[derive(Clone, Debug)]
pub(crate) struct IncrementalCycle {
    options: CollectionOptions,
    seen: BTreeSet<Handle>,
    black: BTreeSet<Handle>,
    gray: BTreeMap<Handle, usize>,
    dirty: BTreeSet<Handle>,
    roots_dirty: bool,
    work: MarkWork,
}

impl IncrementalCycle {
    fn begin(options: CollectionOptions, roots: &RootTable) -> Result<Self> {
        let mut cycle = Self {
            options,
            seen: BTreeSet::new(),
            black: BTreeSet::new(),
            gray: BTreeMap::new(),
            dirty: BTreeSet::new(),
            roots_dirty: false,
            work: MarkWork::default(),
        };
        cycle.reseed_roots(roots)?;
        Ok(cycle)
    }

    fn reseed_roots(&mut self, roots: &RootTable) -> Result<()> {
        for handle in roots.strong_targets() {
            self.work.roots_examined += 1;
            self.discover(handle)?;
        }
        self.roots_dirty = false;
        self.work.root_reseeds += 1;
        Ok(())
    }

    fn discover(&mut self, handle: Handle) -> Result<()> {
        if self.seen.insert(handle) {
            self.gray.entry(handle).or_insert(0);
            self.work.peak_pending = self.work.peak_pending.max(self.gray.len());
        }
        Ok(())
    }

    /// Barrier hook for one committed strong-edge store. Only stores into an
    /// object whose edges have already been fully read can lose a target, so
    /// only those sources need rescanning.
    pub(crate) fn note_edge_store(&mut self, source: Handle, target: Option<Handle>) -> Result<()> {
        if self.black.contains(&source) && !self.gray.contains_key(&source) {
            self.dirty.insert(source);
        }
        if let Some(handle) = target {
            self.discover(handle)?;
        }
        Ok(())
    }

    /// Barrier hook for any committed root table mutation. The next segment
    /// re-reads every strong root instead of trusting the old seed.
    pub(crate) fn note_root_change(&mut self) {
        self.roots_dirty = true;
    }

    /// Barrier hook for an allocation committed while the cycle is open.
    pub(crate) fn note_allocation(&mut self, handle: Handle) -> Result<()> {
        self.work.allocations_born_marked += 1;
        self.discover(handle)
    }

    fn reenqueue_dirty(&mut self) {
        let dirty = std::mem::take(&mut self.dirty);
        for handle in dirty {
            self.black.remove(&handle);
            self.gray.entry(handle).or_insert(0);
            self.work.rescanned_objects += 1;
        }
        self.work.peak_pending = self.work.peak_pending.max(self.gray.len());
    }

    /// Scan at most `slot_budget` strong edge slots. The budget counts edge
    /// reads only; root seeding and queue management do not consume it.
    pub(crate) fn step(&mut self, runtime: &Runtime, slot_budget: usize) -> Result<IncrementalProgress> {
        if slot_budget == 0 {
            return Err(Error::InvalidConfig("marking slot budget must be positive"));
        }
        if self.roots_dirty {
            self.reseed_roots(&runtime.roots)?;
        }
        self.reenqueue_dirty();

        let mut slots_scanned = 0;
        // Finalizing an edge-free object reads no edge slots but must still be
        // bounded so a segment never walks an unbounded number of objects.
        let mut free_finalizations = 0;
        while slots_scanned < slot_budget {
            let Some((handle, cursor)) = self.gray.iter().next().map(|(handle, cursor)| (*handle, *cursor)) else {
                break;
            };
            let edges = runtime.edges(handle)?.to_vec();
            if cursor >= edges.len() {
                if free_finalizations >= slot_budget {
                    break;
                }
                free_finalizations += 1;
                // Fully read (including zero-edge objects): finalize without
                // consuming any of the edge-slot budget.
                self.gray.remove(&handle);
                self.black.insert(handle);
                continue;
            }
            let remaining = slot_budget - slots_scanned;
            let take = remaining.min(edges.len() - cursor);
            for slot in cursor..cursor + take {
                if let Some(target) = edges[slot] {
                    self.discover(target)?;
                }
            }
            slots_scanned += take;
            self.work.traced_slots += take;
            let next_cursor = cursor + take;
            if next_cursor >= edges.len() {
                self.gray.remove(&handle);
                self.black.insert(handle);
            } else {
                // This object's fan-out exceeded the remaining budget: park
                // the cursor and resume it on the next segment.
                *self.gray.get_mut(&handle).expect("gray entry present") = next_cursor;
                break;
            }
        }
        self.work.incremental_steps += 1;
        self.work.marked_objects = self.seen.len();
        Ok(self.progress(slots_scanned))
    }

    fn progress(&self, slots_scanned: usize) -> IncrementalProgress {
        IncrementalProgress {
            slots_scanned,
            marked_objects: self.seen.len(),
            gray_objects: self.gray.len(),
            dirty_objects: self.dirty.len(),
            roots_dirty: self.roots_dirty,
            complete: self.gray.is_empty() && self.dirty.is_empty() && !self.roots_dirty,
            work: self.work,
        }
    }
}

impl Runtime {
    /// Open an incremental major collection. Only full collections can run
    /// incrementally; ordinary mutator operations remain available until the
    /// cycle is committed or cancelled.
    pub fn begin_incremental_collection(
        &mut self,
        options: CollectionOptions,
    ) -> Result<IncrementalProgress> {
        if self.incremental.is_some() {
            return Err(Error::InvalidConfig("an incremental collection is already in progress"));
        }
        if options.kind != super::CollectionKind::Full {
            return Err(Error::InvalidConfig("incremental marking supports full collections only"));
        }
        let cycle = IncrementalCycle::begin(options, &self.roots)?;
        let progress = cycle.progress(0);
        self.incremental = Some(cycle);
        Ok(progress)
    }

    /// Run one bounded marking segment. `slot_budget` is the maximum number of
    /// strong edge slots read by this call.
    pub fn mark_step(&mut self, slot_budget: usize) -> Result<IncrementalProgress> {
        if self.incremental.is_none() {
            return Err(Error::InvalidConfig("no incremental collection is in progress"));
        }
        // Move the cycle out so the marker can borrow the runtime read-only
        // while its own state stays mutable; restore it before returning.
        let mut cycle = self.incremental.take().expect("checked above");
        let result = cycle.step(self, slot_budget);
        self.incremental = Some(cycle);
        result
    }

    /// Observe the open cycle without scanning anything.
    pub fn incremental_progress(&self) -> Result<IncrementalProgress> {
        self.incremental
            .as_ref()
            .map(|cycle| cycle.progress(0))
            .ok_or_else(|| Error::InvalidConfig("no incremental collection is in progress"))
    }

    /// Abandon the open cycle. Marker state disappears without any retirement,
    /// weak invalidation, revision change, or collection number advance, so a
    /// later ordinary collection behaves exactly as if the cycle never ran.
    pub fn cancel_incremental_collection(&mut self) -> Result<()> {
        if self.incremental.take().is_none() {
            return Err(Error::InvalidConfig("no incremental collection is in progress"));
        }
        Ok(())
    }

    /// Finish the open cycle. A fresh segmented closure over the roots and
    /// edges present at this quiet safepoint gives the exact full-collection
    /// live set; the rest of the transaction is the same build-before-publish
    /// sequence used by [`Runtime::collect`].
    pub fn commit_incremental_collection(&mut self) -> Result<CollectionReport> {
        let cycle = self
            .incremental
            .take()
            .ok_or_else(|| Error::InvalidConfig("no incremental collection is in progress"))?;
        match self.finish_incremental(&cycle) {
            Ok(report) => Ok(report),
            Err(error) => {
                // Keep the cycle available so the host can retry or cancel;
                // nothing observable has been published.
                self.incremental = Some(cycle);
                Err(error)
            }
        }
    }

    fn finish_incremental(&mut self, cycle: &IncrementalCycle) -> Result<CollectionReport> {
        let options = cycle.options;
        // Exact remark at the quiet safepoint: a brand-new segmented closure
        // from the current roots. It is driven in bounded segments here, but
        // no mutator runs between them, so its result equals an atomic full
        // trace performed at this revision.
        let mut remark = IncrementalCycle::begin(options, &self.roots)?;
        loop {
            let progress = remark.step(self, usize::MAX)?;
            if progress.complete {
                break;
            }
        }
        let mut work = cycle.work;
        work.add(remark.work);

        let revision = self.next_revision()?;
        let collection = self
            .collection
            .checked_add(1)
            .ok_or(Error::IdExhausted("collection"))?;
        let prepared = self.prepare_publish(options, revision, collection, remark.seen, work)?;
        self.publish(prepared, revision, collection)
    }
}
