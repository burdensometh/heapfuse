//! One-shot finalizers for unreachable objects at a major collection.
//!
//! A finalizer is registered against a live [`Handle`] and runs at most once:
//! after a collection round in which it was due, its registration is consumed,
//! whether or not the finalizer asked to re-root the target.
//!
//! Collection builds the next heap state on private clones. Weak slots pointing
//! at a finalizable target are cleared (with [`crate::WeakClearReason::Finalized`])
//! *before* the finalizer runs, so the context always observes the cleared
//! state. A finalizer that calls [`FinalizeContext::reroot`] installs a fresh
//! root in the staged root table; the collector then re-traces the staged heap
//! and keeps the resurrected target together with its strong-reachable
//! successors. If any finalizer returns an error, the whole round is discarded
//! and the runtime keeps its prior bytes, roots, weak entries and pending
//! events; the registration remains and the finalizer runs again on retry.

use std::{
    collections::BTreeMap,
    fmt,
};

use crate::{
    references::WeakTable,
    roots::RootTable,
    Error, Handle, Result, RootId, ScopeId, WeakId, WeakInfo, WeakClearReason,
};

/// Identity of a registered one-shot finalizer.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FinalizerId(pub(crate) u64);

impl FinalizerId {
    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for FinalizerId {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, out)
    }
}

/// Host error returned by a finalizer. The collector wraps it in
/// [`Error::Finalizer`] with the finalizer and target identity and rolls the
/// entire collection round back.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FinalizerError {
    pub message: String,
}

impl FinalizerError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for FinalizerError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.message)
    }
}

impl std::error::Error for FinalizerError {}

impl From<&str> for FinalizerError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<String> for FinalizerError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

/// Identifies a finalizer failure for the collection that aborted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FinalizerFailure {
    pub finalizer: FinalizerId,
    pub target: Handle,
    pub message: String,
}

impl fmt::Display for FinalizerFailure {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "finalizer {} for {} failed: {}",
            self.finalizer, self.target, self.message
        )
    }
}

/// Outcome of one finalizer invocation in a completed collection round.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FinalizationReport {
    pub finalizer: FinalizerId,
    pub target: Handle,
    /// 1-based execution order within the round (target handle order).
    pub order: usize,
    /// Roots installed by the finalizer via [`FinalizeContext::reroot`].
    pub roots: Vec<RootId>,
}

/// Public view of a pending finalizer registration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FinalizerInfo {
    pub id: FinalizerId,
    pub target: Handle,
}

/// The observation and re-root request handed to a finalizer.
///
/// All reads see the *staged* next-state of the collection: the target's bytes
/// and strong edges are still intact (the target has not been retired yet),
/// while weak references to the target have already been cleared and tagged
/// [`WeakClearReason::Finalized`]. Mutations requested through this context are
/// staged too and only become visible when the collection commits.
pub struct FinalizeContext<'a> {
    id: FinalizerId,
    target: Handle,
    order: usize,
    arena: &'a crate::heap::Arena,
    weak: &'a WeakTable,
    roots: &'a mut RootTable,
    roots_added: &'a mut Vec<RootId>,
}

impl<'a> FinalizeContext<'a> {
    /// The object whose unreachability triggered this finalizer.
    pub fn target(&self) -> Handle {
        self.target
    }

    /// The registration identity of this finalizer.
    pub fn finalizer_id(&self) -> FinalizerId {
        self.id
    }

    /// 1-based position of this invocation within the current round.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Intact payload bytes of the target in the staged heap.
    pub fn bytes(&self) -> Result<&'a [u8]> {
        self.arena.payload(self.target)
    }

    /// Read one strong edge slot of the target.
    pub fn edge(&self, slot: usize) -> Result<Option<Handle>> {
        self.arena.edge(self.target, slot)
    }

    /// Read all strong edge slots of the target.
    pub fn edges(&self) -> Result<&'a [Option<Handle>]> {
        Ok(&self.arena.get(self.target)?.edges)
    }

    /// Read a weak observer's staged target. `Ok(None)` means the slot has
    /// already been cleared for this round.
    pub fn weak_target(&self, id: WeakId) -> Result<Option<Handle>> {
        self.weak.target(id)
    }

    /// Why a weak observer is currently cleared in the staged weak table.
    pub fn weak_clear_reason(&self, id: WeakId) -> Option<WeakClearReason> {
        self.weak.clear_reason(id)
    }

    /// Snapshot of the staged weak-reference list, including clear reasons.
    pub fn weak_entries(&self) -> impl Iterator<Item = WeakInfo> + '_ {
        self.weak.entries()
    }

    /// Request a fresh strong root for the finalized target. The root is staged
    /// in the collection's root table; the collector re-traces from it and
    /// keeps the target and its strong successors alive.
    pub fn reroot(&mut self, scope: Option<ScopeId>) -> Result<RootId> {
        let id = self.roots.add(self.target, scope)?;
        self.roots_added.push(id);
        Ok(id)
    }

    /// Roots this finalizer has installed so far in this invocation.
    pub fn roots_added(&self) -> &[RootId] {
        self.roots_added
    }
}

/// Host-supplied one-shot finalizer. Implementations must be `Send` so the
/// runtime remains usable behind the mutex-backed shared barrier.
pub trait Finalizer: Send {
    fn finalize<'a>(
        &mut self,
        ctx: &mut FinalizeContext<'a>,
    ) -> std::result::Result<(), FinalizerError>;
}

/// Adapter allowing closures to be registered as finalizers.
struct ClosureFinalizer<F>(F);

impl<F> Finalizer for ClosureFinalizer<F>
where
    F: for<'a> FnMut(&mut FinalizeContext<'a>) -> std::result::Result<(), FinalizerError>
        + Send
        + 'static,
{
    fn finalize<'a>(
        &mut self,
        ctx: &mut FinalizeContext<'a>,
    ) -> std::result::Result<(), FinalizerError> {
        (self.0)(ctx)
    }
}

pub(crate) struct FinalizerEntry {
    pub target: Handle,
    pub callback: Box<dyn Finalizer + Send>,
}

#[derive(Default)]
pub(crate) struct FinalizerTable {
    next: u64,
    entries: BTreeMap<FinalizerId, FinalizerEntry>,
}

impl FinalizerTable {
    pub(crate) fn register(
        &mut self,
        target: Handle,
        callback: Box<dyn Finalizer + Send>,
    ) -> Result<FinalizerId> {
        self.next = self
            .next
            .checked_add(1)
            .ok_or(Error::IdExhausted("finalizer"))?;
        let id = FinalizerId(self.next);
        self.entries.insert(id, FinalizerEntry { target, callback });
        Ok(id)
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = FinalizerInfo> + '_ {
        self.entries
            .iter()
            .map(|(&id, entry)| FinalizerInfo { id, target: entry.target })
    }

    /// Pending invocations for targets in the retiring set, ordered by target
    /// handle and then registration identity for deterministic rounds.
    pub(crate) fn due(
        &self,
        retiring: &std::collections::BTreeSet<Handle>,
    ) -> Vec<(FinalizerId, Handle)> {
        let mut due: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&id, entry)| retiring.contains(&entry.target).then_some((id, entry.target)))
            .collect();
        due.sort_unstable_by_key(|(id, target)| (*target, *id));
        due
    }

    /// Invoke every due finalizer against staged collection state. On the
    /// first host error the failure is returned without consuming anything;
    /// the caller discards all staged state and leaves this table intact.
    pub(crate) fn run_due(
        &mut self,
        due: &[(FinalizerId, Handle)],
        arena: &crate::heap::Arena,
        weak: &WeakTable,
        roots: &mut RootTable,
    ) -> Result<Vec<FinalizationReport>> {
        let mut reports = Vec::with_capacity(due.len());
        for (order, (id, target)) in due.iter().enumerate() {
            let entry = self
                .entries
                .get_mut(id)
                .ok_or(Error::Invariant("finalizer registration vanished".into()))?;
            let mut roots_added = Vec::new();
            {
                let mut ctx = FinalizeContext {
                    id: *id,
                    target: *target,
                    order: order + 1,
                    arena,
                    weak,
                    roots,
                    roots_added: &mut roots_added,
                };
                if let Err(error) = entry.callback.finalize(&mut ctx) {
                    return Err(Error::Finalizer(FinalizerFailure {
                        finalizer: *id,
                        target: *target,
                        message: error.message,
                    }));
                }
            }
            reports.push(FinalizationReport {
                finalizer: *id,
                target: *target,
                order: order + 1,
                roots: roots_added,
            });
        }
        Ok(reports)
    }

    /// Consume registrations that ran in a committed round (one-shot).
    pub(crate) fn consume(&mut self, ids: impl IntoIterator<Item = FinalizerId>) {
        for id in ids {
            self.entries.remove(&id);
        }
    }

    /// Drop registrations whose targets were retired without a major
    /// finalization round (for example a young collection sweeping a young
    /// object); the registration dies together with its object.
    pub(crate) fn remove_targets(&mut self, targets: &std::collections::BTreeSet<Handle>) {
        self.entries.retain(|_, entry| !targets.contains(&entry.target));
    }
}

impl crate::Runtime {
    /// Register a one-shot finalizer for a live object. The callback runs at
    /// the next major (full) collection that finds the target unreachable.
    pub fn register_finalizer<F>(&mut self, target: Handle, finalizer: F) -> Result<FinalizerId>
    where
        F: for<'a> FnMut(&mut FinalizeContext<'a>) -> std::result::Result<(), FinalizerError>
            + Send
            + 'static,
    {
        self.arena.get(target)?;
        let revision = self.next_revision()?;
        let id = self.finalizers.register(target, Box::new(ClosureFinalizer(finalizer)))?;
        self.revision = revision;
        Ok(id)
    }

    /// Register a stateful finalizer implementing the [`Finalizer`] trait.
    pub fn register_finalizer_trait(
        &mut self,
        target: Handle,
        finalizer: Box<dyn Finalizer + Send>,
    ) -> Result<FinalizerId> {
        self.arena.get(target)?;
        let revision = self.next_revision()?;
        let id = self.finalizers.register(target, finalizer)?;
        self.revision = revision;
        Ok(id)
    }

    /// Pending one-shot finalizer registrations. Consumed registrations are
    /// removed after their round commits.
    pub fn finalizer_entries(&self) -> impl Iterator<Item = FinalizerInfo> + '_ {
        self.finalizers.entries()
    }
}
