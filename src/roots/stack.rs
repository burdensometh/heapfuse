use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::inspection::Snapshot;
use crate::{CollectionOptions, CollectionReport, Config, Error, Handle, Result, RootId, Runtime, ScopeId};

/// Guest frame identities are monotonic across pushes and pops. Each frame
/// controls only its own root tokens.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FrameId(u64);

impl FrameId {
    pub fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for FrameId {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, out)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrameLayout {
    slots: usize,
    signature: Vec<usize>,
}

impl FrameLayout {
    /// The signature lists the slots interpreted as references by the guest's
    /// current stack map. Other slots hold guest scalar data outside this heap.
    pub fn new(slots: usize, reference_slots: impl IntoIterator<Item = usize>) -> Result<Self> {
        let mut signature: Vec<_> = reference_slots.into_iter().collect();
        signature.sort_unstable();
        if signature.iter().any(|slot| *slot >= slots)
            || signature.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(Error::InvalidConfig("invalid guest stack map"));
        }
        Ok(Self { slots, signature })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn reference_slots(&self) -> &[usize] {
        &self.signature
    }

    fn validate_slot(&self, slot: usize) -> Result<()> {
        if self.signature.binary_search(&slot).is_err() {
            return Err(Error::Invariant(format!("frame slot {slot} is not a reference")));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrameInfo {
    pub id: FrameId,
    pub parent: Option<FrameId>,
    pub scope: ScopeId,
    pub layout: FrameLayout,
    pub live_slots: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotRoot {
    pub slot: usize,
    pub target: Handle,
    pub root: RootId,
}

struct Frame {
    info: FrameInfo,
    roots: BTreeMap<usize, RootId>,
}

impl Frame {
    fn record(&self) -> FrameInfo {
        let mut info = self.info.clone();
        info.live_slots = self.roots.len();
        info
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReturnedFrame {
    pub frame: FrameId,
    pub dropped: Vec<(usize, Handle)>,
    pub transferred: Option<SlotRoot>,
}

/// Host adapter for precise guest stack roots. The embedded runtime remains
/// usable directly for other roots, pins, write barriers, and observers.
/// Frame scopes are private leases coordinated through this adapter.
pub struct RootStack {
    runtime: Runtime,
    frames: Vec<Frame>,
    next_frame: u64,
}

impl RootStack {
    pub fn new(config: Config) -> Result<Self> {
        Ok(Self {
            runtime: Runtime::new(config)?,
            frames: Vec::new(),
            next_frame: 0,
        })
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Heap operations can be performed from the host. Closing frame scopes
    /// or changing their root tokens must go through the stack adapter.
    pub fn runtime_mut(&mut self) -> &mut Runtime {
        &mut self.runtime
    }

    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    pub fn top(&self) -> Option<FrameId> {
        self.frames.last().map(|frame| frame.info.id)
    }

    fn index(&self, id: FrameId) -> Result<usize> {
        self.frames.binary_search_by_key(&id, |frame| frame.info.id)
            .map_err(|_| Error::Invariant(format!("guest frame {id} is no longer active")))
    }

    pub fn frames(&self) -> impl DoubleEndedIterator<Item = FrameInfo> + '_ {
        self.frames.iter().map(Frame::record)
    }

    pub fn roots_for(&self, id: FrameId) -> Result<Vec<SlotRoot>> {
        let frame = &self.frames[self.index(id)?];
        frame.roots.iter().map(|(&slot, &root)| {
            let target = self.runtime.root(root)?.target;
            Ok(SlotRoot { slot, target, root })
        }).collect()
    }

    pub fn push(&mut self, layout: FrameLayout) -> Result<FrameId> {
        let next = self.next_frame.checked_add(1).ok_or(Error::IdExhausted("guest frame"))?;
        let id = FrameId(next);
        let parent = self.frames.last();
        let scope = self.runtime.open_scope(parent.map(|frame| frame.info.scope))?;
        let info = FrameInfo {
            id,
            parent: parent.map(|frame| frame.info.id),
            scope,
            layout,
            live_slots: 0,
        };
        self.next_frame = next;
        self.frames.push(Frame { info, roots: BTreeMap::new() });
        Ok(id)
    }

    pub fn read(&self, id: FrameId, slot: usize) -> Result<Option<Handle>> {
        let frame = &self.frames[self.index(id)?];
        frame.info.layout.validate_slot(slot)?;
        frame.roots.get(&slot).map(|&root| self.runtime.root(root).map(|item| item.target)).transpose()
    }

    pub fn write(&mut self, id: FrameId, slot: usize, target: Option<Handle>) -> Result<Option<Handle>> {
        let index = self.index(id)?;
        let frame = &mut self.frames[index];
        frame.info.layout.validate_slot(slot)?;
        match (frame.roots.get(&slot).copied(), target) {
            (Some(root), Some(target)) => self.runtime.replace_root(root, target).map(Some),
            (Some(root), None) => {
                let previous = self.runtime.remove_root(root)?;
                frame.roots.remove(&slot);
                Ok(Some(previous))
            }
            (None, Some(target)) => {
                let root = self.runtime.add_root(target, Some(frame.info.scope))?;
                frame.roots.insert(slot, root);
                Ok(None)
            }
            (None, None) => Ok(None),
        }
    }

    /// Change the stack map at a safepoint. Surviving slots preserve root
    /// identity, slots no longer interpreted as references lose their lease.
    pub fn update_layout(&mut self, id: FrameId, next: FrameLayout) -> Result<Vec<SlotRoot>> {
        let index = self.index(id)?;
        let frame = &self.frames[index];
        let removed: Vec<_> = self.roots_for(id)?.into_iter()
            .filter(|entry| next.validate_slot(entry.slot).is_err()).collect();
        self.runtime.revision().checked_add(removed.len() as u64)
            .ok_or(Error::IdExhausted("revision"))?;
        // Verify every root belongs to the frame before replacing the stack map.
        for &root in frame.roots.values() {
            let entry = self.runtime.root(root)?;
            if entry.scope != Some(frame.info.scope) {
                return Err(Error::Invariant(format!("guest frame {id} has detached root {root}")));
            }
        }
        let frame = &mut self.frames[index];
        for entry in &removed {
            self.runtime.remove_root(entry.root)?;
            frame.roots.remove(&entry.slot);
        }
        frame.info.layout = next;
        Ok(removed)
    }

    pub fn pop(&mut self, id: FrameId) -> Result<ReturnedFrame> {
        self.pop_inner(id, None)
    }

    /// Move the return value into an empty slot of the immediate caller
    /// before closing the callee. No safepoint sees an unrooted return value.
    pub fn pop_into(&mut self, id: FrameId, source: usize, destination: usize) -> Result<ReturnedFrame> {
        self.pop_inner(id, Some((source, destination)))
    }

    fn pop_inner(&mut self, id: FrameId, transfer: Option<(usize, usize)>) -> Result<ReturnedFrame> {
        if self.top() != Some(id) {
            return Err(Error::Invariant(format!("guest frame {id} is not at the top")));
        }
        let index = self.frames.len() - 1;
        let observed = self.roots_for(id)?;
        let frame_scope = self.frames[index].info.scope;
        let scope = self.runtime.scope(frame_scope)?;
        if scope.direct_children != 0 || scope.direct_roots != observed.len() {
            return Err(Error::Invariant(format!("guest frame {id} scope has external occupants")));
        }
        let roots = self.runtime.root_entries();
        let members: BTreeSet<_> = roots.filter(|entry| entry.scope == Some(frame_scope))
            .map(|entry| entry.id).collect();
        if observed.iter().any(|entry| !members.contains(&entry.root)) {
            return Err(Error::Invariant(format!("guest frame {id} has detached roots")));
        }
        self.runtime.revision().checked_add(if transfer.is_some() { 2 } else { 1 })
            .ok_or(Error::IdExhausted("revision"))?;

        let transferred = if let Some((source, destination)) = transfer {
            let Some(parent_index) = index.checked_sub(1) else {
                return Err(Error::Invariant(format!("guest frame {id} has no caller")));
            };
            let caller = &mut self.frames[parent_index];
            caller.info.layout.validate_slot(destination)?;
            if caller.roots.contains_key(&destination) {
                return Err(Error::Invariant(format!("return destination {destination} already holds a root")));
            }
            let entry = observed.iter().find(|entry| entry.slot == source).copied()
                .ok_or_else(|| Error::Invariant(format!("return source {source} has no root")))?;
            self.runtime.transfer_root(entry.root, Some(caller.info.scope))?;
            caller.roots.insert(destination, entry.root);
            Some(SlotRoot { slot: destination, ..entry })
        } else {
            None
        };
        self.runtime.close_scope(frame_scope)?;
        self.frames.pop();
        let dropped = observed.into_iter().filter(|entry| transferred.is_none_or(|kept| kept.root != entry.root))
            .map(|entry| (entry.slot, entry.target)).collect();
        Ok(ReturnedFrame { frame: id, dropped, transferred })
    }

    pub fn collect(&mut self, options: CollectionOptions) -> Result<CollectionReport> {
        self.verify()?;
        self.runtime.collect(options)
    }

    pub fn snapshot(&self) -> Snapshot {
        self.runtime.snapshot()
    }

    pub fn verify(&self) -> Result<()> {
        let mut parent = None;
        for frame in &self.frames {
            let scope = self.runtime.scope(frame.info.scope)?;
            if scope.parent != parent || scope.direct_roots != frame.roots.len() {
                return Err(Error::Invariant(format!("guest frame {} has an invalid scope", frame.info.id)));
            }
            for (&slot, &root) in &frame.roots {
                frame.info.layout.validate_slot(slot)?;
                if self.runtime.root(root)?.scope != Some(frame.info.scope) {
                    return Err(Error::Invariant(format!("guest frame {} root {root} escaped its scope", frame.info.id)));
                }
            }
            parent = Some(frame.info.scope);
        }
        self.runtime.verify()
    }
}

