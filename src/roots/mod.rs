pub mod stack;

use std::{collections::{BTreeMap, BTreeSet}, fmt};

use crate::{Error, Handle, Location, Result, Runtime};

macro_rules! root_id {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(u64);

        impl $name {
            pub fn value(self) -> u64 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, out)
            }
        }
    };
}

root_id!(RootId);
root_id!(ScopeId);
root_id!(PinId);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RootInfo {
    pub id: RootId,
    pub target: Handle,
    pub scope: Option<ScopeId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScopeInfo {
    pub id: ScopeId,
    pub parent: Option<ScopeId>,
    pub direct_roots: usize,
    pub direct_children: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PinInfo {
    pub id: PinId,
    pub target: Handle,
    pub location: Location,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ClosedScope {
    pub scopes: Vec<ScopeId>,
    pub roots: Vec<RootId>,
}

#[derive(Default)]
struct Scope {
    parent: Option<ScopeId>,
    members: BTreeSet<RootId>,
    children: BTreeSet<ScopeId>,
}

#[derive(Default)]
pub(crate) struct RootTable {
    roots: BTreeMap<RootId, RootInfo>,
    scopes: BTreeMap<ScopeId, Scope>,
    pins: BTreeMap<PinId, PinInfo>,
    next_root: u64,
    next_scope: u64,
    next_pin: u64,
}

fn next_counter(counter: &mut u64, name: &'static str) -> Result<u64> {
    *counter = counter.checked_add(1).ok_or(Error::IdExhausted(name))?;
    Ok(*counter)
}

impl RootTable {
    fn validate_scope(&self, scope: Option<ScopeId>) -> Result<()> {
        if let Some(id) = scope {
            if !self.scopes.contains_key(&id) {
                return Err(Error::UnknownScope(id));
            }
        }
        Ok(())
    }

    fn open(&mut self, parent: Option<ScopeId>) -> Result<ScopeId> {
        self.validate_scope(parent)?;
        let id = ScopeId(next_counter(&mut self.next_scope, "scope")?);
        self.scopes.insert(id, Scope { parent, ..Scope::default() });
        if let Some(parent) = parent {
            self.scopes.get_mut(&parent).unwrap().children.insert(id);
        }
        Ok(id)
    }

    fn close(&mut self, id: ScopeId) -> Result<ClosedScope> {
        let parent = self.scopes.get(&id).ok_or(Error::UnknownScope(id))?.parent;
        if let Some(parent) = parent {
            self.scopes.get_mut(&parent).unwrap().children.remove(&id);
        }

        let mut report = ClosedScope::default();
        let mut pending = vec![id];
        while let Some(current) = pending.pop() {
            let scope = self.scopes.remove(&current).unwrap();
            pending.extend(scope.children.into_iter().rev());
            report.scopes.push(current);
            for member in scope.members {
                self.roots.remove(&member);
                report.roots.push(member);
            }
        }
        Ok(report)
    }

    fn scope(&self, id: ScopeId) -> Result<ScopeInfo> {
        let scope = self.scopes.get(&id).ok_or(Error::UnknownScope(id))?;
        Ok(ScopeInfo {
            id,
            parent: scope.parent,
            direct_roots: scope.members.len(),
            direct_children: scope.children.len(),
        })
    }

    pub(crate) fn add(&mut self, target: Handle, scope: Option<ScopeId>) -> Result<RootId> {
        self.validate_scope(scope)?;
        let id = RootId(next_counter(&mut self.next_root, "root")?);
        if let Some(scope) = scope {
            self.scopes.get_mut(&scope).unwrap().members.insert(id);
        }
        self.roots.insert(id, RootInfo { id, target, scope });
        Ok(id)
    }

    fn root(&self, id: RootId) -> Result<RootInfo> {
        self.roots.get(&id).copied().ok_or(Error::UnknownRoot(id))
    }

    fn replace(&mut self, id: RootId, target: Handle) -> Result<Handle> {
        let root = self.roots.get_mut(&id).ok_or(Error::UnknownRoot(id))?;
        Ok(std::mem::replace(&mut root.target, target))
    }

    fn transfer(&mut self, id: RootId, scope: Option<ScopeId>) -> Result<Option<ScopeId>> {
        let root = self.root(id)?;
        self.validate_scope(scope)?;
        if root.scope == scope {
            return Ok(scope);
        }
        if let Some(previous) = root.scope {
            self.scopes.get_mut(&previous).unwrap().members.remove(&id);
        }
        if let Some(next) = scope {
            self.scopes.get_mut(&next).unwrap().members.insert(id);
        }
        self.roots.get_mut(&id).unwrap().scope = scope;
        Ok(root.scope)
    }

    fn remove(&mut self, id: RootId) -> Result<Handle> {
        let root = self.roots.remove(&id).ok_or(Error::UnknownRoot(id))?;
        if let Some(scope) = root.scope {
            self.scopes.get_mut(&scope).unwrap().members.remove(&id);
        }
        Ok(root.target)
    }

    fn pin(&mut self, target: Handle, location: Location) -> Result<PinId> {
        let id = PinId(next_counter(&mut self.next_pin, "pin")?);
        self.pins.insert(id, PinInfo { id, target, location });
        Ok(id)
    }

    fn pin_info(&self, id: PinId) -> Result<PinInfo> {
        self.pins.get(&id).copied().ok_or(Error::UnknownPin(id))
    }

    fn unpin(&mut self, id: PinId) -> Result<Handle> {
        self.pins.remove(&id).map(|pin| pin.target).ok_or(Error::UnknownPin(id))
    }

    pub fn roots(&self) -> impl Iterator<Item = RootInfo> + '_ {
        self.roots.values().copied()
    }

    pub fn pins(&self) -> impl Iterator<Item = PinInfo> + '_ {
        self.pins.values().copied()
    }

    pub fn scopes(&self) -> impl Iterator<Item = ScopeInfo> + '_ {
        self.scopes.iter().map(|(&id, scope)| ScopeInfo {
            id,
            parent: scope.parent,
            direct_roots: scope.members.len(),
            direct_children: scope.children.len(),
        })
    }

    pub fn strong_targets(&self) -> impl Iterator<Item = Handle> + '_ {
        self.roots().map(|root| root.target).chain(self.pins().map(|pin| pin.target))
    }

    pub fn fixed(&self) -> BTreeSet<Handle> {
        self.pins().map(|pin| pin.target).collect()
    }

    pub fn validate(&self) -> Result<()> {
        for root in self.roots() {
            if let Some(id) = root.scope {
                let scope = self.scopes.get(&id).ok_or(Error::UnknownScope(id))?;
                if !scope.members.contains(&root.id) {
                    return Err(Error::Invariant(format!("scope {id} omits root {}", root.id)));
                }
            }
        }
        for (&id, scope) in &self.scopes {
            for member in &scope.members {
                if self.root(*member)?.scope != Some(id) {
                    return Err(Error::Invariant(format!("scope {id} misowns root {member}")));
                }
            }
            for child in &scope.children {
                if self.scope(*child)?.parent != Some(id) {
                    return Err(Error::Invariant(format!("scope {id} misowns child {child}")));
                }
            }
            if let Some(parent) = scope.parent {
                if !self.scopes.get(&parent).ok_or(Error::UnknownScope(parent))?.children.contains(&id) {
                    return Err(Error::Invariant(format!("parent scope {parent} omits {id}")));
                }
            }
        }
        Ok(())
    }
}

impl Runtime {
    /// Barrier hook shared by every successful root table mutation. The
    /// incremental marker re-reads all strong targets on its next segment
    /// instead of trusting the seed it captured at cycle begin.
    fn note_root_change(&mut self) {
        if let Some(cycle) = self.incremental.as_mut() {
            cycle.note_root_change();
        }
    }

    pub fn open_scope(&mut self, parent: Option<ScopeId>) -> Result<ScopeId> {
        let revision = self.next_revision()?;
        let id = self.roots.open(parent)?;
        self.revision = revision;
        self.note_root_change();
        Ok(id)
    }

    pub fn close_scope(&mut self, scope: ScopeId) -> Result<ClosedScope> {
        let revision = self.next_revision()?;
        let closed = self.roots.close(scope)?;
        self.revision = revision;
        self.note_root_change();
        Ok(closed)
    }

    pub fn scope(&self, id: ScopeId) -> Result<ScopeInfo> {
        self.roots.scope(id)
    }

    pub fn scopes(&self) -> impl Iterator<Item = ScopeInfo> + '_ {
        self.roots.scopes()
    }

    pub fn add_root(&mut self, target: Handle, scope: Option<ScopeId>) -> Result<RootId> {
        self.arena.get(target)?;
        let revision = self.next_revision()?;
        let id = self.roots.add(target, scope)?;
        self.revision = revision;
        self.note_root_change();
        Ok(id)
    }

    pub fn root(&self, id: RootId) -> Result<RootInfo> {
        self.roots.root(id)
    }

    pub fn root_entries(&self) -> impl Iterator<Item = RootInfo> + '_ {
        self.roots.roots()
    }

    pub fn replace_root(&mut self, id: RootId, next: Handle) -> Result<Handle> {
        self.arena.get(next)?;
        let revision = self.next_revision()?;
        let previous = self.roots.replace(id, next)?;
        self.revision = revision;
        self.note_root_change();
        Ok(previous)
    }

    pub fn transfer_root(&mut self, id: RootId, scope: Option<ScopeId>) -> Result<Option<ScopeId>> {
        let revision = self.next_revision()?;
        let previous = self.roots.transfer(id, scope)?;
        self.revision = revision;
        self.note_root_change();
        Ok(previous)
    }

    pub fn remove_root(&mut self, id: RootId) -> Result<Handle> {
        let revision = self.next_revision()?;
        let target = self.roots.remove(id)?;
        self.revision = revision;
        self.note_root_change();
        Ok(target)
    }

    pub fn pin(&mut self, target: Handle) -> Result<PinId> {
        let location = self.arena.get(target)?.location;
        let revision = self.next_revision()?;
        let pin = self.roots.pin(target, location)?;
        self.revision = revision;
        self.note_root_change();
        Ok(pin)
    }

    pub fn pin_info(&self, pin: PinId) -> Result<PinInfo> {
        self.roots.pin_info(pin)
    }

    pub fn pin_entries(&self) -> impl Iterator<Item = PinInfo> + '_ {
        self.roots.pins()
    }

    pub fn unpin(&mut self, pin: PinId) -> Result<Handle> {
        let revision = self.next_revision()?;
        let target = self.roots.unpin(pin)?;
        self.revision = revision;
        self.note_root_change();
        Ok(target)
    }
}

