use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use crate::{Error, Result, Runtime, WeakEvent};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Subscriber(u64);

impl Subscriber {
    pub fn value(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Delivery {
    pub sequence: u64,
    pub event: WeakEvent,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StartAt {
    OldestAvailable,
    FutureOnly,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gap {
    pub first_missing: u64,
    pub last_missing: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Page {
    pub events: Vec<Delivery>,
    pub gap: Option<Gap>,
    pub latest_available: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubscriberState {
    pub subscriber: Subscriber,
    pub acknowledged_through: u64,
    pub delivered_through: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FeedError {
    UnknownSubscriber(Subscriber),
    OutOfOrder { through: u64, prior: u64 },
    Undelivered { through: u64, delivered: u64 },
}

impl fmt::Display for FeedError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSubscriber(id) => write!(out, "unknown weak subscriber {}", id.value()),
            Self::OutOfOrder { through, prior } => {
                write!(out, "acknowledgement {through} is older than {prior}")
            }
            Self::Undelivered { through, delivered } => {
                write!(out, "acknowledgement {through} exceeds delivery {delivered}")
            }
        }
    }
}

impl std::error::Error for FeedError {}

/// An optional bounded fan-out buffer for the host. Collectors publish to the
/// runtime's standard weak queue; the host transfers events into one feed per
/// heap. Readers acknowledge pages independently and receive evidence when
/// bounded history has evicted an unread sequence range.
pub struct WeakFeed {
    heap_id: Option<u64>,
    capacity: usize,
    last: u64,
    next_subscriber: u64,
    deliveries: VecDeque<Delivery>,
    subscribers: BTreeMap<Subscriber, SubscriberState>,
}

impl WeakFeed {
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::InvalidConfig("weak feed capacity must be positive"));
        }
        Ok(Self {
            heap_id: None,
            capacity,
            last: 0,
            next_subscriber: 0,
            deliveries: VecDeque::new(),
            subscribers: BTreeMap::new(),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn bounds(&self) -> Option<(u64, u64)> {
        Some((self.deliveries.front()?.sequence, self.deliveries.back()?.sequence))
    }

    pub fn set_capacity(&mut self, capacity: usize) -> Result<()> {
        if capacity == 0 {
            return Err(Error::InvalidConfig("weak feed capacity must be positive"));
        }
        self.capacity = capacity;
        self.trim_to_capacity();
        Ok(())
    }

    pub fn subscribe(&mut self, start: StartAt) -> Result<Subscriber> {
        let next = self.next_subscriber.checked_add(1).ok_or(Error::IdExhausted("weak subscriber"))?;
        let id = Subscriber(next);
        let acknowledged = match start {
            StartAt::OldestAvailable => self.bounds().map_or(self.last, |(oldest, _)| oldest - 1),
            StartAt::FutureOnly => self.last,
        };
        self.subscribers.insert(id, SubscriberState {
            subscriber: id,
            acknowledged_through: acknowledged,
            delivered_through: acknowledged,
        });
        self.next_subscriber = next;
        Ok(id)
    }

    pub fn cancel(&mut self, id: Subscriber) -> Option<SubscriberState> {
        self.subscribers.remove(&id)
    }

    pub fn subscribers(&self) -> impl Iterator<Item = SubscriberState> + '_ {
        self.subscribers.values().copied()
    }

    pub fn pump(&mut self, runtime: &mut Runtime, limit: usize) -> Result<usize> {
        if self.heap_id.is_some_and(|heap_id| heap_id != runtime.id) {
            return Err(Error::Invariant(
                "weak feed is attached to a different runtime".into(),
            ));
        }
        let count = runtime.pending_weak_events().take(limit).count();
        let count_u64 = u64::try_from(count).map_err(|_| Error::IdExhausted("weak delivery"))?;
        self.last.checked_add(count_u64).ok_or(Error::IdExhausted("weak delivery"))?;
        let events = runtime.drain_weak_events(count)?;
        if !events.is_empty() {
            self.heap_id = Some(runtime.id);
        }
        for event in events {
            self.last += 1;
            self.deliveries.push_back(Delivery { sequence: self.last, event });
            self.trim_to_capacity();
        }
        Ok(count)
    }

    fn trim_to_capacity(&mut self) {
        while self.deliveries.len() > self.capacity {
            self.deliveries.pop_front();
        }
    }

    pub fn read(&mut self, id: Subscriber, limit: usize) -> std::result::Result<Page, FeedError> {
        let state = self.subscribers.get_mut(&id).ok_or(FeedError::UnknownSubscriber(id))?;
        let first = state.acknowledged_through.checked_add(1);
        let oldest = self.deliveries.front().map(|item| item.sequence);
        // A feed can be empty immediately after acknowledged history is pruned.
        // A newly attached reader starts at last in that case.
        let last_missing = oldest.map_or(self.last, |oldest| oldest - 1);
        let gap = first.filter(|&first| first <= last_missing).map(|first| Gap {
            first_missing: first,
            last_missing,
        });
        if let Some(gap) = gap {
            state.delivered_through = state.delivered_through.max(gap.last_missing);
        }
        let offset = match (first, oldest) {
            (Some(first), Some(oldest)) => first.saturating_sub(oldest) as usize,
            _ => self.deliveries.len(),
        };
        let events: Vec<_> = self.deliveries.iter().skip(offset).take(limit).copied().collect();
        if let Some(delivery) = events.last() {
            state.delivered_through = state.delivered_through.max(delivery.sequence);
        }
        Ok(Page {
            events,
            gap,
            latest_available: self.deliveries.back().map(|item| item.sequence),
        })
    }

    pub fn acknowledge(
        &mut self,
        id: Subscriber,
        through: u64,
    ) -> std::result::Result<(), FeedError> {
        let state = self.subscribers.get_mut(&id).ok_or(FeedError::UnknownSubscriber(id))?;
        if through < state.acknowledged_through {
            return Err(FeedError::OutOfOrder { through, prior: state.acknowledged_through });
        }
        if through > state.delivered_through {
            return Err(FeedError::Undelivered { through, delivered: state.delivered_through });
        }
        state.acknowledged_through = through;
        Ok(())
    }

    /// Evict entries already acknowledged by all active subscribers.
    /// With no subscribers, keep history for an eventual attachment.
    pub fn prune_acknowledged(&mut self) -> usize {
        let Some(through) = self.subscribers.values().map(|state| state.acknowledged_through).min() else {
            return 0;
        };
        let count = self.deliveries.iter().take_while(|entry| entry.sequence <= through).count();
        self.deliveries.drain(..count);
        count
    }
}

