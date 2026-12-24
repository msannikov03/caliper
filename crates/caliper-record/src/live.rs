//! The side the arm and the cameras talk to: it never makes them wait.
//!
//! A [`ArmTap`] or [`CameraTap`] stamps what it is given and puts it in a
//! queue of fixed length. When the queue is full (the disk has stopped, say)
//! the event is dropped and counted: that spoils the take, not the arm. The
//! taps also note when each source last spoke, which is what [`Health`] is
//! made from, so a slow disk cannot make a good camera look dead.

use crate::align::{Goal, Limits, Reading, SECOND, Stamp};
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::time::Instant;

/// Events that can wait for the disk: a few seconds of an arm and its cameras.
const QUEUE: usize = 1024;

/// One of the recorder's inputs, or an order to it, in the order they came.
pub(crate) enum Message<Order> {
    Reading(Reading),
    Goal(Goal),
    /// The arm was switched off: it holds no goal any more.
    Released,
    Picture {
        cam: usize,
        taken: Stamp,
        seq: u64,
        jpeg: Arc<[u8]>,
    },
    Order(Order),
}

/// What is known of one source without asking the disk.
#[derive(Default)]
struct Pulse {
    /// When it last spoke; 0 for never.
    last: AtomicU64,
    /// How often it has.
    count: AtomicU64,
    /// Events dropped because the queue was full.
    lost: AtomicU64,
}

/// The queue's sending end, shared by all taps.
pub(crate) struct Line<Order> {
    epoch: Instant,
    queue: SyncSender<Message<Order>>,
    /// The arm, then the cameras.
    pulses: Vec<Pulse>,
}

impl<Order> Line<Order> {
    pub(crate) fn new(cameras: usize) -> (Arc<Self>, Receiver<Message<Order>>) {
        let (queue, out) = sync_channel(QUEUE);
        let line = Self {
            epoch: Instant::now(),
            queue,
            pulses: (0..=cameras).map(|_| Pulse::default()).collect(),
        };
        (Arc::new(line), out)
    }

    pub(crate) fn stamp(&self, t: Instant) -> Stamp {
        t.saturating_duration_since(self.epoch).as_nanos() as Stamp
    }

    pub(crate) fn now(&self) -> Stamp {
        self.stamp(Instant::now())
    }

    fn tell(&self, source: usize, message: Message<Order>) {
        let pulse = &self.pulses[source];
        // when it arrived, not when it was taken: a camera that is always late
        // is not silent (0 means never)
        pulse.last.fetch_max(self.now().max(1), Relaxed);
        pulse.count.fetch_add(1, Relaxed);
        self.push(source, message);
    }

    fn push(&self, source: usize, message: Message<Order>) {
        if self.queue.try_send(message).is_err() {
            self.pulses[source].lost.fetch_add(1, Relaxed);
        }
    }

    /// Give an order. It waits its turn in the queue, but not for ever.
    pub(crate) fn order(&self, order: Order) -> bool {
        let mut message = Message::Order(order);
        for _ in 0..200 {
            match self.queue.try_send(message) {
                Ok(()) => return true,
                Err(TrySendError::Disconnected(_)) => return false,
                Err(TrySendError::Full(back)) => {
                    message = back;
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        }
        false
    }

    /// Events lost so far, per source.
    pub(crate) fn lost(&self) -> Vec<u64> {
        self.pulses.iter().map(|p| p.lost.load(Relaxed)).collect()
    }

    /// Per source: when it last spoke (0: never) and how often it has.
    pub(crate) fn pulse(&self) -> Vec<(Stamp, u64)> {
        self.pulses
            .iter()
            .map(|p| (p.last.load(Relaxed), p.count.load(Relaxed)))
            .collect()
    }
}

/// How one source is doing right now.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SourceHealth {
    /// `arm`, or the camera's name.
    pub name: String,
    /// Milliseconds since it last spoke; `None`: it never has.
    pub age_ms: Option<f64>,
    /// How often it spoke per second, lately.
    pub rate: f64,
    /// It is within its limit: a row made now would be good.
    pub ok: bool,
}

/// How everything is doing right now.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Health {
    pub sources: Vec<SourceHealth>,
    /// The arm holds a goal. Without one there is no action to record.
    pub commanded: bool,
}

impl Health {
    /// The sources that would spoil a take, by name.
    pub fn silent(&self) -> impl Iterator<Item = &str> {
        self.sources.iter().filter(|s| !s.ok).map(|s| &*s.name)
    }
}

/// Counts of about a second ago, for the rates.
pub(crate) struct Rates {
    seen: Vec<(Stamp, Vec<u64>)>,
}

impl Rates {
    pub(crate) fn new() -> Self {
        Self { seen: Vec::new() }
    }

    /// Take stock; call it several times a second.
    pub(crate) fn health<Order>(
        &mut self,
        line: &Line<Order>,
        cameras: &[(String, u32)],
        limits: &Limits,
    ) -> Health {
        let now = line.now();
        let pulse = line.pulse();
        self.seen.push((now, pulse.iter().map(|p| p.1).collect()));
        // the newest that is a second old, and all after it
        let old = self
            .seen
            .iter()
            .rposition(|(t, _)| now.saturating_sub(*t) >= SECOND)
            .unwrap_or(0);
        self.seen.drain(..old);
        let (then, before) = &self.seen[0];
        let seconds = now.saturating_sub(*then) as f64 / SECOND as f64;
        let names = std::iter::once("arm").chain(cameras.iter().map(|c| c.0.as_str()));
        let sources = names
            .zip(&pulse)
            .enumerate()
            .map(|(i, (name, &(last, count)))| {
                let age = (last > 0).then(|| now.saturating_sub(last));
                let limit = match i.checked_sub(1) {
                    None => limits.reading as f64,
                    Some(c) => {
                        limits.picture_periods * SECOND as f64 / f64::from(cameras[c].1.max(1))
                    }
                };
                SourceHealth {
                    name: name.into(),
                    age_ms: age.map(|a| a as f64 / 1e6),
                    rate: if seconds > 0.0 {
                        (count - before[i]) as f64 / seconds
                    } else {
                        0.0
                    },
                    ok: age.is_some_and(|a| a as f64 <= limit),
                }
            })
            .collect();
        Health {
            sources,
            commanded: false,
        }
    }
}

/// Where the arm's own thread reports. Every call returns at once, whatever
/// the disk is doing.
pub struct ArmTap<Order = crate::recorder::Order>(pub(crate) Arc<Line<Order>>);

impl<Order> Clone for ArmTap<Order> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<Order> ArmTap<Order> {
    /// The bus was asked at `asked` and had answered at `got`. `state` is in
    /// the dataset's units and joint order.
    pub fn reading(&self, asked: Instant, got: Instant, state: &[f32]) {
        let (asked, got) = (self.0.stamp(asked), self.0.stamp(got));
        let state = state.to_vec();
        self.0
            .tell(0, Message::Reading(Reading { asked, got, state }));
    }

    /// The arm was sent `action` at `sent`: what the servos were given, after
    /// every limit and their own rounding. `requested` is what was asked for.
    /// Also call it for the goal an arm holds from the moment it is enabled.
    pub fn goal(&self, sent: Instant, action: &[f32], requested: &[f32]) {
        let goal = Goal {
            sent: self.0.stamp(sent),
            action: action.to_vec(),
            requested: requested.to_vec(),
        };
        self.0.push(0, Message::Goal(goal));
    }

    /// The arm was switched off (or gave up): it holds no goal any more.
    pub fn released(&self) {
        self.0.push(0, Message::Released);
    }
}

/// Where one camera's thread reports.
pub struct CameraTap<Order = crate::recorder::Order> {
    pub(crate) line: Arc<Line<Order>>,
    pub(crate) cam: usize,
}

impl<Order> Clone for CameraTap<Order> {
    fn clone(&self) -> Self {
        Self {
            line: self.line.clone(),
            cam: self.cam,
        }
    }
}

impl<Order> CameraTap<Order> {
    /// A picture taken at `taken` (when the driver had it, not when it was
    /// read), as a whole JPEG; `seq` is the camera's own counter.
    pub fn picture(&self, taken: Instant, seq: u64, jpeg: Arc<[u8]>) {
        let taken = self.line.stamp(taken);
        let cam = self.cam;
        self.line.tell(
            cam + 1,
            Message::Picture {
                cam,
                taken,
                seq,
                jpeg,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_full_queue_drops_and_counts_and_never_waits() {
        let (line, out) = Line::<()>::new(1);
        let (arm, cam) = (
            ArmTap(line.clone()),
            CameraTap {
                line: line.clone(),
                cam: 0,
            },
        );
        let t = Instant::now();
        for k in 0..QUEUE as u64 + 50 {
            arm.reading(t, t, &[0.0]);
            if k < 20 {
                cam.picture(t, k, Arc::from([0u8]));
            }
        }
        assert!(t.elapsed() < Duration::from_secs(1));
        assert_eq!(line.lost(), [70, 0]);
        // it spoke all the same: its health is its own, not the disk's
        assert_eq!(line.pulse()[0].1, QUEUE as u64 + 50);
        assert_eq!(out.try_iter().count(), QUEUE);
        assert!(line.order(()));
        drop(out);
        assert!(!line.order(()));
    }

    #[test]
    fn health_names_the_silent_source_and_gives_the_rates() {
        let (line, _out) = Line::<()>::new(2);
        let (arm, front) = (
            ArmTap(line.clone()),
            CameraTap {
                line: line.clone(),
                cam: 0,
            },
        );
        let cameras = [("front".to_string(), 30), ("wrist".to_string(), 30)];
        let mut rates = Rates::new();
        let limits = Limits::default();
        let mut health = Health::default();
        for k in 0..60 {
            let t = Instant::now();
            arm.reading(t, t, &[0.0]);
            if k % 3 == 0 {
                front.picture(t, k, Arc::from([0u8]));
            }
            std::thread::sleep(Duration::from_millis(5));
            health = rates.health(&line, &cameras, &limits);
        }
        assert_eq!(health.silent().collect::<Vec<_>>(), ["wrist"]);
        assert_eq!(health.sources[2].age_ms, None);
        // a sleeping thread oversleeps: only the ratio is sure
        let (a, f) = (health.sources[0].rate, health.sources[1].rate);
        assert!(
            a > 50.0 && a <= 205.0 && (a / f - 3.0).abs() < 0.5,
            "{a} {f}"
        );
        std::thread::sleep(Duration::from_millis(100));
        let health = rates.health(&line, &cameras, &limits);
        assert_eq!(health.silent().count(), 3);
    }
}
