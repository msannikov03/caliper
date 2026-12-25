//! The side the arm and the cameras talk to: it never makes them wait.
//!
//! A [`ArmTap`] or [`CameraTap`] stamps what it is given and puts it in a
//! queue of fixed length. When the queue is full (the disk has stopped, say)
//! the event is dropped and counted: that spoils the take, not the arm. The
//! taps also note when each source last spoke, which is what [`Health`] is
//! made from, so a slow disk cannot make a good camera look dead.

use crate::align::{Goal, Limits, Reading, SECOND, Stamp};
use crate::recorder::Order;
use serde::Serialize;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

/// Events that can wait for the disk: a few seconds of an arm and its cameras.
pub(crate) const QUEUE: usize = 1024;

/// One of the recorder's inputs, or an order to it, in the order they came.
pub(crate) enum Message {
    Reading(Reading),
    Goal(Goal),
    /// Who asks for the goals from here on.
    Driver(Value),
    /// The arm was switched off.
    Released,
    /// Something happened to the arm that no demonstration should have in it.
    Spoiled(String),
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
pub(crate) struct Line {
    epoch: Instant,
    queue: SyncSender<Message>,
    /// The arm, then the cameras.
    pulses: Vec<Pulse>,
    /// The goal the arm holds now. Apart from the queue, which may drop one:
    /// a take must never begin with a goal the arm no longer has.
    held: Mutex<Held>,
    /// The recorder is closing. Not an order: those can fail to get through.
    ending: AtomicBool,
}

/// What a take begins with.
#[derive(Clone, Default)]
pub(crate) struct Held {
    /// The goal the arm holds.
    pub(crate) goal: Option<Goal>,
    /// Who asks for the arm's goals; null: nobody said.
    pub(crate) driver: Value,
}

impl Line {
    pub(crate) fn new(cameras: usize) -> (Arc<Self>, Receiver<Message>) {
        let (queue, out) = sync_channel(QUEUE);
        let line = Self {
            epoch: Instant::now(),
            queue,
            pulses: (0..=cameras).map(|_| Pulse::default()).collect(),
            held: Mutex::default(),
            ending: AtomicBool::new(false),
        };
        (Arc::new(line), out)
    }

    pub(crate) fn stamp(&self, t: Instant) -> Stamp {
        t.saturating_duration_since(self.epoch).as_nanos() as Stamp
    }

    pub(crate) fn now(&self) -> Stamp {
        self.stamp(Instant::now())
    }

    fn tell(&self, source: usize, message: Message) {
        let pulse = &self.pulses[source];
        // when it arrived, not when it was taken: a camera that is always late
        // is not silent (0 means never)
        pulse.last.fetch_max(self.now().max(1), Relaxed);
        pulse.count.fetch_add(1, Relaxed);
        self.push(source, message);
    }

    fn push(&self, source: usize, message: Message) {
        if self.queue.try_send(message).is_err() {
            self.pulses[source].lost.fetch_add(1, Relaxed);
        }
    }

    fn holding(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The arm holds a goal.
    pub(crate) fn commanded(&self) -> bool {
        self.holding().goal.is_some()
    }

    /// The arm has a new goal, or none.
    fn hold(&self, goal: Option<Goal>) {
        // together, so that every goal is either the one a take begins with or
        // in the queue behind its beginning
        let mut held = self.holding();
        held.goal.clone_from(&goal);
        self.push(0, goal.map_or(Message::Released, Message::Goal));
    }

    /// `who` asks for the goals from here on.
    fn driver(&self, who: &Value) {
        let mut held = self.holding();
        if held.driver != *who {
            held.driver.clone_from(who);
            self.push(0, Message::Driver(who.clone()));
        }
    }

    /// Give an order. It waits its turn in the queue, but not for ever. A
    /// take begins at the moment its order goes in: see [`Beginning`].
    pub(crate) fn order(&self, mut order: Order) -> bool {
        for _ in 0..200 {
            let held = self.holding();
            if let Order::Start(_, beginning) = &mut order {
                *beginning = Beginning {
                    at: self.now(),
                    held: held.clone(),
                    lost: self.lost(),
                };
            }
            match self.queue.try_send(Message::Order(order)) {
                Ok(()) => return true,
                Err(TrySendError::Full(Message::Order(back))) => order = back,
                Err(_) => return false,
            }
            drop(held);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    }

    /// Tell the logger to finish, however full the queue is.
    pub(crate) fn end(&self) {
        self.ending.store(true, Relaxed);
    }

    pub(crate) fn is_ending(&self) -> bool {
        self.ending.load(Relaxed)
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

/// How things were when a take began.
#[derive(Default)]
pub(crate) struct Beginning {
    pub(crate) at: Stamp,
    pub(crate) held: Held,
    /// Events lost before, per source: no loss of this take's.
    pub(crate) lost: Vec<u64>,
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
    pub(crate) fn health(
        &mut self,
        line: &Line,
        cameras: &[(String, u32)],
        limits: &Limits,
    ) -> Health {
        Health {
            sources: self.stock(line.now(), &line.pulse(), cameras, limits),
            commanded: line.commanded(),
        }
    }

    /// `pulse`, per source: when it was last heard of (0: never), and how often
    /// so far.
    fn stock(
        &mut self,
        now: Stamp,
        pulse: &[(Stamp, u64)],
        cameras: &[(String, u32)],
        limits: &Limits,
    ) -> Vec<SourceHealth> {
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
        names
            .zip(pulse)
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
            .collect()
    }
}

/// Where the arm's own thread reports. Every call returns at once, whatever
/// the disk is doing.
#[derive(Clone)]
pub struct ArmTap(pub(crate) Arc<Line>);

impl ArmTap {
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
        self.0.hold(Some(goal));
    }

    /// `who` asks for every goal from the next one on: a person at a leader, a
    /// policy, whoever the caller can tell apart. Only a change costs anything.
    /// It ends up in [`crate::drivers`].
    pub fn driver(&self, who: &Value) {
        self.0.driver(who);
    }

    /// The arm was switched off (or gave up): it holds no goal any more.
    pub fn released(&self) {
        self.0.hold(None);
    }

    /// Something happened to the arm that no demonstration should have in it (a
    /// Stop, a joint that hit something): the take is bad, for this reason.
    pub fn spoil(&self, what: &str) {
        self.0.push(0, Message::Spoiled(what.into()));
    }
}

/// Where one camera's thread reports.
#[derive(Clone)]
pub struct CameraTap {
    pub(crate) line: Arc<Line>,
    pub(crate) cam: usize,
}

impl CameraTap {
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
    use crate::take::TakeWriter;
    use std::time::Duration;

    #[test]
    fn a_full_queue_drops_and_counts_and_never_waits() {
        let (line, out) = Line::new(1);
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
        assert!(line.order(Order::Stop { at: 0 }));
        drop(out);
        assert!(!line.order(Order::Stop { at: 0 }));
    }

    #[test]
    fn a_take_begins_with_the_goal_the_arm_has_though_the_queue_lost_it() {
        let (line, out) = Line::new(0);
        let arm = ArmTap(line.clone());
        let t = Instant::now();
        let writer = |name: &str| {
            let dir = crate::tests::folder(name).join("take-0001");
            Box::new(TakeWriter::create(dir, crate::take::tests::info()).unwrap())
        };
        let begin = |w| {
            assert!(line.order(Order::Start(w, Beginning::default())));
            let last = out.try_iter().last();
            let Some(Message::Order(Order::Start(_, b))) = last else {
                panic!("no beginning");
            };
            b
        };
        arm.goal(t, &[1.0], &[1.0]);
        for _ in 0..QUEUE {
            arm.reading(t, t, &[0.0]);
        }
        arm.goal(t, &[2.0], &[2.0]);
        assert_eq!(line.lost(), [2], "the last reading, and the goal");
        out.try_iter().for_each(drop);
        let b = begin(writer("begin-goal"));
        assert_eq!(b.held.goal.unwrap().action, [2.0]);
        assert_eq!(b.lost, [2], "what was lost before is not the take's loss");
        for _ in 0..QUEUE {
            arm.reading(t, t, &[0.0]);
        }
        arm.released();
        assert!(!line.commanded());
        out.try_iter().for_each(drop);
        assert_eq!(begin(writer("begin-limp")).held.goal, None);
    }

    #[test]
    fn health_names_the_silent_source_and_gives_the_rates() {
        const MS: Stamp = 1_000_000;
        let cameras = [("front".to_string(), 30), ("wrist".to_string(), 30)];
        let limits = Limits::default();
        let mut rates = Rates::new();
        let mut last = Vec::new();
        // the arm every 10 ms, one camera every 30; the rate is that of the last
        // second, not of the pause before it
        for k in 0..300 {
            let (now, count) = (9 * SECOND + k * 10 * MS, k + 1);
            let front = (9 * SECOND + k / 3 * 30 * MS, k / 3 + 1);
            let pulse = [(now, count), front, (0, 0)];
            last = rates.stock(now + MS, &pulse, &cameras, &limits);
        }
        let silent = |s: &[SourceHealth]| {
            let names = s.iter().filter(|s| !s.ok).map(|s| s.name.clone());
            names.collect::<Vec<_>>()
        };
        assert_eq!(silent(&last), ["wrist"]);
        assert_eq!((last[0].age_ms, last[2].age_ms), (Some(1.0), None));
        let (arm, front) = (last[0].rate, last[1].rate);
        assert!(
            (arm - 100.0).abs() < 1.5 && (front - 33.3).abs() < 1.5,
            "{arm} {front}"
        );
        assert!(rates.seen.len() < 110, "{}", rates.seen.len());
        // nothing new for longer than each may be silent
        let pulse = [(12 * SECOND, 300), (12 * SECOND, 100), (0, 0)];
        let late = rates.stock(12 * SECOND + 60 * MS, &pulse, &cameras, &limits);
        assert_eq!(silent(&late), ["arm", "wrist"]);
        let late = rates.stock(12 * SECOND + 100 * MS, &pulse, &cameras, &limits);
        assert_eq!(silent(&late).len(), 3);
    }

    #[test]
    fn what_is_heard_counts_for_the_source_that_said_it() {
        let (line, _out) = Line::new(2);
        let camera = CameraTap {
            line: line.clone(),
            cam: 1,
        };
        let t = Instant::now();
        ArmTap(line.clone()).reading(t, t, &[0.0]);
        camera.picture(t, 0, Arc::from([0u8]));
        camera.picture(t, 1, Arc::from([0u8]));
        let heard: Vec<u64> = line.pulse().iter().map(|p| p.1).collect();
        assert_eq!(heard, [1, 0, 2]);
    }
}
