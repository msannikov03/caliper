//! A trained policy that drives the arm.
//!
//! Two threads share a [`Live`]. The arm's loop says each tick what it read
//! ([`PolicyFeed::saw`]) and, while Run is held, asks where the policy wants the arm now
//! ([`PolicyFeed::step`]): it never waits for the policy. The policy's thread looks (the
//! arm's last reading, each camera's newest picture), asks, turns the answer into this
//! arm's joint angles and clears its path, then hands it to the [`Player`].
//!
//! What the arm does with it is the session's: a policy's pose goes the way a leader's
//! does ([`crate::follow`]), through the soft limits, the speed, the grip and the latch.
//!
//! **The path is cleared before the arm goes along it**: the arm must not touch itself, nor
//! go further below the surface than the floor it was given ([`ArmRules`]). A chunk is cut
//! before the first pose that breaks a rule. The arm goes up to there, and waits for an
//! answer that leads elsewhere; the person holding Run sees why it stands. What is sent in
//! the end can be another pose (a gripper held back by a thing, a joint by its speed), so
//! each goal is looked at again as it goes out ([`PolicyFeed::may_go`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use caliper::hal::backends::feetech::NormMode;
use caliper::hal::So101Calibration;
use caliper_policy::fit;
use caliper_policy::host::{Chunk, Moment, Picture};
use caliper_policy::play::{farthest, Player, Rows, Speeds, NEAR};
use serde::Serialize;

use crate::hw_link::GRIPPER;
use crate::ArmRules;

/// An arm reading older than this is none.
const SILENT: Duration = Duration::from_millis(150);
/// The poses a path is checked at are at most this far apart, rad (1°).
const CHECK_STEP: f64 = std::f64::consts::PI / 180.0;
/// With nowhere to go, asked again after this.
const AGAIN: Duration = Duration::from_millis(200);
/// How often its thread looks whether there is something to do.
const IDLE: Duration = Duration::from_millis(3);
/// How often it looks whether the cameras are still there, while an answer is played.
const WATCH: Duration = Duration::from_millis(100);
/// The next is asked for by the slowest of this many answers.
const TAKES: usize = 5;
/// Past a soft limit by more than this, a joint counts as held back, rad (0.5°).
const HELD_BACK: f64 = 0.5 * std::f64::consts::PI / 180.0;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What answers for the policy: the process that runs it.
pub(crate) trait Brain: Send {
    fn ask(&mut self, moments: &[Moment], task: &str, stop: &AtomicBool) -> Result<Chunk, String>;

    /// What comes next has nothing to do with what was before.
    fn reset(&mut self) -> Result<(), String>;
}

/// A camera's newest picture, under the policy's own name for it.
pub(crate) type Look = Box<dyn Fn() -> Result<Picture, String> + Send + Sync>;

/// How a policy is run at this arm. Can be changed between two holds.
pub(crate) struct Terms {
    /// How its actions and its state say the body joints.
    pub(crate) body: NormMode,
    /// Actions a second.
    pub(crate) fps: f64,
    /// How many of a chunk's actions are played before it looks again.
    pub(crate) steps: usize,
    /// How many earlier moments it looks at with the present one, an action apart.
    pub(crate) back: usize,
    pub(crate) task: String,
    /// What a dataset recorded with it says of who drove.
    pub(crate) who: serde_json::Value,
    pub(crate) looks: Vec<Look>,
    /// Between what each joint was in training, in the units of `body`; may be empty.
    pub(crate) seen: Vec<(f64, f64)>,
    /// How far each joint was spread in training, as `seen`.
    pub(crate) spread: Vec<f64>,
    /// Where the arm may go.
    pub(crate) rules: ArmRules,
}

impl Terms {
    /// Whether each camera still gives pictures.
    fn sees(&self) -> Result<(), String> {
        self.looks.iter().try_for_each(|look| look().map(drop))
    }
}

/// The arm, as last read.
#[derive(Clone, Debug)]
pub(crate) struct Seen {
    pub(crate) at: Instant,
    pub(crate) raw: [i64; 6],
    pub(crate) cal: So101Calibration,
    /// Each joint's soft limits, rad.
    pub(crate) soft: Vec<(f64, f64)>,
    /// The last goal sent, or where it is: rad.
    pub(crate) goal: Vec<f64>,
}

impl Seen {
    fn clamp(&self, q: &[f64]) -> Vec<f64> {
        let within = |(q, &(lo, hi)): (&f64, &(f64, f64))| q.clamp(lo, hi);
        q.iter().zip(&self.soft).map(within).collect()
    }

    /// Where the arm is when the policy, which last wanted it at `at`, wants it at `q`. A
    /// gripper with a thing in it stays as open as the thing is (a greater angle).
    fn holding(&self, at: &[f64], q: &[f64]) -> Vec<f64> {
        let mut q = self.clamp(q);
        let (g, open) = (GRIPPER, self.goal[GRIPPER]);
        if open > at[g].max(self.soft[g].0) + NEAR {
            q[g] = q[g].max(open);
        }
        q
    }
}

/// What a hold came to.
#[derive(Serialize, Clone, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReportDto {
    /// s, from the first answer on.
    pub(crate) time: f64,
    /// Of it, with nothing to do because the next answer was late.
    pub(crate) waited: f64,
    /// Of it, because its way was not clear.
    pub(crate) blocked: f64,
    /// Of it, lost by going slower than the policy asked.
    pub(crate) slowed: f64,
    /// Answers played.
    pub(crate) answers: u32,
    /// How long the slowest of them took, s.
    pub(crate) slowest: f64,
    /// Time each joint was held back at its soft limit, s.
    pub(crate) held_back: [f64; 6],
    /// Time each joint was where it never was in training, s: not on the way to the start.
    pub(crate) outside: [f64; 6],
    /// It has run for a while, and the arm hardly moved against what it did in training.
    pub(crate) still: bool,
}

/// The policy at the arm, as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PolicyDto {
    /// Which hold of Run it is, or was, since it was loaded; 0 before the first.
    pub(crate) run: u64,
    /// While Run is held.
    pub(crate) running: bool,
    /// It has not answered yet.
    pub(crate) thinking: bool,
    /// On its way to where the first answer starts.
    pub(crate) approaching: bool,
    /// Why the arm stands: its way on is not clear.
    pub(crate) blocked: Option<String>,
    /// Why the last hold ended by itself.
    pub(crate) ended: Option<String>,
    /// The hold's, or the last one's.
    pub(crate) report: Option<ReportDto>,
}

/// What it would do from where the arm is, looking once.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Preview {
    /// From where the arm is: joint angles, rad, inside the soft limits.
    pub(crate) rows: Vec<Vec<f64>>,
    /// The first of them that is not cleared, and why.
    pub(crate) cut: Option<(usize, String)>,
    /// How long the answer took, s.
    pub(crate) took: f64,
}

struct Hold {
    n: u64,
    terms: Arc<Terms>,
    player: Player,
    /// The chunk that is played as the policy gave it: the player's stays inside the soft
    /// limits.
    wanted: Option<Rows>,
    /// Why it cannot go on.
    problem: Option<String>,
    /// Why the chunk that is played ends early.
    cut: Option<String>,
    /// Where it wanted the arm before the last step.
    before: Vec<f64>,
    report: ReportDto,
    /// For how long the arm was seen doing what the policy says, s.
    watched: f64,
    /// Between what each joint was in that time, in the policy's units.
    went: [(f64, f64); 6],
}

impl Hold {
    /// Why the arm stands, if its way is not clear.
    fn blocked(&self) -> Option<&String> {
        self.cut.as_ref().filter(|_| self.player.left() == 0.0)
    }

    fn report(&self) -> ReportDto {
        let p = self.player.played();
        ReportDto {
            time: p.time + self.report.blocked,
            waited: p.waited,
            slowed: p.slowed,
            still: self.watched >= fit::WATCHED
                && fit::hardly_moved(&self.terms.spread, &self.went),
            ..self.report.clone()
        }
    }
}

#[derive(Default)]
struct Live {
    terms: Option<Arc<Terms>>,
    seen: Option<Seen>,
    hold: Option<Hold>,
    holds: u64,
    /// The last hold's.
    report: Option<ReportDto>,
    /// Who waits for a preview.
    preview: Option<Asks>,
}

/// (an [`Arc`] tells one who gave up from the next)
type Asks = Arc<mpsc::Sender<Result<Preview, String>>>;

impl Live {
    /// Who asked for a preview has its answer, or gave up: not one who asked since.
    fn asked_by(&mut self, who: &Asks) {
        self.preview.take_if(|p| Arc::ptr_eq(p, who));
    }
}

/// The arm session's end of it.
#[derive(Clone)]
pub(crate) struct PolicyFeed {
    live: Arc<Mutex<Live>>,
}

/// Said to who runs it before [`PolicyFeed::set_terms`].
const NO_TERMS: &str = "say how it is to be run first";

impl PolicyFeed {
    pub(crate) fn set_terms(&self, terms: Terms) -> Result<(), String> {
        let mut l = lock(&self.live);
        if l.hold.is_some() {
            return Err("let go of Run first".into());
        }
        l.terms = Some(Arc::new(terms));
        Ok(())
    }

    /// Its actions a second.
    pub(crate) fn fps(&self) -> Option<f64> {
        lock(&self.live).terms.as_ref().map(|t| t.fps)
    }

    /// For a dataset: what drives the arm now.
    pub(crate) fn who(&self) -> serde_json::Value {
        let l = lock(&self.live);
        let terms = l.hold.as_ref().map(|h| &h.terms).or(l.terms.as_ref());
        terms.map_or(serde_json::Value::Null, |t| t.who.clone())
    }

    pub(crate) fn saw(&self, seen: Seen) {
        lock(&self.live).seen = Some(seen);
    }

    /// Run is held from now on.
    pub(crate) fn begin(&self) -> Result<(), String> {
        let mut l = lock(&self.live);
        if l.preview.is_some() {
            return Err("it is being asked what it would do".into());
        }
        let at = match &l.seen {
            Some(s) if s.at.elapsed() < SILENT => s.goal.clone(),
            _ => return Err("the arm is not read yet: try again".into()),
        };
        let terms = l.terms.clone().ok_or(NO_TERMS)?;
        l.holds += 1;
        l.hold = Some(Hold {
            n: l.holds,
            before: at.clone(),
            player: Player::new(terms.fps, terms.steps, at),
            wanted: None,
            terms,
            problem: None,
            cut: None,
            report: ReportDto::default(),
            watched: 0.0,
            went: [(f64::INFINITY, f64::NEG_INFINITY); 6],
        });
        Ok(())
    }

    /// Run is not held (any more).
    pub(crate) fn end(&self) {
        let mut l = lock(&self.live);
        if let Some(h) = l.hold.take() {
            l.report = Some(h.report());
        }
    }

    /// Where it wants the arm `dt` s on, rad; `None`: where it is. Or why the hold is over.
    pub(crate) fn step(&self, dt: f64, speeds: Speeds) -> Result<Option<Vec<f64>>, String> {
        let mut l = lock(&self.live);
        let Live { hold, seen, .. } = &mut *l;
        let Some(h) = hold else {
            return Err("it is not running".into());
        };
        if let Some(why) = &h.problem {
            return Err(why.clone());
        }
        if h.blocked().is_some() {
            h.report.blocked += dt;
            return Ok(None);
        }
        h.before = h.player.at().to_vec();
        let to = h.player.step(dt, speeds);
        if let (Some(_), Some(s), false) = (&to, seen, h.player.approaches()) {
            let wanted = h.wanted.as_ref().and_then(|rows| h.player.start_of(rows));
            for (j, q) in wanted.iter().flatten().enumerate() {
                let (lo, hi) = s.soft[j];
                if *q < lo - HELD_BACK || *q > hi + HELD_BACK {
                    h.report.held_back[j] += dt;
                }
            }
            if let Ok(now) = s.cal.to_lerobot(&s.raw, h.terms.body) {
                for (j, _) in fit::outside(&h.terms.seen, &now) {
                    h.report.outside[j] += dt;
                }
                // (waiting for the next answer shows nothing)
                if h.player.left() > 0.0 {
                    h.watched += dt;
                }
                for ((min, max), now) in h.went.iter_mut().zip(now) {
                    (*min, *max) = (min.min(now), max.max(now));
                }
            }
        }
        Ok(to)
    }

    /// Whether the arm, last sent to `from`, may be sent to `to` now: rad. Its path was
    /// looked at, but between two answers it goes over from one to the other beside both, and
    /// a gripper that holds a thing is not where the policy has it. It never stands where it
    /// touches: from there no path starts, not even one away. False: it stays, and the person
    /// is told why.
    pub(crate) fn may_go(&self, from: &[f64], to: &[f64], dt: f64) -> bool {
        let mut l = lock(&self.live);
        let Some(h) = &mut l.hold else { return true };
        let steps = (farthest(from, to) / CHECK_STEP).ceil().max(1.0) as usize;
        let touches = (1..=steps).find_map(|i| {
            let f = i as f64 / steps as f64;
            let q: Vec<f64> = from.iter().zip(to).map(|(a, b)| a + (b - a) * f).collect();
            h.terms.rules.touches(&q, "on its way").err()
        });
        let Some(why) = touches else { return true };
        h.player.stay(h.before.clone());
        h.cut = Some(why);
        h.report.blocked += dt;
        false
    }

    pub(crate) fn dto(&self, ended: Option<String>) -> PolicyDto {
        let l = lock(&self.live);
        let h = l.hold.as_ref();
        PolicyDto {
            run: l.holds,
            running: h.is_some(),
            thinking: h.is_some_and(|h| h.report.answers == 0 && h.cut.is_none()),
            approaching: h.is_some_and(|h| h.player.approaches() && h.blocked().is_none()),
            blocked: h.and_then(Hold::blocked).cloned(),
            ended,
            report: h.map(Hold::report).or_else(|| l.report.clone()),
        }
    }

    /// Look once and say what it would do. Nothing moves.
    pub(crate) fn preview(&self, patience: Duration) -> Result<Preview, String> {
        let (tx, rx) = mpsc::channel();
        let tx = Arc::new(tx);
        {
            let mut l = lock(&self.live);
            if l.hold.is_some() {
                return Err("let go of Run first".into());
            }
            if l.terms.is_none() {
                return Err(NO_TERMS.into());
            }
            if !matches!(&l.seen, Some(s) if s.at.elapsed() < SILENT) {
                return Err("the arm is not read yet: try again".into());
            }
            l.preview = Some(tx.clone());
        }
        rx.recv_timeout(patience).unwrap_or_else(|_| {
            lock(&self.live).asked_by(&tx);
            Err("it did not answer".into())
        })
    }
}

/// The policy's thread. Dropped, it ends, and what answers goes with it.
pub(crate) struct Pilot {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Pilot {
    /// `warm`: how long an answer takes, s, until there have been some.
    pub(crate) fn start(brain: Box<dyn Brain>, warm: f64) -> Result<(Self, PolicyFeed), String> {
        let (mut asker, feed) = Asker::new(brain, warm);
        let stop = asker.stop.clone();
        let thread = std::thread::Builder::new()
            .name("caliper-policy".into())
            .spawn(move || asker.run())
            .map_err(|e| format!("failed to start the policy's thread: {e}"))?;
        let thread = Some(thread);
        Ok((Self { stop, thread }, feed))
    }
}

impl Drop for Pilot {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub(crate) struct Asker {
    brain: Box<dyn Brain>,
    live: Arc<Mutex<Live>>,
    stop: Arc<AtomicBool>,
    takes: VecDeque<f64>,
    /// The hold it answered last.
    hold: u64,
    /// When it last looked for the cameras.
    watched: Instant,
}

/// What there is to do for the thread.
enum Job {
    /// Hold `n` wants its next chunk, asked at `asked` on its clock.
    Drive {
        n: u64,
        asked: f64,
        seen: Seen,
        terms: Arc<Terms>,
    },
    Preview(Asks, Seen, Arc<Terms>),
}

impl Asker {
    pub(crate) fn new(brain: Box<dyn Brain>, warm: f64) -> (Self, PolicyFeed) {
        let feed = PolicyFeed {
            live: Arc::default(),
        };
        let asker = Self {
            brain,
            live: feed.live.clone(),
            stop: Arc::default(),
            takes: VecDeque::from([warm]),
            hold: 0,
            watched: Instant::now(),
        };
        (asker, feed)
    }

    fn run(&mut self) {
        while !self.stop.load(Ordering::Acquire) {
            std::thread::sleep(self.turn());
        }
        if let Some(h) = &mut lock(&self.live).hold {
            h.problem = Some("it was taken off".into());
        }
    }

    /// Do what there is to do; when to look again.
    pub(crate) fn turn(&mut self) -> Duration {
        match self.job() {
            None => {
                self.watch();
                IDLE
            }
            Some(Job::Drive {
                n,
                asked,
                seen,
                terms,
            }) => {
                let fresh = n != self.hold;
                self.hold = n;
                if self.drive(n, asked, seen, &terms, fresh) {
                    IDLE
                } else {
                    AGAIN
                }
            }
            Some(Job::Preview(to, seen, terms)) => {
                self.hold = 0;
                let answer = self.preview(seen, &terms);
                // (first: who hears it may press Run at once)
                lock(&self.live).asked_by(&to);
                let _ = to.send(answer);
                IDLE
            }
        }
    }

    fn job(&self) -> Option<Job> {
        let l = lock(&self.live);
        let seen = l.seen.clone().filter(|s| s.at.elapsed() < SILENT)?;
        if let Some(to) = &l.preview {
            return Some(Job::Preview(to.clone(), seen, l.terms.clone()?));
        }
        let h = l.hold.as_ref().filter(|h| h.problem.is_none())?;
        let takes = self.takes.iter().copied().fold(0.0, f64::max);
        h.player.wants(takes).then(|| Job::Drive {
            n: h.n,
            asked: h.player.time(),
            seen,
            terms: h.terms.clone(),
        })
    }

    /// While an answer is played: one that lost a camera does not go on to its end.
    fn watch(&mut self) {
        if self.watched.elapsed() < WATCH {
            return;
        }
        self.watched = Instant::now();
        let on = |l: &Live| l.hold.as_ref().map(|h| (h.n, h.terms.clone()));
        let Some((n, terms)) = on(&lock(&self.live)) else {
            return;
        };
        if let Err(why) = terms.sees() {
            let mut l = lock(&self.live);
            if let Some(h) = l.hold.as_mut().filter(|h| h.n == n) {
                h.problem.get_or_insert(why);
            }
        }
    }

    /// One answer for hold `n`. False: it leads nowhere.
    fn drive(
        &mut self,
        n: u64,
        mut asked: f64,
        mut seen: Seen,
        terms: &Terms,
        fresh: bool,
    ) -> bool {
        let begun = Instant::now();
        let rows = self
            .look(n, &mut asked, &mut seen, terms)
            .and_then(|moments| self.answer(&moments, &seen, terms, fresh))
            .and_then(|rows| terms.sees().map(|()| rows));
        let live = self.live.clone();
        let mut l = lock(&live);
        // (let go of meanwhile, or held anew: this answer is for nobody)
        let hold = |l: &mut Live| l.hold.as_ref().filter(|h| h.n == n).map(|_| ());
        if hold(&mut l).is_none() {
            return true;
        }
        let mut rows = match rows {
            Ok(rows) => rows,
            Err(why) => {
                l.hold.as_mut().expect("seen above").problem = Some(why);
                return true;
            }
        };
        // (what the gripper holds now it may not have held when it was asked)
        let seen = l.seen.clone().unwrap_or(seen);
        let player = &l.hold.as_ref().expect("seen above").player;
        let at = player.at().to_vec();
        let from = seen.holding(&at, &at);
        let first = ((player.time() - asked) * terms.fps).max(0.0) as usize;
        let first = first.min(rows.len() - 1);
        drop(l);
        let aims: Vec<_> = rows[first..].iter().map(|r| seen.holding(&at, r)).collect();
        let (clear, mut why) = clear(&terms.rules, &from, &aims);
        rows.truncate(if clear == 0 { 0 } else { first + clear });
        // (what is played is what was looked at: a joint the policy wants past its limit is not
        // walked back from there while the others wait)
        let inside = rows.iter().map(|r| seen.clamp(r)).collect();
        let wanted = Rows { asked, rows };
        let chunk = Rows {
            asked,
            rows: inside,
        };
        // where it joins the chunk now: the arm went on while its path was looked at
        let mut l = lock(&live);
        if hold(&mut l).is_none() {
            return true;
        }
        let player = &l.hold.as_ref().expect("seen above").player;
        let join = player
            .start_of(&chunk)
            .map(|to| (seen.holding(&at, player.at()), seen.holding(&at, &to)))
            .filter(|(at, to)| farthest(at, to) > NEAR);
        let mut chunk = chunk;
        if let Some((at, to)) = join {
            drop(l);
            if let (0, Some(w)) = self::clear(&terms.rules, &at, &[to]) {
                why = Some(w);
                chunk.rows.clear();
            }
            l = lock(&live);
            if hold(&mut l).is_none() {
                return true;
            }
        }
        let h = l.hold.as_mut().expect("seen above");
        let somewhere = !chunk.rows.is_empty();
        h.player.give(chunk);
        h.wanted = Some(wanted);
        h.cut = why;
        let took = begun.elapsed().as_secs_f64();
        h.report.answers += 1;
        h.report.slowest = h.report.slowest.max(took);
        drop(l);
        self.takes.push_back(took);
        if self.takes.len() > TAKES {
            self.takes.pop_front();
        }
        somewhere
    }

    fn preview(&mut self, mut seen: Seen, terms: &Terms) -> Result<Preview, String> {
        let begun = Instant::now();
        let moments = self.look(0, &mut 0.0, &mut seen, terms)?;
        let rows = self.answer(&moments, &seen, terms, true)?;
        let took = begun.elapsed().as_secs_f64();
        let from = seen.clamp(&seen.goal);
        let mut rows: Vec<_> = rows.iter().map(|r| seen.clamp(r)).collect();
        let (n, why) = clear(&terms.rules, &from, &rows);
        rows.insert(0, from);
        Ok(Preview {
            rows,
            cut: why.map(|w| (n + 1, w)),
            took,
        })
    }

    /// What there is to see: for a policy that looks back, as many times as it wants, an
    /// action's time apart. `seen` and `asked`, hold `n`'s clock, are then the last look's.
    fn look(
        &self,
        n: u64,
        asked: &mut f64,
        seen: &mut Seen,
        terms: &Terms,
    ) -> Result<Vec<Moment>, String> {
        let mut at = Instant::now();
        let mut moments = Vec::new();
        loop {
            let state = seen.cal.to_lerobot(&seen.raw, terms.body);
            moments.push(Moment {
                state: state.map_err(|e| e.to_string())?.to_vec(),
                pictures: terms.looks.iter().map(|l| l()).collect::<Result<_, _>>()?,
            });
            if moments.len() > terms.back {
                return Ok(moments);
            }
            at += Duration::from_secs_f64(1.0 / terms.fps);
            std::thread::sleep(at.saturating_duration_since(Instant::now()));
            let l = lock(&self.live);
            let now = l.seen.clone().filter(|s| s.at.elapsed() < SILENT);
            *seen = now.ok_or("the arm is not read")?;
            match l.hold.as_ref().filter(|h| h.n == n) {
                Some(h) => *asked = h.player.time(),
                None if n > 0 => return Err("Run was let go of".into()),
                None => {} // a preview's
            }
        }
    }

    /// The answer to that as this arm's joint angles, rad: at least one row.
    fn answer(
        &mut self,
        moments: &[Moment],
        seen: &Seen,
        terms: &Terms,
        fresh: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        if fresh {
            self.brain.reset()?;
        }
        let chunk = self.brain.ask(moments, &terms.task, &self.stop)?;
        let rows: Vec<Vec<f64>> = chunk
            .actions
            .iter()
            .map(|a| {
                let a: &[f64; 6] = a[..].try_into().map_err(|_| {
                    format!(
                        "it answered with {} numbers for the arm's 6 joints",
                        a.len()
                    )
                })?;
                if !a.iter().all(|x| x.is_finite()) {
                    return Err("it answered with something that is not a number".into());
                }
                let deg = seen.cal.lerobot_in_degrees(a, terms.body);
                let q = seen.cal.lerobot_to_joint_rad(&deg).to_vec();
                // (one so great that it is none any more in other units)
                if !q.iter().all(|x| x.is_finite()) {
                    return Err("it answered with something that is not an angle".into());
                }
                Ok(q)
            })
            .collect::<Result<_, String>>()?;
        if rows.is_empty() {
            return Err("it answered with nothing".into());
        }
        Ok(rows)
    }
}

/// How many of `rows` the arm may go to, one after the other, from `from`, and why not to
/// the next.
fn clear(rules: &ArmRules, from: &[f64], rows: &[Vec<f64>]) -> (usize, Option<String>) {
    let mut close = match rules.start(from) {
        Ok(close) => close,
        Err(why) => return (0, Some(why)),
    };
    let (mut last, mut checked) = (from.to_vec(), from.to_vec());
    for (k, row) in rows.iter().enumerate() {
        let steps = (farthest(&last, row) / CHECK_STEP).ceil().max(1.0) as usize;
        for i in 1..=steps {
            let f = i as f64 / steps as f64;
            let q: Vec<f64> = last.iter().zip(row).map(|(a, b)| a + (b - a) * f).collect();
            let end = k + 1 == rows.len() && i == steps;
            if farthest(&checked, &q) < CHECK_STEP * 0.999 && !end {
                continue;
            }
            if let Err(why) = rules.check(&q, &mut close, &format!("action {}", k + 1)) {
                return (k, Some(why));
            }
            checked = q;
        }
        last.clone_from(row);
    }
    (rows.len(), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Still;
    impl Brain for Still {
        fn ask(&mut self, moments: &[Moment], _: &str, _: &AtomicBool) -> Result<Chunk, String> {
            Ok(Chunk {
                actions: vec![moments[0].state.clone(); 61],
                policy_ms: 1.0,
                total_ms: 1.0,
            })
        }
        fn reset(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    /// The arm, read ever later and never too long ago: no clock of a slow machine matters.
    fn reads() -> impl Fn() -> Seen + Send + Sync + 'static {
        let arm = caliper::hal::VirtualArm::so101();
        let cal = caliper::hal::calibrate_virtual(&arm).unwrap();
        let raw = cal.from_joint_rad(&[0.0; 6]).unwrap();
        let reads = std::sync::atomic::AtomicU32::new(0);
        move || Seen {
            at: Instant::now()
                + Duration::from_secs(1000) * (1 + reads.fetch_add(1, Ordering::Relaxed)),
            raw,
            cal,
            soft: vec![(-3.0, 3.0); 6],
            goal: vec![0.0; 6],
        }
    }

    fn terms() -> Terms {
        Terms {
            body: NormMode::Degrees,
            fps: 100.0,
            steps: usize::MAX,
            back: 0,
            task: String::new(),
            who: serde_json::Value::Null,
            looks: Vec::new(),
            seen: Vec::new(),
            spread: Vec::new(),
            rules: ArmRules::with(&crate::hw::tests::so101(), -0.3, "policy").unwrap(),
        }
    }

    /// Answers the first time only once who asked has given up, and another asks.
    struct Late {
        feed: Arc<Mutex<Option<PolicyFeed>>>,
        next: mpsc::Sender<Result<Preview, String>>,
    }
    impl Brain for Late {
        fn ask(
            &mut self,
            moments: &[Moment],
            task: &str,
            stop: &AtomicBool,
        ) -> Result<Chunk, String> {
            if let Some(feed) = lock(&self.feed).take() {
                let asks = |feed: &PolicyFeed| lock(&feed.live).preview.is_some();
                while asks(&feed) {
                    std::thread::yield_now();
                }
                let (next, theirs) = (self.next.clone(), feed.clone());
                std::thread::spawn(move || next.send(theirs.preview(Duration::from_secs(20))));
                while !asks(&feed) {
                    std::thread::yield_now();
                }
            }
            Still.ask(moments, task, stop)
        }
        fn reset(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    // Who gave up waiting does not take the answer away from who asked next.
    #[test]
    fn a_late_preview_is_not_the_next_ones() {
        let (next, its) = mpsc::channel();
        let late = Arc::new(Mutex::new(None));
        let brain = Late {
            feed: late.clone(),
            next,
        };
        let (mut asker, feed) = Asker::new(Box::new(brain), 0.0);
        *lock(&late) = Some(feed.clone());
        feed.set_terms(terms()).unwrap();
        let why = feed.preview(Duration::from_secs(20)).unwrap_err();
        assert!(why.contains("not read yet"), "{why}");
        feed.saw(reads()());
        let first = {
            let feed = feed.clone();
            std::thread::spawn(move || feed.preview(Duration::from_millis(100)))
        };
        let answer = loop {
            asker.turn();
            if let Ok(answer) = its.try_recv() {
                break answer;
            }
        };
        assert_eq!(first.join().unwrap().unwrap_err(), "it did not answer");
        assert_eq!(answer.unwrap().rows.len(), 62);
    }

    // Let go of between two looks: the answer would be nobody's, and the next hold would wait
    // for it.
    #[test]
    fn a_hold_that_is_over_is_not_thought_about() {
        struct Counts(Arc<std::sync::atomic::AtomicU32>);
        impl Brain for Counts {
            fn ask(
                &mut self,
                moments: &[Moment],
                task: &str,
                stop: &AtomicBool,
            ) -> Result<Chunk, String> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Still.ask(moments, task, stop)
            }
            fn reset(&mut self) -> Result<(), String> {
                Ok(())
            }
        }
        let asks = Arc::default();
        let (mut asker, feed) = Asker::new(Box::new(Counts(Arc::clone(&asks))), 0.0);
        let lets_go = Arc::new(AtomicBool::new(true));
        let (over, its) = (feed.clone(), lets_go.clone());
        let look = move || {
            if its.load(Ordering::Relaxed) {
                over.end();
            }
            Ok(Picture {
                key: "front".into(),
                width: 1,
                height: 1,
                jpeg: Arc::from([0]),
            })
        };
        let terms = Terms {
            back: 1,
            looks: vec![Box::new(look)],
            ..terms()
        };
        feed.set_terms(terms).unwrap();
        feed.saw(reads()());
        for (goes_on, asked) in [(false, 0), (true, 1)] {
            lets_go.store(!goes_on, Ordering::Relaxed);
            feed.begin().unwrap();
            asker.turn();
            assert_eq!(asks.load(Ordering::Relaxed), asked);
        }
    }

    // What a policy that looks back answers is played from its later look on: counted from
    // the earlier one, the arm would jump ahead by an action with each answer.
    #[test]
    fn the_answer_counts_from_the_last_look() {
        let read = reads();
        let (mut asker, feed) = Asker::new(Box::new(Still), 0.0);
        feed.saw(read());
        // the arm is read and goes on by 10 ms with each picture taken
        let goes = {
            let feed = feed.clone();
            move || {
                feed.saw(read());
                let speeds = Speeds {
                    approach: 1.0,
                    play: 1.0,
                };
                feed.step(0.01, speeds)?;
                Ok(Picture {
                    key: "observation.images.front".into(),
                    width: 1,
                    height: 1,
                    jpeg: Arc::from([0]),
                })
            }
        };
        let terms = Terms {
            back: 2,
            looks: vec![Box::new(goes)],
            ..terms()
        };
        feed.set_terms(terms).unwrap();
        feed.begin().unwrap();
        asker.turn();
        let l = lock(&feed.live);
        let hold = l.hold.as_ref().unwrap();
        let (mut asked, terms) = (hold.player.time(), hold.terms.clone());
        let (n, mut seen) = (hold.n, l.seen.clone().unwrap());
        drop(l);
        let (before, first) = (asked, seen.at);
        let moments = asker.look(n, &mut asked, &mut seen, &terms).unwrap();
        assert_eq!(moments.len(), 3);
        // two pictures were taken before the last look, and one with it
        assert!((asked - before - 0.02).abs() < 1e-9, "{before} {asked}");
        let read = seen.at - first;
        assert!((1500..2500).contains(&read.as_secs()), "{read:?}");
    }
}
