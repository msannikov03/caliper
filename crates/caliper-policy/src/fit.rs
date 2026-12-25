//! Whether a policy fits this arm, its cameras and where the arm is now: said before anything
//! moves.
//!
//! | code | severity | what it says |
//! |---|---|---|
//! | F001 | Error | it is for another robot: not as many numbers as this arm has joints |
//! | F002 | Error/Warning | its joints are in another order (Error), or have names this arm does not know (Warning) |
//! | F003 | Error | it needs something an arm with cameras does not have: depth, the state of a simulation, … |
//! | F004 | Error | it looks at more than one moment at a time |
//! | F005 | Error | a camera it was trained with is not picked |
//! | F006 | Info | a picked camera that it does not use |
//! | F007 | Info | a camera input that was empty in training too |
//! | F008 | Error/Warning | it does not resize pictures, and a camera gives another size (Warning: not known whether it resizes) |
//! | F009 | Warning/Info | degrees or −100…100: cannot be told (Warning), or probably −100…100 (Info) |
//! | F010 | Warning | a joint that never moved in training, where noise is blown up |
//! | F011 | Warning/Info | its actions go past this arm's soft limits (Info: in training the arm itself got no more than 10 units past them) |
//! | F012 | Warning | the arm is now where the policy has never seen it |
//! | F013 | Warning | the preprocessor and the postprocessor have different numbers for the actions |
//! | F014 | Error | it has no numbers to scale its input or its output with: a base model |
//! | F015 | Info/Error | it is an adapter: its base model is needed too (Error: it does not say which, or that was a directory which is not here) |
//! | F016 | Info | nothing says how many actions a second it was trained at |
//! | F017 | Error | its weights are missing |
//! | F018 | Warning | the arm was calibrated anew since its dataset was recorded ([`crate::data`]) |
//! | F019 | Warning | a joint that did not follow in training: it never read what it was sent |

use std::path::Path;

use serde::Serialize;

use crate::checkpoint::{Checkpoint, Stats};

/// An SO-101's joints, in LeRobot's order.
pub const JOINTS: [&str; 6] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
];
/// The first five are measured in [`Units`]; the gripper is always 0 to 100.
const BODY: usize = 5;

/// Closer than this to 100 is at it. (A degree's reading comes in steps of 0.09, so a wider
/// window would take many a joint in degrees for one at its end.)
const AT_100: f64 = 0.001;
/// How much a resting joint's reading wanders (LeRobot #5289 has 0.2°).
const NOISE: f64 = 0.2;
/// A usual input is about 1 to the policy, and hardly ever 3.
const BLOWN_UP: f64 = 3.0;
/// Past a soft limit by less than this is not worth a word.
const PAST_LIMIT: f64 = 1.0;
/// The arm got past a soft limit by more than this in training: the policy may well need to get
/// there. Below it is what two arms of a kind differ by (each has its own calibrated range, and
/// the soft limits are a few degrees inside it): most policies trained elsewhere are over by some.
const FAR_PAST: f64 = 10.0;
/// Outside the training range by less than this is not outside: calibrations differ by as much.
const OUTSIDE: f64 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum Severity {
    /// It is not run.
    Error,
    /// It can be run, and may well do something else than it should.
    Warning,
    /// Worth knowing; nothing is wrong.
    Info,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    pub code: &'static str,
    pub severity: Severity,
    /// The joint it is about, from 0.
    pub joint: Option<usize>,
    pub message: String,
}

/// What the numbers of the five body joints are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Units {
    Degrees,
    /// −100…100 over the calibrated range: LeRobot's default for the SO-101 until 0.4.3.
    Hundred,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum UnitsGuess {
    Certain(Units),
    Likely(Units),
    Unknown,
}

/// A camera that is picked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Camera {
    /// Its name in a dataset ("top").
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

/// The arm the policy is to run on. All positions are in the policy's units.
#[derive(Clone, Debug, PartialEq)]
pub struct Arm {
    /// "shoulder_pan.pos", …
    pub joints: Vec<String>,
    /// What its body joints' numbers below are.
    pub units: Units,
    /// Soft limits.
    pub limits: Vec<(f64, f64)>,
    /// Where it is.
    pub now: Option<Vec<f64>>,
    /// The cameras picked for it.
    pub cameras: Vec<Camera>,
}

impl Arm {
    /// A joint's position as it is said to a person.
    fn says(&self, joint: usize, at: f64) -> String {
        // (no "-0.0")
        let at = (at * 10.0).round() / 10.0 + 0.0;
        match (joint < BODY, self.units) {
            (true, Units::Degrees) => format!("{at:.1}°"),
            (true, Units::Hundred) => format!("{at:.1}"),
            (false, _) => format!("{at:.1} %"),
        }
    }
}

/// Tells the units from the training numbers.
///
/// LeRobot cuts a reading in −100…100 off at its ends, so beyond them are only degrees; and a
/// joint at the end of its range reads exactly 100 there, which in degrees would be a chance.
pub fn units(c: &Checkpoint) -> UnitsGuess {
    if c.action != JOINTS.len() {
        return UnitsGuess::Unknown; // another robot's
    }
    // relative actions are differences, not positions
    let actions = c.action_stats.as_ref().filter(|_| !c.relative);
    let furthest = |stats: Option<&Stats>| {
        let rows = stats.map(|s| [&s.min, &s.max, &s.q01, &s.q99, &s.mean]);
        let rows = rows.into_iter().flatten().flatten();
        rows.flat_map(|row| row.iter().take(BODY))
            .fold(0.0, |most: f64, n| most.max(n.abs()))
    };
    let (state, action) = (furthest(c.state_stats.as_ref()), furthest(actions));
    let at_end = |n: f64| (n - 100.0).abs() <= AT_100;
    if state > 100.0 + AT_100 {
        UnitsGuess::Certain(Units::Degrees)
    } else if at_end(state) || at_end(action) {
        // (an action a little beyond comes from a policy that was recorded, not from a leader arm)
        UnitsGuess::Likely(Units::Hundred)
    } else if action > 100.0 + AT_100 {
        UnitsGuess::Certain(Units::Degrees)
    } else {
        UnitsGuess::Unknown
    }
}

/// Everything there is to say about running `c`, on `arm` if there is one: errors first, then
/// warnings, then what is only worth knowing.
pub fn findings(c: &Checkpoint, arm: Option<&Arm>) -> Vec<Finding> {
    let mut out = Out(Vec::new());
    let joints: Vec<String> = match arm {
        Some(arm) => arm.joints.iter().map(|j| bare(j)).collect(),
        None => JOINTS.map(String::from).to_vec(),
    };
    files(c, &mut out);
    // (a base model's inputs are as wide as they can get, whatever robot it is for)
    let known = scaled(c, &mut out) && robot(c, &joints, &mut out);
    inputs(c, &mut out);
    if let Some(arm) = arm {
        cameras(c, arm, &mut out);
    }
    if known {
        numbers(c, arm, &joints, &mut out);
    }
    if c.fps.is_none() {
        let dataset = match &c.trained_on {
            Some(name) => format!("its dataset does ({name})"),
            None => "its dataset does".into(),
        };
        out.info(
            "F016",
            format!("Nothing here says how many actions a second it was trained at; {dataset}. LeRobot records 30 unless told otherwise."),
        );
    }
    out.0.sort_by_key(|f| f.severity);
    out.0
}

/// Between what each joint was in training; empty, if that is not known.
pub fn seen(c: &Checkpoint) -> Vec<(f64, f64)> {
    range(c.state_stats.as_ref())
}

/// The joints outside what the policy saw in training ([`seen`]), and by how much (units),
/// for a live reading. Less than 2 units is not counted.
pub fn outside<'a>(
    seen: &'a [(f64, f64)],
    now: &'a [f64],
) -> impl Iterator<Item = (usize, f64)> + 'a {
    seen.iter()
        .zip(now)
        .enumerate()
        .map(|(joint, ((min, max), now))| (joint, (min - now).max(now - max)))
        .filter(|(_, by)| *by > OUTSIDE)
}

/// How far each joint was spread in training (its standard deviation); empty, if that is not
/// known.
pub fn spread(c: &Checkpoint) -> Vec<f64> {
    let std = c.state_stats.as_ref().and_then(|s| s.std.clone());
    std.unwrap_or_default()
}

/// How long to watch before [`hardly_moved`] means anything, s.
pub const WATCHED: f64 = 10.0;

/// Whether an arm that went from the first to the second of `went` in [`WATCHED`] or more
/// stood, against what it did in training ([`spread`]): no joint that moved there went over
/// half its spread. In 1900 such windows of 53 public datasets some joint went over at
/// least 1.8 times its own, but for the four where the arm was left standing.
pub fn hardly_moved(spread: &[f64], went: &[(f64, f64)]) -> bool {
    let moved = |s: &f64| s.is_finite() && *s > OUTSIDE;
    spread.len() == went.len()
        && spread.iter().filter(|s| moved(s)).count() >= 3
        && (spread.iter().zip(went))
            .filter(|(s, _)| moved(s))
            .all(|(s, (min, max))| max - min < s / 2.0)
}

/// The kinds that can be given earlier moments with the present one: as in
/// `host/caliper_policy_host.py`.
const LOOK_BACK: [&str; 1] = ["diffusion"];

struct Out(Vec<Finding>);

impl Out {
    fn add(
        &mut self,
        code: &'static str,
        severity: Severity,
        joint: Option<usize>,
        mut message: String,
    ) {
        // (a sentence, whatever it starts with)
        if let Some(first) = message.get_mut(..1) {
            first.make_ascii_uppercase();
        }
        self.0.push(Finding {
            code,
            severity,
            joint,
            message,
        });
    }
    fn error(&mut self, code: &'static str, message: String) {
        self.add(code, Severity::Error, None, message);
    }
    fn warning(&mut self, code: &'static str, message: String) {
        self.add(code, Severity::Warning, None, message);
    }
    fn info(&mut self, code: &'static str, message: String) {
        self.add(code, Severity::Info, None, message);
    }
}

/// "shoulder_pan.pos", or an old dataset's "main_shoulder_pan" → "shoulder_pan".
fn bare(name: &str) -> String {
    let name = name.strip_suffix(".pos").unwrap_or(name);
    name.strip_prefix("main_").unwrap_or(name).to_lowercase()
}

/// "joint 3 (elbow_flex)"
fn label(joints: &[String], joint: usize) -> String {
    match joints.get(joint) {
        Some(name) => format!("joint {} ({name})", joint + 1),
        None => format!("joint {}", joint + 1),
    }
}

/// Each joint's least and greatest.
fn range(stats: Option<&Stats>) -> Vec<(f64, f64)> {
    match stats.map(|s| (&s.min, &s.max)) {
        Some((Some(min), Some(max))) => min.iter().copied().zip(max.iter().copied()).collect(),
        _ => vec![],
    }
}

fn files(c: &Checkpoint, out: &mut Out) {
    if c.weights.is_empty() {
        let file = match c.adapter {
            true => "adapter_model.safetensors",
            false => "model.safetensors",
        };
        out.error(
            "F017",
            format!("Its weights are missing ({file}): the download is not complete."),
        );
    }
    // (a name on the Hub is "someone/model")
    let is_path = |base: &str| {
        let here = ["./", "../"].iter().any(|dots| base.starts_with(dots));
        let windows = base.contains('\\') || base.get(1..2) == Some(":");
        Path::new(base).is_absolute() || base.matches('/').count() > 1 || here || windows
    };
    let gone = |base: &str| is_path(base) && !Path::new(base).exists();
    match (&c.base, c.adapter) {
        (Some(base), true) if gone(base) => out.error(
            "F015",
            format!("It is an adapter: it only works together with its base model, which was in {base} where it was trained and is not here."),
        ),
        (Some(base), true) => out.info(
            "F015",
            format!("It is an adapter: it only works together with its base model ({base}), which LeRobot downloads if it is not there yet."),
        ),
        (None, true) => out.error(
            "F015",
            "It is an adapter, and does not say which base model it belongs to: LeRobot cannot load it.".into(),
        ),
        _ => {}
    }
}

/// Whether it was trained on an arm like this one.
fn robot(c: &Checkpoint, joints: &[String], out: &mut Out) -> bool {
    let n = joints.len();
    let state = c.state.filter(|size| *size != n);
    if c.action != n || state.is_some() {
        let what = match state {
            Some(size) if c.action != n => {
                format!("it reads {size} numbers and gives {}", c.action)
            }
            Some(size) => format!("it reads {size} numbers"),
            None => format!("it gives {} numbers", c.action),
        };
        out.error(
            "F001",
            format!("It was trained on another robot: {what}, and this arm has {n} joints."),
        );
        return false;
    }
    let Some(names) = c.names.as_ref().filter(|names| names.len() == n) else {
        return true;
    };
    let names: Vec<String> = names.iter().map(|name| bare(name)).collect();
    if names == joints {
        return true;
    }
    // (some may have names of their own)
    let elsewhere = |(at, name)| {
        joints
            .iter()
            .position(|j| j == name)
            .is_some_and(|j| j != at)
    };
    if names.iter().enumerate().any(elsewhere) {
        out.error(
            "F002",
            format!(
                "Its joints are in another order than this arm's ({}): it would move the wrong ones.",
                names.join(", ")
            ),
        );
        return false;
    }
    out.warning(
        "F002",
        format!(
            "It calls its joints {}. Check that it was trained on an arm like this one, with the joints in this order: {}.",
            names.join(", "),
            joints.join(", ")
        ),
    );
    true
}

fn inputs(c: &Checkpoint, out: &mut Out) {
    if !c.others.is_empty() {
        out.error(
            "F003",
            format!(
                "It needs {}, which an arm with colour cameras does not have.",
                c.others.join(" and ")
            ),
        );
    }
    if c.history > 1 && !LOOK_BACK.contains(&c.kind.as_str()) {
        out.error(
            "F004",
            format!(
                "It looks at the last {} moments together, and of its kind only the present one can be given here: it cannot be run.",
                c.history
            ),
        );
    }
    let empty: Vec<&str> = (c.cameras.iter().filter(|i| i.empty))
        .map(|i| i.robot.as_str())
        .collect();
    if !empty.is_empty() {
        out.info(
            "F007",
            format!(
                "It has room for more cameras than it was trained with ({}): that stays empty, as it was in training.",
                empty.join(", ")
            ),
        );
    }
}

fn cameras(c: &Checkpoint, arm: &Arm, out: &mut Out) {
    let picked: Vec<&str> = arm.cameras.iter().map(|cam| cam.name.as_str()).collect();
    for input in c.cameras.iter().filter(|input| !input.empty) {
        let name = &input.robot;
        let Some(cam) = arm.cameras.iter().find(|cam| cam.name == *name) else {
            let have = match picked.is_empty() {
                true => "no camera is picked".into(),
                false => format!("picked: {}", picked.join(", ")),
            };
            out.error(
                "F005",
                format!("It was trained with a camera called \"{name}\" ({have}). Pick it, or give that name to the camera that sees the same."),
            );
            continue;
        };
        if (cam.width, cam.height) == (input.width, input.height) || c.resizes == Some(true) {
            continue;
        }
        let trained = format!("{}x{}", input.width, input.height);
        let gives = format!("camera \"{name}\" gives {}x{}", cam.width, cam.height);
        match c.resizes {
            Some(_) => out.error(
                "F008",
                format!("It takes pictures of {trained} as they are, and {gives}. Pick {trained} for it."),
            ),
            None => out.warning(
                "F008",
                format!("Its pictures were {trained}, and {gives}. Whether this kind of policy ({}) resizes them is not known here: {trained} is safe.", c.kind),
            ),
        }
    }
    let used = |name: &str| c.cameras.iter().any(|i| !i.empty && i.robot == name);
    for name in picked.iter().filter(|name| !used(name)) {
        out.info("F006", format!("It does not use the camera \"{name}\"."));
    }
}

/// Whether it has the numbers to scale with. Without them LeRobot runs it all the same, on
/// numbers that mean nothing.
fn scaled(c: &Checkpoint, out: &mut Out) -> bool {
    let lacks = |what: &str, stats: &Option<Stats>| {
        let has = |rows: fn(&Stats) -> [&Option<Vec<f64>>; 2]| {
            stats
                .as_ref()
                .is_some_and(|s| rows(s).iter().all(|r| r.is_some()))
        };
        c.norm.get(what).is_some_and(|how| match how.as_str() {
            "IDENTITY" => false,
            "MEAN_STD" => !has(|s| [&s.mean, &s.std]),
            "MIN_MAX" => !has(|s| [&s.min, &s.max]),
            "QUANTILES" => !has(|s| [&s.q01, &s.q99]),
            _ => stats.is_none(),
        })
    };
    let missing = match (
        c.state.is_some() && lacks("STATE", &c.state_stats),
        lacks("ACTION", &c.action_stats),
    ) {
        (false, false) => return true,
        (true, false) => "read the arm's position",
        (_, true) => "turn its output into positions of the arm",
    };
    out.error(
        "F014",
        format!("It has no training numbers to {missing}: it looks like a base model that is still to be trained on an arm's own demonstrations. LeRobot would run it without a word."),
    );
    false
}

/// What the training numbers tell, joint by joint.
fn numbers(c: &Checkpoint, arm: Option<&Arm>, joints: &[String], out: &mut Out) {
    match units(c) {
        UnitsGuess::Certain(_) | UnitsGuess::Likely(Units::Degrees) => {}
        UnitsGuess::Likely(Units::Hundred) => out.info(
            "F009",
            "Its body joints are most likely in -100 to 100, not in degrees: in training one stopped at exactly 100. LeRobot recorded an SO-101 so by default until 0.4.3.".into(),
        ),
        UnitsGuess::Unknown => out.warning(
            "F009",
            "Nothing here shows whether its body joints are in degrees or in -100 to 100. Say which its dataset has: LeRobot records an SO-101 in degrees by default since 0.4.4, and in -100 to 100 before.".into(),
        ),
    }

    for (joint, times) in blown_up(c) {
        let rests = c.state_stats.as_ref().and_then(|s| s.mean.as_ref());
        let rests = rests
            .and_then(|mean| mean.get(joint))
            .map_or(String::new(), |at| format!(" Keep it at {at:.1}."));
        out.add(
            "F010",
            Severity::Warning,
            Some(joint),
            format!(
                "{} did not move in training. A change of only {NOISE} there is {} times what the policy is used to, and can upset all it does.{rests}",
                label(joints, joint),
                rounded(times),
            ),
        );
    }

    if let Some((joint, one, other)) = differ(c.action_stats_in.as_ref(), c.action_stats.as_ref()) {
        out.add(
            "F013",
            Severity::Warning,
            Some(joint),
            format!(
                "Its two files with training numbers do not agree on the actions ({}: {one:.2} in the preprocessor's, {other:.2} in the postprocessor's). One was changed or comes from another training: its actions may be off.",
                label(joints, joint)
            ),
        );
    }

    did_not_follow(c, joints, out);
    let Some(arm) = arm else { return };
    let seen = seen(c);
    if !c.relative {
        let sent = range(c.action_stats.as_ref());
        for (joint, (sent, limit)) in sent.iter().zip(&arm.limits).enumerate() {
            past_limits(
                joint,
                *sent,
                seen.get(joint).copied(),
                *limit,
                arm,
                joints,
                out,
            );
        }
    }
    let now = arm.now.as_deref().unwrap_or_default();
    for (joint, _) in outside(&seen, now) {
        let (min, max) = seen[joint];
        out.add(
            "F012",
            Severity::Warning,
            Some(joint),
            format!(
                "{} is at {}, and in training it was always between {} and {}: bring it in there first.",
                label(joints, joint),
                arm.says(joint, now[joint]),
                arm.says(joint, min),
                arm.says(joint, max),
            ),
        );
    }
}

/// A joint that was sent about in training, and read as standing, or as somewhere else
/// altogether: its horn slipped, its servo was off, or its zero was a turn away. Of 73 public
/// policies this is so for one, and all others are far from it.
fn did_not_follow(c: &Checkpoint, joints: &[String], out: &mut Out) {
    if c.relative {
        return;
    }
    let (sent, read) = (range(c.action_stats.as_ref()), seen(c));
    for (joint, (sent, read)) in sent.iter().zip(&read).enumerate() {
        let (goes, went) = (sent.1 - sent.0, read.1 - read.0);
        let apart = (read.0 - sent.1).max(sent.0 - read.1);
        if goes > 20.0 && (apart > 5.0 || went < 0.3 * goes) {
            out.add(
                "F019",
                Severity::Warning,
                Some(joint),
                format!(
                    "In training {} was sent {:.0} to {:.0} and read {:.0} to {:.0}: it did not follow, or its zero was off. What the policy learned of that joint is wrong.",
                    label(joints, joint),
                    sent.0,
                    sent.1,
                    read.0,
                    read.1,
                ),
            );
        }
    }
}

/// A joint that was sent past this arm's limits. A leader arm often asks for more than the
/// follower gets to (it presses on something, or lags): it is where the follower got to that
/// counts, and only far past ([`FAR_PAST`]) is it a warning.
fn past_limits(
    joint: usize,
    sent: (f64, f64),
    got: Option<(f64, f64)>,
    limit: (f64, f64),
    arm: &Arm,
    joints: &[String],
    out: &mut Out,
) {
    let mut past = Vec::new();
    let mut severity = Severity::Info;
    // (downwards everything is the other way round)
    let down = ("down", -sent.0, got.map(|g| -g.0), -limit.0, -1.0);
    let up = ("up", sent.1, got.map(|g| g.1), limit.1, 1.0);
    for (way, sent, got, limit, sign) in [down, up] {
        if sent - limit <= PAST_LIMIT {
            continue;
        }
        if got.unwrap_or(sent) - limit > FAR_PAST {
            severity = Severity::Warning;
        }
        let got = got.map_or(String::new(), |got| {
            format!(" and got to {}", arm.says(joint, sign * got))
        });
        let (sent, limit) = (arm.says(joint, sign * sent), arm.says(joint, sign * limit));
        past.push(format!(
            "{way} to {sent}{got}, and this arm goes no further than {limit}"
        ));
    }
    if !past.is_empty() {
        let message = format!(
            "In training {} was sent {}.",
            label(joints, joint),
            past.join("; ")
        );
        out.add("F011", severity, Some(joint), message);
    }
}

/// The joints whose input is blown up, and how many times its usual size [`NOISE`] becomes.
/// LeRobot divides by the spread it saw in training, however small that was.
fn blown_up(c: &Checkpoint) -> Vec<(usize, f64)> {
    let Some(s) = &c.state_stats else {
        return vec![];
    };
    // half the range, which becomes 1
    let half = |low: &Option<Vec<f64>>, high: &Option<Vec<f64>>| -> Vec<f64> {
        let (low, high) = (low.iter().flatten(), high.iter().flatten());
        low.zip(high).map(|(l, h)| (h - l) / 2.0).collect()
    };
    let spread = match c.norm.get("STATE").map(String::as_str) {
        Some("MEAN_STD") => s.std.clone().unwrap_or_default(),
        Some("MIN_MAX") => half(&s.min, &s.max),
        Some("QUANTILES") => half(&s.q01, &s.q99),
        _ => vec![],
    };
    spread
        .iter()
        .map(|spread| NOISE / spread.max(1e-8)) // LeRobot's own least
        .enumerate()
        .filter(|(_, times)| *times >= BLOWN_UP)
        .collect()
}

/// 4.2, 135000
fn rounded(times: f64) -> String {
    match times < 10.0 {
        true => format!("{times:.1}"),
        false => format!("{times:.0}"),
    }
}

/// The first joint where the two are not the same, with both numbers.
fn differ(one: Option<&Stats>, other: Option<&Stats>) -> Option<(usize, f64, f64)> {
    let (one, other) = (one?, other?);
    let rows = [
        (&one.mean, &other.mean),
        (&one.std, &other.std),
        (&one.min, &other.min),
        (&one.max, &other.max),
        (&one.q01, &other.q01),
        (&one.q99, &other.q99),
    ];
    rows.into_iter()
        .filter_map(|(a, b)| Some((a.as_ref()?, b.as_ref()?)))
        .flat_map(|(a, b)| a.iter().zip(b).enumerate())
        .find(|(_, (a, b))| (*a - *b).abs() > 1e-3 * a.abs().max(1.0))
        .map(|(joint, (a, b))| (joint, *a, *b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture;
    use serde_json::json;

    const CONFIG: &str = "config.json";
    const PRE: &str = "policy_preprocessor.json";

    fn cam(name: &str, width: u32, height: u32) -> Camera {
        Camera {
            name: name.into(),
            width,
            height,
            fps: 30,
        }
    }

    /// An SO-101 that has room for all the fixtures do, in the middle of what they saw.
    fn arm() -> Arm {
        Arm {
            joints: JOINTS.iter().map(|j| format!("{j}.pos")).collect(),
            units: Units::Degrees,
            limits: vec![
                (-110.0, 110.0),
                (-100.5, 100.5),
                (-100.5, 100.5),
                (-95.0, 95.0),
                (-160.0, 160.0),
                (0.0, 100.0),
            ],
            now: Some(vec![10.0, -30.0, 40.0, 60.0, -25.0, 5.0]),
            cameras: vec![cam("top", 640, 480), cam("wrist", 640, 480)],
        }
    }

    fn on(f: &Fixture, arm: &Arm) -> Vec<Finding> {
        findings(&f.open(), Some(arm))
    }

    /// The findings with this code.
    fn with<'a>(all: &'a [Finding], code: &str) -> Vec<&'a Finding> {
        all.iter().filter(|f| f.code == code).collect()
    }

    /// The one finding with this code: how bad, which joint, what it says.
    fn one<'a>(all: &'a [Finding], code: &str) -> (Severity, Option<usize>, &'a str) {
        let found = with(all, code);
        assert_eq!(found.len(), 1, "{code} in {all:#?}");
        (found[0].severity, found[0].joint, &found[0].message)
    }

    fn codes(all: &[Finding]) -> Vec<&str> {
        all.iter().map(|f| f.code).collect()
    }

    /// One in degrees for certain, as joint 2 went beyond 100.
    fn degrees(name: &str) -> Fixture {
        let mut f = Fixture::act(name);
        f.set("observation.state.min", 1, -100.2);
        f
    }

    #[test]
    fn standing_is_measured_against_training() {
        let spread = [30.0, 20.0, 20.0, 10.0, 0.5, 25.0];
        let went = |by: [f64; 6]| by.map(|by| (5.0, 5.0 + by));
        assert!(hardly_moved(
            &spread,
            &went([14.0, 9.0, 9.0, 4.0, 0.0, 12.0])
        ));
        // one joint is enough, but not one that did not move in training either
        assert!(!hardly_moved(
            &spread,
            &went([0.0, 11.0, 0.0, 0.0, 0.0, 0.0])
        ));
        assert!(hardly_moved(&spread, &went([0.0, 0.0, 0.0, 0.0, 9.0, 0.0])));
        // nothing is known, or too little
        assert!(!hardly_moved(&[], &went([0.0; 6])));
        assert!(!hardly_moved(&[f64::NAN; 6], &went([0.0; 6])));
        assert!(!hardly_moved(
            &[30.0, 20.0, 1.0, 1.0, 1.0, 1.0],
            &went([0.0; 6])
        ));
        assert!(!hardly_moved(&spread, &went([f64::NAN; 6])));
    }

    #[test]
    fn a_policy_that_fits_only_lacks_its_rate() {
        // the false alarms: none of the checks may fire on a good policy
        assert_eq!(codes(&on(&degrees("good"), &arm())), ["F016"]);
        assert_eq!(
            codes(&findings(&degrees("good-no-arm").open(), None)),
            ["F016"]
        );
        let mut f = degrees("good-smolvla");
        f.at(CONFIG)["fps"] = json!(30);
        assert_eq!(codes(&on(&f, &arm())), Vec::<&str>::new());
    }

    #[test]
    fn errors_come_first() {
        let mut f = Fixture::smolvla("order");
        f.at(CONFIG)["n_obs_steps"] = json!(2);
        assert_eq!(codes(&on(&f, &arm())), ["F004", "F009", "F007", "F016"]);
    }

    #[test]
    fn f001_another_robot() {
        // an ALOHA's fourteen
        let mut f = Fixture::act("aloha");
        for what in ["observation.state", "action"] {
            for stat in ["mean", "std", "min", "max"] {
                f.stats.insert(format!("{what}.{stat}"), vec![0.01; 14]);
            }
        }
        f.at(CONFIG)["output_features"]["action"]["shape"] = json!([14]);
        let all = on(&f, &arm());
        let (severity, _, says) = one(&all, "F001");
        assert_eq!(severity, Severity::Error);
        assert_eq!(
            says,
            "It was trained on another robot: it reads 14 numbers and gives 14, and this arm has 6 joints."
        );
        // nothing about this arm's joints then
        assert_eq!(codes(&all), ["F001", "F016"]);
        f.set("observation.state.max", 0, 180.0);
        assert_eq!(units(&f.open()), UnitsGuess::Unknown);

        // only the state differs
        let mut f = Fixture::act("velocities");
        for stat in ["mean", "std", "min", "max"] {
            f.stats
                .insert(format!("observation.state.{stat}"), vec![1.0; 12]);
        }
        assert!(
            one(&on(&f, &arm()), "F001")
                .2
                .contains("it reads 12 numbers, and")
        );
        // only the action
        let mut f = Fixture::act("seven");
        f.at(CONFIG)["output_features"]["action"]["shape"] = json!([7]);
        assert!(
            one(&on(&f, &arm()), "F001")
                .2
                .contains("it gives 7 numbers, and")
        );
    }

    #[test]
    fn f002_the_joints_order_and_names() {
        let named = |names: &[&str]| {
            let mut f = degrees("names");
            f.at(CONFIG)["action_feature_names"] = json!(names);
            on(&f, &arm())
        };
        let ours = JOINTS.map(|j| format!("{j}.pos"));
        assert!(with(&named(&ours.each_ref().map(String::as_str)), "F002").is_empty());
        // an old dataset's
        let old = JOINTS.map(|j| format!("main_{j}"));
        assert!(with(&named(&old.each_ref().map(String::as_str)), "F002").is_empty());

        let mut turned = JOINTS;
        turned.swap(0, 5);
        let all = named(&turned);
        let (severity, _, says) = one(&all, "F002");
        assert_eq!(severity, Severity::Error);
        assert!(says.contains("(gripper, shoulder_lift, "), "{says}");

        // one of them has another name: the others are still swapped
        turned = JOINTS;
        turned.swap(1, 2);
        turned[5] = "claw";
        assert_eq!(one(&named(&turned), "F002").0, Severity::Error);
        turned.swap(1, 2);
        assert_eq!(one(&named(&turned), "F002").0, Severity::Warning);

        let all = named(&["j1", "j2", "j3", "j4", "j5", "j6"]);
        let (severity, _, says) = one(&all, "F002");
        assert_eq!(severity, Severity::Warning);
        assert!(
            says.contains("j1, j2") && says.contains("shoulder_pan, shoulder_lift"),
            "{says}"
        );
    }

    #[test]
    fn f003_inputs_that_cannot_be_given() {
        let mut f = degrees("env");
        f.at(CONFIG)["input_features"]["observation.environment_state"] =
            json!({"type": "ENV", "shape": [3]});
        let all = on(&f, &arm());
        let (severity, _, says) = one(&all, "F003");
        assert_eq!(severity, Severity::Error);
        assert!(says.contains("observation.environment_state"), "{says}");
    }

    #[test]
    fn f004_more_than_one_moment() {
        let mut f = degrees("history");
        f.at(CONFIG)["n_obs_steps"] = json!(2);
        let all = on(&f, &arm());
        let (severity, _, says) = one(&all, "F004");
        assert_eq!(severity, Severity::Error);
        assert!(says.contains("last 2 moments"), "{says}");
        f.at(CONFIG)["type"] = json!("diffusion");
        assert!(on(&f, &arm()).iter().all(|f| f.code != "F004"));
    }

    #[test]
    fn f005_f006_the_cameras_by_the_robots_names() {
        let mut arm = arm();
        arm.cameras[1].name = "side".into();
        for f in [degrees("cams"), Fixture::smolvla("cams-renamed")] {
            let all = on(&f, &arm);
            let (severity, _, says) = one(&all, "F005");
            assert_eq!(severity, Severity::Error);
            assert!(says.contains("\"wrist\" (picked: top, side)"), "{says}");
            let (severity, _, says) = one(&all, "F006");
            assert_eq!(severity, Severity::Info);
            assert!(says.contains("\"side\""), "{says}");
        }
        arm.cameras.clear();
        let all = on(&degrees("no-cams"), &arm);
        assert_eq!(with(&all, "F005").len(), 2);
        assert!(all[0].message.contains("no camera is picked"), "{all:?}");
        // without an arm there is nothing to compare with
        assert!(with(&findings(&degrees("no-arm").open(), None), "F005").is_empty());
    }

    #[test]
    fn f007_a_camera_that_was_empty_in_training_is_not_asked_for() {
        let f = Fixture::smolvla("empty");
        let mut arm = arm();
        let all = on(&f, &arm);
        assert!(with(&all, "F005").is_empty(), "{all:?}");
        let (severity, _, says) = one(&all, "F007");
        assert_eq!(severity, Severity::Info);
        assert!(says.contains("(camera3)"), "{says}");
        // nor is it given one that happens to have the name
        arm.cameras.push(cam("camera3", 640, 480));
        assert!(one(&on(&f, &arm), "F006").2.contains("\"camera3\""));
    }

    #[test]
    fn f008_the_size_of_the_pictures() {
        let mut arm = arm();
        arm.cameras[0] = cam("top", 1280, 720);
        let mut f = degrees("size");
        let all = on(&f, &arm);
        let (severity, _, says) = one(&all, "F008");
        assert_eq!(severity, Severity::Error);
        assert_eq!(
            says,
            "It takes pictures of 640x480 as they are, and camera \"top\" gives 1280x720. Pick 640x480 for it."
        );
        // turned on its side it is another size as well
        arm.cameras[0] = cam("top", 480, 640);
        assert_eq!(with(&on(&f, &arm), "F008").len(), 1);

        // a kind that is not known
        f.at(CONFIG)["type"] = json!("next_year");
        assert_eq!(one(&on(&f, &arm), "F008").0, Severity::Warning);
        // SmolVLA resizes, and 256x256 is only its base model's
        let all = on(&Fixture::smolvla("resizes"), &arm);
        assert!(with(&all, "F008").is_empty(), "{all:?}");
    }

    #[test]
    fn f009_degrees_or_a_hundred() {
        use Units::{Degrees, Hundred};
        use UnitsGuess::{Certain, Likely, Unknown};
        let of = |f: &Fixture| units(&f.open());
        assert_eq!(of(&degrees("deg")), Certain(Degrees));
        // nothing beyond, nothing at the end
        let mut f = Fixture::act("units");
        assert_eq!(of(&f), Unknown);
        let all = on(&f, &arm());
        let (severity, _, says) = one(&all, "F009");
        assert_eq!(severity, Severity::Warning);
        assert!(says.contains("Say which"), "{says}");
        // only the leader arm went beyond
        f.set("action.max", 3, 100.659);
        assert_eq!(of(&f), Certain(Degrees));
        // which says nothing when an action is a difference
        f.at(CONFIG)["use_relative_actions"] = json!(true);
        assert_eq!(of(&f), Unknown);
        // the gripper is never in degrees
        let mut f = Fixture::act("units-gripper");
        f.set("observation.state.max", 5, 100.0);
        assert_eq!(of(&f), Unknown);

        let mut f = Fixture::hundred("hundred");
        assert_eq!(of(&f), Likely(Hundred));
        assert_eq!(one(&on(&f, &arm()), "F009").0, Severity::Info);
        // 100.03 is not the end of −100…100, only near it
        f.set("action.min", 1, -98.0);
        f.set("action.max", 2, 99.97);
        assert_eq!(of(&f), Unknown);
        f.set("observation.state.max", 2, 100.03);
        assert_eq!(of(&f), Certain(Degrees));
        // a policy's recorded action may be a little past the end, a reading never is
        let mut f = Fixture::hundred("hundred-rollouts");
        f.set("observation.state.max", 2, 100.0);
        f.set("action.max", 2, 101.3);
        assert_eq!(of(&f), Likely(Hundred));
        // an old checkpoint has the mean alone
        f.stats.retain(|key, _| key.ends_with("mean"));
        f.set("observation.state.mean", 1, 120.0);
        assert_eq!(of(&f), Certain(Degrees));
    }

    #[test]
    fn f010_a_joint_that_never_moved() {
        let mut f = degrees("still");
        f.set("observation.state.std", 4, 0.02);
        let all = on(&f, &arm());
        let (severity, joint, says) = one(&all, "F010");
        assert_eq!((severity, joint), (Severity::Warning, Some(4)));
        assert_eq!(
            says,
            "Joint 5 (wrist_roll) did not move in training. A change of only 0.2 there is 10 times what the policy is used to, and can upset all it does. Keep it at 6.6."
        );
        // not at all: LeRobot's own least is 1e-8
        f.set("observation.state.std", 4, 0.0);
        assert!(one(&on(&f, &arm()), "F010").2.contains("is 20000000 times"));
        // it moved, if only a little
        f.set("observation.state.std", 4, 0.1);
        assert!(with(&on(&f, &arm()), "F010").is_empty());
        // what it is not sent does not matter
        f.set("action.std", 4, 0.0);
        assert!(with(&on(&f, &arm()), "F010").is_empty());

        // scaled by its range instead
        let how = |f: &mut Fixture, to: &str| {
            f.at(PRE)["steps"][3]["config"]["norm_map"]["STATE"] = json!(to);
        };
        f.set("observation.state.min", 4, 6.5);
        f.set("observation.state.max", 4, 6.6);
        assert!(with(&on(&f, &arm()), "F010").is_empty());
        how(&mut f, "MIN_MAX");
        assert!(one(&on(&f, &arm()), "F010").2.contains("is 4.0 times"));
        how(&mut f, "QUANTILES");
        assert!(with(&on(&f, &arm()), "F010").is_empty());
        f.stats.insert("observation.state.q01".into(), vec![0.0; 6]);
        f.stats.insert(
            "observation.state.q99".into(),
            vec![50.0, 50.0, 50.0, 50.0, 0.01, 50.0],
        );
        assert!(one(&on(&f, &arm()), "F010").2.contains("is 40 times"));
        how(&mut f, "IDENTITY");
        assert!(with(&on(&f, &arm()), "F010").is_empty());
    }

    #[test]
    fn f011_actions_past_the_limits() {
        let mut f = degrees("limits");
        f.set("action.min", 1, -105.93);
        f.set("observation.state.min", 1, -104.5);
        // less than one unit past
        f.set("action.max", 3, 95.9);
        f.set("observation.state.max", 3, 95.9);
        let all = on(&f, &arm());
        // by as much as two arms' calibrations differ
        let (severity, joint, says) = one(&all, "F011");
        assert_eq!((severity, joint), (Severity::Info, Some(1)));
        assert_eq!(
            says,
            "In training joint 2 (shoulder_lift) was sent down to -105.9° and got to -104.5°, and this arm goes no further than -100.5°."
        );
        // up as well, where the arm did not follow
        f.set("action.max", 1, 104.0);
        let all = on(&f, &arm());
        let (_, _, says) = one(&all, "F011");
        assert!(
            says.contains(
                "; up to 104.0° and got to 44.3°, and this arm goes no further than 100.5°"
            ),
            "{says}"
        );
        // the arm itself got 10 past, and a little more
        for (got, is) in [(-110.4, Severity::Info), (-110.6, Severity::Warning)] {
            f.set("observation.state.min", 1, got);
            assert_eq!(one(&on(&f, &arm()), "F011").0, is, "{got}");
        }
        // differences are no positions
        f.at(CONFIG)["use_relative_actions"] = json!(true);
        assert!(with(&on(&f, &arm()), "F011").is_empty());
    }

    #[test]
    fn f019_a_joint_that_did_not_follow() {
        // a real one: anondownloader/so101_push_dp_model
        let mut f = degrees("slipped");
        let joint = |f: &mut Fixture, sent: (f64, f64), read: (f64, f64)| {
            f.set("action.min", 4, sent.0);
            f.set("action.max", 4, sent.1);
            f.set("observation.state.min", 4, read.0);
            f.set("observation.state.max", 4, read.1);
        };
        joint(&mut f, (-54.9, 121.1), (185.6, 190.5));
        let all = on(&f, &arm());
        let (severity, at, says) = one(&all, "F019");
        assert_eq!((severity, at), (Severity::Warning, Some(4)));
        assert!(
            says.starts_with("In training joint 5 (wrist_roll) was sent -55 to 121 and read 186 to 190: it did not follow"),
            "{says}"
        );
        // it is known without an arm, and differences are no positions
        assert_eq!(with(&findings(&f.open(), None), "F019").len(), 1);
        f.at(CONFIG)["use_relative_actions"] = json!(true);
        assert!(with(&on(&f, &arm()), "F019").is_empty());
        f.at(CONFIG)["use_relative_actions"] = json!(false);
        for (sent, read, is) in [
            ((-50.0, 50.0), (0.0, 10.0), 1),   // it stood
            ((-50.0, 50.0), (-10.0, 60.0), 0), // it lagged, or was pushed
            ((-50.0, 50.0), (60.0, 140.0), 1), // it moved, but somewhere else
            ((0.0, 5.0), (12.0, 12.5), 0),     // nothing much was asked of it
        ] {
            joint(&mut f, sent, read);
            assert_eq!(with(&on(&f, &arm()), "F019").len(), is, "{sent:?} {read:?}");
        }
    }

    #[test]
    fn f011_only_the_leader_went_past() {
        // a real one: it pressed down on something
        let mut f = degrees("pressed");
        f.set("action.max", 3, 106.0);
        let all = on(&f, &arm());
        let (severity, joint, says) = one(&all, "F011");
        assert_eq!((severity, joint), (Severity::Info, Some(3)));
        assert_eq!(
            says,
            "In training joint 4 (wrist_flex) was sent up to 106.0° and got to 80.3°, and this arm goes no further than 95.0°."
        );
        // where the arm got is not known
        f.stats.remove("observation.state.max");
        assert_eq!(one(&on(&f, &arm()), "F011").0, Severity::Warning);
    }

    #[test]
    fn f012_the_arm_is_where_the_policy_never_was() {
        let f = degrees("start");
        let mut arm = arm();
        arm.now = Some(vec![10.0, -101.0, 97.0, 60.0, 5.0, 0.0]);
        let all = on(&f, &arm);
        let (severity, joint, says) = one(&all, "F012");
        assert_eq!((severity, joint), (Severity::Warning, Some(2)));
        assert_eq!(
            says,
            "Joint 3 (elbow_flex) is at 97.0°, and in training it was always between -22.1° and 88.2°: bring it in there first."
        );
        // the gripper's are parts of its opening, and -100 to 100 has no name
        arm.units = Units::Hundred;
        arm.now = Some(vec![10.0, -101.0, 97.0, 60.0, 5.0, 90.0]);
        let all = on(&f, &arm);
        let says: Vec<_> = with(&all, "F012")
            .iter()
            .map(|f| f.message.clone())
            .collect();
        assert!(says[0].contains("is at 97.0, and"), "{says:?}");
        assert!(says[1].contains("(gripper) is at 90.0 %, and"), "{says:?}");
        arm.now = None;
        assert!(with(&on(&f, &arm), "F012").is_empty());
    }

    #[test]
    fn outside_the_training_range_by_joint() {
        let c = Fixture::act("outside-range").open();
        let outside = |c: &Checkpoint, now: &[f64]| outside(&seen(c), now).collect::<Vec<_>>();
        let inside = [10.0, -30.0, 40.0, 60.0, 5.0, 5.0];
        assert_eq!(outside(&c, &inside), []);
        // 1.9 past the top is not counted, 10 below the bottom is
        let now = [58.5, -86.44, 40.0, 60.0, 5.0, 5.0];
        let out = outside(&c, &now);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, 1);
        assert!((out[0].1 - 10.0).abs() < 1e-3, "{out:?}");
        let up = outside(&c, &[60.659, -30.0, 40.0, 60.0, 5.0, 5.0]);
        assert!(up[0].0 == 0 && (up[0].1 - 4.0).abs() < 1e-3, "{up:?}");
        // a reading of another length, or none, or damaged
        assert_eq!(outside(&c, &[]), []);
        assert_eq!(outside(&c, &[f64::NAN; 9]), []);
        let mut f = Fixture::act("outside-none");
        f.stats.clear();
        assert_eq!(outside(&f.open(), &now), []);
    }

    #[test]
    fn f013_the_two_files_do_not_agree() {
        let mut f = degrees("disagree");
        let mut mean = f.stats["action.mean"].clone();
        // rounding is no difference
        mean[2] += 0.001;
        f.stats_after.insert("action.mean".into(), mean.clone());
        assert!(with(&on(&f, &arm()), "F013").is_empty());
        mean[1] = 30.0;
        f.stats_after.insert("action.mean".into(), mean);
        let all = on(&f, &arm());
        let (severity, joint, says) = one(&all, "F013");
        assert_eq!((severity, joint), (Severity::Warning, Some(1)));
        assert!(
            says.contains("joint 2 (shoulder_lift): -25.91 in the preprocessor's, 30.00 in"),
            "{says}"
        );
    }

    #[test]
    fn f014_a_base_model() {
        let mut f = Fixture::smolvla("base-model");
        f.stats = [("so100.buffer.action.mean".to_string(), vec![1.0; 6])].into();
        let all = on(&f, &arm());
        let (severity, _, says) = one(&all, "F014");
        assert_eq!(severity, Severity::Error);
        assert!(says.contains("turn its output into positions"), "{says}");
        // it is not run, so what it was trained in does not matter
        assert!(with(&all, "F009").is_empty());

        // pi0_base has room for 32 numbers: that is no other robot
        f.at(CONFIG)["output_features"]["action"]["shape"] = json!([32]);
        let all = on(&f, &arm());
        assert!(
            with(&all, "F001").is_empty() && with(&all, "F014").len() == 1,
            "{all:?}"
        );

        // some of them, and not the ones it scales with
        for (what, lacks) in [("std", true), ("mean", true), ("min", false)] {
            let mut f = degrees("no-row");
            f.stats.remove(&format!("observation.state.{what}"));
            assert_eq!(
                with(&on(&f, &arm()), "F014").len(),
                usize::from(lacks),
                "{what}"
            );
        }

        // the state's alone
        let mut f = degrees("no-state");
        f.stats
            .retain(|key, _| !key.starts_with("observation.state"));
        assert!(
            one(&on(&f, &arm()), "F014")
                .2
                .contains("read the arm's position")
        );
        // one that does not scale it needs none
        f.at(PRE)["steps"][3]["config"]["norm_map"]["STATE"] = json!("IDENTITY");
        assert!(with(&on(&f, &arm()), "F014").is_empty());
        // nor one that does not read it
        let mut f = degrees("blind");
        f.stats
            .retain(|key, _| !key.starts_with("observation.state"));
        let inputs = f.at(CONFIG)["input_features"].as_object_mut().unwrap();
        inputs.remove("observation.state");
        assert!(with(&on(&f, &arm()), "F014").is_empty());
    }

    #[test]
    fn f015_an_adapter() {
        let mut c = degrees("adapter-fit").open();
        c.adapter = true;
        let mut of = |base: Option<&str>| {
            c.base = base.map(String::from);
            let all = findings(&c, None);
            let (severity, _, says) = one(&all, "F015");
            (severity, says.to_string())
        };
        let (severity, says) = of(Some("lerobot/smolvla_base"));
        assert_eq!(severity, Severity::Info);
        assert!(says.contains("(lerobot/smolvla_base)"), "{says}");
        assert_eq!(of(None).0, Severity::Error);
        // a directory of the computer it was trained on
        let (severity, says) = of(Some("/no/such/base"));
        assert_eq!(severity, Severity::Error);
        assert!(says.contains("/no/such/base"), "{says}");
        assert_eq!(of(Some("outputs/train/base")).0, Severity::Error);
        for gone in [
            "/no-such-base",
            "./base",
            "../base",
            "C:\\models\\base",
            "D:/base",
        ] {
            assert_eq!(of(Some(gone)).0, Severity::Error, "{gone}");
        }
        let here = std::env::temp_dir();
        assert_eq!(of(here.to_str()).0, Severity::Info);
    }

    #[test]
    fn f016_the_rate() {
        let mut f = degrees("rate");
        let all = on(&f, &arm());
        let (severity, _, says) = one(&all, "F016");
        assert_eq!(severity, Severity::Info);
        assert!(says.contains("someone/red_cube"), "{says}");
        f.at(CONFIG)["fps"] = json!(30.0);
        assert!(with(&on(&f, &arm()), "F016").is_empty());
    }

    #[test]
    fn f017_no_weights() {
        let mut c = degrees("weights").open();
        c.weights.clear();
        let all = findings(&c, None);
        let (severity, _, says) = one(&all, "F017");
        assert_eq!(severity, Severity::Error);
        assert!(says.contains("(model.safetensors)"), "{says}");
    }

    #[test]
    fn numbers_of_odd_lengths_do_no_harm() {
        let mut f = degrees("odd");
        f.stats.insert("observation.state.max".into(), vec![1.0; 2]);
        f.stats.insert("action.max".into(), vec![500.0; 9]);
        f.stats
            .insert("observation.state.std".into(), vec![0.0; 40]);
        let mut arm = arm();
        arm.limits.truncate(3);
        arm.now = Some(vec![-900.0; 1]);
        assert!(!on(&f, &arm).is_empty());
    }
}
