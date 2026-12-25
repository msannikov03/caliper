//! What an arm did, as it did it, for whoever writes it down.

use std::time::Instant;

/// One thing that happened on the arm's bus, in raw steps, joint order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArmEvent {
    /// Every servo's position. The bus was asked at `asked` and had answered at
    /// `got`: the arm was there somewhere in between.
    Reading {
        asked: Instant,
        got: Instant,
        raw: [i64; 6],
    },
    /// The arm was given `raw`: what went over the wire, after every limit and
    /// rounded to the servos' steps. `requested` is what was asked for before
    /// any limit, rounded alike.
    Goal {
        sent: Instant,
        raw: [i64; 6],
        requested: [i64; 6],
    },
    /// The arm holds no goal that is known: it is limp, wholly or in part, or a
    /// write that should have held it did not go through.
    NoGoal,
}

/// Who is told, on the thread that drives the arm: it must return at once.
pub(super) type Watch = Box<dyn FnMut(ArmEvent) + Send>;

/// The backend's record of the goal the arm holds, and who is told of it.
#[derive(Default)]
pub(super) struct Watched {
    watch: Option<Watch>,
    /// The last goal event, while the arm holds it.
    holds: Option<ArmEvent>,
}

impl Watched {
    /// Tell `watch` from now on, beginning with the goal the arm holds.
    pub(super) fn set(&mut self, watch: Option<Watch>) {
        self.watch = watch;
        let now = self.holds.unwrap_or(ArmEvent::NoGoal);
        self.tell(now);
    }

    pub(super) fn reading(&mut self, asked: Instant, raw: [i64; 6]) {
        let got = Instant::now();
        self.tell(ArmEvent::Reading { asked, got, raw });
    }

    pub(super) fn goal(&mut self, raw: [i64; 6], requested: [i64; 6]) {
        let goal = ArmEvent::Goal {
            sent: Instant::now(),
            raw,
            requested,
        };
        self.holds = Some(goal);
        self.tell(goal);
    }

    pub(super) fn no_goal(&mut self) {
        if self.holds.take().is_some() {
            self.tell(ArmEvent::NoGoal);
        }
    }

    fn tell(&mut self, e: ArmEvent) {
        if let Some(w) = &mut self.watch {
            w(e);
        }
    }
}
