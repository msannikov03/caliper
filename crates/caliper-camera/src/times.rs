//! A driver's frame times on [`Instant`]'s clock.

use std::time::{Duration, Instant};

/// Moves the times of one camera's frames from the clock that its driver reads.
///
/// On Linux (`CLOCK_MONOTONIC`) and macOS (`mach_absolute_time`) that is the very clock behind
/// `Instant`, which only does not tell its number. So the two are compared once, for all frames. A
/// comparison for each frame would add to its time whatever happens between the two readings, which
/// on a busy computer is enough to put a frame before the previous one.
pub(crate) struct Times {
    /// One moment on both clocks.
    same: (Instant, Duration),
    last: Option<Instant>,
}

impl Times {
    /// `driver` reads the driver's clock.
    pub fn new(mut driver: impl FnMut() -> Duration) -> Self {
        let readings = (0..10).map(|_| (Instant::now(), driver(), Instant::now()));
        Self {
            same: closest(readings),
            last: None,
        }
    }

    /// When the driver got a frame, by its `stamp`. Without a usable one (`None`, or a time that
    /// has not come yet) that is `now`, the moment we got it. Never earlier than the frame before.
    pub fn taken(&mut self, stamp: Option<Duration>, now: Instant) -> Instant {
        let (instant, driver) = self.same;
        let taken = stamp.and_then(|stamp| match stamp.checked_sub(driver) {
            Some(since) => instant.checked_add(since),
            None => instant.checked_sub(driver - stamp),
        });
        let taken = taken.filter(|taken| *taken <= now).unwrap_or(now);
        let taken = self.last.map_or(taken, |last| last.max(taken));
        self.last = Some(taken);
        taken
    }
}

/// From readings of (ours, the driver's, ours again), the one with the least time in between: the
/// program may be interrupted there, but hardly every time.
fn closest(readings: impl Iterator<Item = (Instant, Duration, Instant)>) -> (Instant, Duration) {
    let (before, driver, after) = readings
        .min_by_key(|(before, _, after)| *after - *before)
        .expect("there are ten");
    (before + (after - before) / 2, driver)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    /// The driver's clock says 100 s at the moment returned.
    fn times() -> (Times, Instant) {
        let start = Instant::now();
        let same = (start, 100_000 * MS);
        (Times { same, last: None }, start)
    }

    #[test]
    fn an_interrupted_reading_is_not_used() {
        let start = Instant::now();
        let at = |ms: u32| start + ms * MS;
        // The driver's clock is 100 s ahead; the first and last readings were held up.
        let readings = [
            (at(0), 100_040 * MS, at(41)),
            (at(50), 100_051 * MS, at(52)),
            (at(60), 100_061 * MS, at(90)),
        ];
        assert_eq!(closest(readings.into_iter()), (at(51), 100_051 * MS));
    }

    #[test]
    fn a_frame_has_the_drivers_time_however_late_it_is_read() {
        let (mut times, start) = times();
        let stamps = [99_950, 99_983, 100_017, 100_050].map(|ms| Some(ms * MS));
        let reads = [0, 200, 201, 900].map(|ms| start + ms * MS);
        let taken: Vec<_> = stamps
            .into_iter()
            .zip(reads)
            .map(|(stamp, now)| times.taken(stamp, now))
            .collect();
        let expected = [
            start - 50 * MS,
            start - 17 * MS,
            start + 17 * MS,
            start + 50 * MS,
        ];
        assert_eq!(taken, expected);
    }

    #[test]
    fn a_frame_without_a_usable_time_has_that_of_its_arrival() {
        let (mut times, start) = times();
        assert_eq!(times.taken(None, start + MS), start + MS);
        let later = Some(100_003 * MS);
        assert_eq!(times.taken(later, start + 2 * MS), start + 2 * MS);
        assert_eq!(
            times.taken(Some(Duration::MAX), start + 4 * MS),
            start + 4 * MS
        );
    }

    #[test]
    fn no_frame_is_earlier_than_the_one_before() {
        let (mut times, start) = times();
        let now = start + 500 * MS;
        assert_eq!(times.taken(Some(100_100 * MS), now), start + 100 * MS);
        // The driver's clock steps back, and then goes on.
        assert_eq!(times.taken(Some(100_090 * MS), now), start + 100 * MS);
        assert_eq!(times.taken(Some(100_133 * MS), now), start + 133 * MS);
        // One frame without a time was read late, those behind it have theirs again.
        assert_eq!(times.taken(None, now), now);
        assert_eq!(times.taken(Some(100_200 * MS), now + MS), now);
    }

    /// With the real clock: `Instant` moved by a known amount stands in for the driver's.
    #[test]
    fn the_two_clocks_are_compared_to_well_under_a_frame() {
        let start = Instant::now();
        let mut times = Times::new(|| start.elapsed() + 100_000 * MS);
        let (stamp, now) = (start.elapsed() + 100_000 * MS, Instant::now());
        let off = now - times.taken(Some(stamp), now);
        assert!(off < 5 * MS, "{off:?}");
    }
}
