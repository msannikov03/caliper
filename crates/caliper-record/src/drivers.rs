//! Who drove the arm in each take: `meta/caliper_drivers.json`.
//!
//! A take can have more than one driver: a policy that is taken over by a
//! person at the leader, say, and those rows are the corrections worth training
//! on. The rows' own columns stay as they are, so that datasets from before go
//! on, and a take is found by its number, which survives every edit of the
//! dataset (see [`crate::session`]).

use crate::Error;
use crate::align::{Aligned, Events};
use crate::take::write_whole;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Dataset-relative path of the drivers file.
pub const DRIVERS_FILE: &str = "meta/caliper_drivers.json";

/// From this row of the take on (its `frame_index`), this one drove.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct From {
    pub row: usize,
    /// As the arm's side said it; null: it did not say.
    pub driver: Value,
}

/// Who drove in one take.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Driven {
    /// `caliper.timing`'s first two numbers in the take's rows.
    pub session: usize,
    pub take: u64,
    pub drivers: Vec<From>,
}

/// Every take of the dataset at `root` whose driver is known.
pub fn read(root: &Path) -> Result<Vec<Driven>, Error> {
    match fs::read(root.join(DRIVERS_FILE)) {
        Ok(text) => Ok(serde_json::from_slice(&text)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

/// Whose goal each of the rows shows, where that changes.
pub(crate) fn of_rows(events: &Events, aligned: &Aligned) -> Vec<From> {
    let mut out: Vec<From> = Vec::new();
    for (row, r) in aligned.rows.iter().enumerate() {
        let n = events.drivers.partition_point(|(goal, _)| *goal <= r.goal);
        let driver = n
            .checked_sub(1)
            .map_or(Value::Null, |i| events.drivers[i].1.clone());
        if out.last().is_none_or(|f| f.driver != driver) {
            out.push(From { row, driver });
        }
    }
    out
}

/// Write down who drove in `take`; nothing if nobody said.
pub(crate) fn write(
    root: &Path,
    session: usize,
    take: u64,
    drivers: Vec<From>,
) -> Result<(), Error> {
    if drivers.iter().all(|f| f.driver.is_null()) {
        return Ok(());
    }
    let mut all = read(root)?;
    // (one whose saving was cut off is saved again)
    all.retain(|d| (d.session, d.take) != (session, take));
    all.push(Driven {
        session,
        take,
        drivers,
    });
    write_whole(&root.join(DRIVERS_FILE), &serde_json::to_vec_pretty(&all)?)?;
    Ok(())
}
