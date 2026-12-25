//! `caliper policy check`: what a trained LeRobot policy is, and what there is to say about
//! running it on an SO-101, before anything runs.

use std::fmt::Write;

use caliper_policy::checkpoint::Checkpoint;
use caliper_policy::fit::{Finding, Severity, Units, UnitsGuess, findings, units};

pub fn check_json(c: &Checkpoint) -> serde_json::Value {
    serde_json::json!({
        "checkpoint": c,
        "units": units(c),
        "findings": findings(c, None),
    })
}

pub fn check_text(c: &Checkpoint) -> String {
    let mut s = format!("policy check — {}\n", c.dir.display());
    let _ = write!(s, "{}", c.kind);
    if let Some(dataset) = &c.trained_on {
        let _ = write!(s, ", trained on {dataset}");
    }
    if let Some(steps) = c.train_steps {
        let _ = write!(s, ", {steps} steps");
    }
    let _ = writeln!(s, "\n  takes: {}", takes(c));
    let _ = writeln!(s, "  gives: {}", gives(c));
    let _ = writeln!(
        s,
        "  units: {}",
        match units(c) {
            UnitsGuess::Certain(Units::Degrees) => "degrees",
            UnitsGuess::Likely(Units::Degrees) => "degrees, most likely",
            UnitsGuess::Certain(Units::Hundred) => "-100 to 100",
            UnitsGuess::Likely(Units::Hundred) => "-100 to 100, most likely",
            UnitsGuess::Unknown => "not known",
        }
    );

    if let Some(fps) = c.fps {
        let _ = writeln!(s, "  rate: {fps} actions a second");
    }

    let findings = findings(c, None);
    let grouped = [
        (Severity::Error, "ERROR"),
        (Severity::Warning, "WARNING"),
        (Severity::Info, "INFO"),
    ];
    for (severity, name) in grouped {
        let group: Vec<&Finding> = (findings.iter())
            .filter(|f| f.severity == severity)
            .collect();
        if !group.is_empty() {
            let _ = writeln!(s, "\n{name} ({})", group.len());
        }
        for f in group {
            let _ = writeln!(s, "  [{}] {}", f.code, f.message);
        }
    }
    let _ = writeln!(
        s,
        "\n{}",
        match findings.first().map(|f| f.severity) {
            Some(Severity::Error) => "It cannot be run like this.",
            Some(Severity::Warning) => "Read the warnings before you run it on an SO-101.",
            _ => "Nothing here speaks against running it on an SO-101 with these cameras.",
        }
    );
    s
}

fn takes(c: &Checkpoint) -> String {
    let mut all = Vec::new();
    if let Some(n) = c.state {
        all.push(format!("the arm's position ({n} numbers)"));
    }
    for cam in c.cameras.iter().filter(|cam| !cam.empty) {
        all.push(match c.resizes {
            Some(true) => format!("camera \"{}\" (any size)", cam.robot),
            _ => format!("camera \"{}\" ({}x{})", cam.robot, cam.width, cam.height),
        });
    }
    all.extend(c.others.iter().cloned());
    if c.takes_task {
        all.push("a text that says what to do".into());
    }
    all.join(", ")
}

fn gives(c: &Checkpoint) -> String {
    let used = match c.steps < c.chunk {
        true => format!(", of which it uses {}", c.steps),
        false => String::new(),
    };
    let relative = match c.relative {
        true => ", relative to where the arm is",
        false => "",
    };
    format!("{} actions at a time{used}{relative}", c.chunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use caliper_policy::checkpoint::{CameraInput, Stats};

    fn camera(robot: &str, input: &str, empty: bool) -> CameraInput {
        CameraInput {
            robot: robot.into(),
            input: format!("observation.images.{input}"),
            width: 256,
            height: 256,
            renamed: robot != input,
            empty,
        }
    }

    fn smolvla() -> Checkpoint {
        let stats = Stats {
            mean: Some(vec![0.0; 6]),
            std: Some(vec![20.0; 6]),
            min: Some(vec![-103.0; 6]),
            max: Some(vec![50.0; 6]),
            ..Stats::default()
        };
        Checkpoint {
            dir: "/policies/cubes".into(),
            kind: "smolvla".into(),
            chunk: 50,
            steps: 10,
            history: 1,
            state: Some(6),
            action: 6,
            names: None,
            cameras: vec![
                camera("top", "camera1", false),
                camera("camera3", "camera3", true),
            ],
            others: vec![],
            takes_task: true,
            relative: false,
            adapter: false,
            base: None,
            resizes: Some(true),
            state_stats: Some(stats.clone()),
            action_stats: Some(stats.clone()),
            action_stats_in: Some(stats),
            norm: [("STATE".into(), "MEAN_STD".into())].into(),
            trained_on: Some("someone/cubes".into()),
            trained_in: None,
            train_steps: Some(40000),
            fps: None,
            weights: vec!["/policies/cubes/model.safetensors".into()],
        }
    }

    #[test]
    fn the_text_says_what_it_is_and_what_is_wrong() {
        let mut c = smolvla();
        let text = check_text(&c);
        for line in [
            "policy check — /policies/cubes\nsmolvla, trained on someone/cubes, 40000 steps\n",
            "  takes: the arm's position (6 numbers), camera \"top\" (any size), a text that says what to do\n",
            "  gives: 50 actions at a time, of which it uses 10\n",
            "  units: degrees\n",
            "\nINFO (2)\n  [F007] ",
            "\nNothing here speaks against running it on an SO-101 with these cameras.\n",
        ] {
            assert!(text.contains(line), "{line:?} in\n{text}");
        }
        assert!(
            !text.contains("ERROR") && !text.contains("WARNING"),
            "{text}"
        );

        c.state_stats.as_mut().unwrap().std = Some(vec![0.01; 6]);
        assert!(check_text(&c).contains("\nWARNING (6)\n  [F010] joint 1 (shoulder_pan)"));
        assert!(check_text(&c).ends_with("\nRead the warnings before you run it on an SO-101.\n"));
        c.history = 2;
        let text = check_text(&c);
        assert!(text.contains("\nERROR (1)\n  [F004] "), "{text}");
        assert!(text.ends_with("It cannot be run like this.\n"), "{text}");
    }

    #[test]
    fn the_json_has_the_checkpoint_and_the_findings() {
        let json = check_json(&smolvla());
        assert_eq!(json["checkpoint"]["cameras"][0]["robot"], "top");
        assert_eq!(json["units"]["Certain"], "Degrees");
        assert_eq!(json["findings"][0]["code"], "F007");
        assert_eq!(json["findings"][0]["severity"], "Info");
    }
}
