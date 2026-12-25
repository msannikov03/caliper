//! The video file, read back by somebody else's decoder (ffmpeg): every
//! picture in its place, at its time, in its colours, from any point.

use caliper_camera::{Camera, Format, VirtualCamera, read_number};
use caliper_record::encode::{decode, encode};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

const SIZE: (usize, usize) = (320, 240);
const PICTURES: usize = 45;

fn run(program: &str, args: &[&str]) -> Vec<u8> {
    let out = Command::new(program).args(args).output().unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && said.is_empty(), "{program}: {said}");
    out.stdout
}

/// The numbers the pictures of `file` show, from second `from` on.
fn numbers(file: &Path, from: f64) -> Vec<u32> {
    frames(file, from)
        .iter()
        .map(|f| read_number(f, SIZE.0 as u32, SIZE.1 as u32).expect("a number"))
        .collect()
}

fn frames(file: &Path, from: f64) -> Vec<Vec<u8>> {
    let (from, file) = (from.to_string(), file.to_str().unwrap());
    let raw = run(
        "ffmpeg",
        &[
            "-v", "warning", "-ss", &from, "-i", file, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
    );
    raw.chunks(SIZE.0 * SIZE.1 * 3)
        .map(<[u8]>::to_vec)
        .collect()
}

#[test]
fn ffmpeg_reads_every_picture_where_it_belongs() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        let must = cfg!(target_os = "linux") && std::env::var_os("CI").is_some();
        assert!(!must, "the Linux CI job has to have ffmpeg");
        eprintln!("skipped: no ffmpeg here");
        return;
    }
    let format = Format {
        width: SIZE.0 as u32,
        height: SIZE.1 as u32,
        fps: 60,
    };
    let mut camera = VirtualCamera::open("virtual:0", format, &[]).unwrap();
    let jpegs: Vec<Vec<u8>> = (0..PICTURES)
        .map(|_| camera.next(Duration::from_secs(1)).unwrap().jpeg.to_vec())
        .collect();
    let first = {
        let rgb = decode(&jpegs[0], SIZE.0, SIZE.1).unwrap();
        read_number(&rgb, format.width, format.height).unwrap()
    };
    let dir = std::env::temp_dir().join(format!("caliper-video-{}", std::process::id()));
    let file = dir.join("chunk-000/file-000.mp4");
    let stats = encode(jpegs.iter().map(|j| Ok(j.clone())), SIZE, 30, &file, 4).unwrap();
    assert_eq!(stats.count, [PICTURES as u64]);
    // of every picture, to the last
    let all: Vec<u8> = jpegs
        .iter()
        .flat_map(|j| decode(j, SIZE.0, SIZE.1).unwrap())
        .collect();
    for c in 0..3 {
        let of = || all.iter().skip(c).step_by(3).map(|v| f64::from(*v) / 255.0);
        let mean = of().sum::<f64>() / (all.len() / 3) as f64;
        assert!((stats.mean[c] - mean).abs() < 1e-9, "{c}: {mean} {stats:?}");
        let max = of().fold(0.0, f64::max);
        assert!((stats.max[c] - max).abs() < 1e-9, "{c}: {max} {stats:?}");
    }
    assert!(!dir.join("chunk-000/file-000.mp4.partial").exists());

    // all of them, and from the middle: a training run jumps about
    let want: Vec<u32> = (first..).take(PICTURES).collect();
    assert_eq!(numbers(&file, 0.0), want);
    for k in [1, 2, 7, 20, 43] {
        // (as LeRobot asks: the time of picture k, to the nearest)
        assert_eq!(
            numbers(&file, k as f64 / 30.0 - 0.001),
            want[k..],
            "from {k}"
        );
    }

    // what a dataset's info.json says of it, and each picture's exact time
    let probe = |what: &str| {
        let args = ["-v", "error", "-of", "csv=p=0", "-show_entries", what];
        let out = run("ffprobe", &[&args[..], &[file.to_str().unwrap()]].concat());
        String::from_utf8(out).unwrap()
    };
    let what =
        "stream=codec_name,width,height,pix_fmt,color_range,color_space,r_frame_rate,nb_frames";
    assert_eq!(
        probe(what).trim(),
        "av1,320,240,yuv420p,tv,smpte170m,30/1,45"
    );
    let times = probe("packet=pts_time");
    let times: Vec<f64> = times
        .lines()
        .map(|l| l.trim_matches(',').parse().unwrap())
        .collect();
    assert_eq!(times.len(), PICTURES);
    for (k, t) in times.iter().enumerate() {
        assert!((t - k as f64 / 30.0).abs() < 1e-5, "{k}: {t}");
    }

    // colours: a mean error the eye does not see, and no shift of any channel
    let back = &frames(&file, 0.0)[10];
    let shot = decode(&jpegs[10], SIZE.0, SIZE.1).unwrap();
    for c in 0..3 {
        let of = |v: &[u8]| {
            v.iter()
                .skip(c)
                .step_by(3)
                .map(|x| f64::from(*x))
                .collect::<Vec<_>>()
        };
        let (a, b) = (of(&shot), of(back));
        let n = a.len() as f64;
        let shift = a.iter().zip(&b).map(|(a, b)| b - a).sum::<f64>() / n;
        let error = a.iter().zip(&b).map(|(a, b)| (b - a).abs()).sum::<f64>() / n;
        assert!(
            shift.abs() < 1.5 && error < 4.0,
            "channel {c}: {shift:.2} {error:.2}"
        );
    }
}
