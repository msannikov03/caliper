//! Lists the cameras, or opens some and measures them:
//!
//! ```text
//! cargo run -p caliper-camera --example cams                                      # list
//! cargo run -p caliper-camera --example cams -- <id> [640x480@30] [seconds]
//! cargo run -p caliper-camera --example cams -- <id> <id> [640x480@30] [seconds]  # together
//! ```
//!
//! Pull a cable while it runs: it says so, and goes on when the camera is back. The last frame of
//! each camera is written to the system's directory for temporary files.

use std::time::{Duration, Instant};

use caliper_camera::{Camera, CameraError, CameraInfo, Format, Image, list, list_virtual, open};

fn main() {
    let mut ids = Vec::new();
    let mut format = Format {
        width: 640,
        height: 480,
        fps: 30,
    };
    let mut seconds = 5;
    for argument in std::env::args().skip(1) {
        if let Ok(parsed) = argument.parse() {
            format = parsed;
        } else if let Ok(parsed) = argument.parse() {
            seconds = parsed;
        } else {
            ids.push(argument);
        }
    }
    if ids.is_empty() {
        print_list();
        return;
    }
    let end = Instant::now() + Duration::from_secs(seconds);
    let threads: Vec<_> = ids
        .into_iter()
        .map(|id| std::thread::spawn(move || watch(&id, format, end)))
        .collect();
    let mut failed = false;
    for thread in threads {
        if let Err(error) = thread.join().unwrap() {
            eprintln!("{error}");
            failed = true;
        }
    }
    std::process::exit(failed.into());
}

fn print_list() {
    match list() {
        Ok(cameras) if cameras.is_empty() => println!("No cameras connected."),
        Ok(cameras) => cameras.iter().for_each(print_info),
        Err(error) => println!("{error}"),
    }
    list_virtual().iter().for_each(print_info);
}

fn print_info(info: &CameraInfo) {
    let formats: Vec<_> = info.formats.iter().map(Format::to_string).collect();
    println!("{}\n  id: {}\n  {}", info.name, info.id, formats.join(" "));
}

/// Reads one camera until `end`, and opens it again when it was unplugged and is back.
fn watch(id: &str, format: Format, end: Instant) -> Result<(), CameraError> {
    let start = Instant::now();
    let mut opened_before = false;
    loop {
        match open(id, format) {
            Ok(camera) => {
                println!("{:7.3} s  {id}: open", start.elapsed().as_secs_f64());
                opened_before = true;
                match measure(camera, end) {
                    Err(CameraError::Gone { camera }) => {
                        println!("{:7.3} s  {camera}: gone", start.elapsed().as_secs_f64());
                    }
                    other => return other,
                }
            }
            Err(CameraError::Gone { .. }) if opened_before && Instant::now() < end => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(error) => return Err(error),
        }
    }
}

/// Reads until `end` or an error that ends the camera, then prints what came.
fn measure(mut camera: Box<dyn Camera>, end: Instant) -> Result<(), CameraError> {
    let opened = Instant::now();
    let mut frames = Vec::new();
    let mut last = None;
    let mut bad = 0;
    let result = loop {
        if Instant::now() >= end {
            break Ok(());
        }
        match camera.next(Duration::from_secs(1)) {
            Ok(image) => {
                frames.push(Seen {
                    taken: image.taken,
                    age: image.taken.elapsed(),
                    seq: image.seq,
                    size: image.jpeg.len(),
                });
                last = Some(image);
            }
            Err(error) if error.can_go_on() => {
                println!("  {error}");
                bad += 1;
            }
            Err(error) => break Err(error),
        }
    };
    println!("{} at {}", camera.info().name, camera.format());
    if let Some(last) = last {
        report(&frames, opened, bad);
        let file = camera
            .info()
            .id
            .replace(|c: char| !c.is_ascii_alphanumeric(), "-");
        let file = std::env::temp_dir().join(format!("caliper-camera-{file}.jpg"));
        match save(&last, &file) {
            Ok(()) => println!("  last frame: {}", file.display()),
            Err(error) => println!("  last frame not written: {error}"),
        }
    } else {
        println!("  no frames");
    }
    result
}

fn save(image: &Image, file: &std::path::Path) -> std::io::Result<()> {
    std::fs::write(file, &image.jpeg)
}

struct Seen {
    taken: Instant,
    age: Duration,
    seq: u64,
    size: usize,
}

fn report(frames: &[Seen], opened: Instant, bad: usize) {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let (first, last) = (&frames[0], &frames[frames.len() - 1]);
    let time = (last.taken - first.taken).as_secs_f64();
    let steps = || frames.windows(2).map(|w| w[1].taken - w[0].taken);
    let lost: u64 = frames
        .windows(2)
        .map(|w| (w[1].seq - w[0].seq).saturating_sub(1))
        .sum();
    let mut ages: Vec<_> = frames.iter().map(|f| f.age).collect();
    ages.sort();
    println!(
        "  first frame: {:.0} ms after opening, number {}",
        ms(first.taken.saturating_duration_since(opened)),
        first.seq
    );
    println!(
        "  {} frames in {time:.1} s: {:.3} per second",
        frames.len(),
        (frames.len() - 1) as f64 / time
    );
    println!(
        "  between frames: {:.1} to {:.1} ms",
        ms(steps().min().unwrap_or_default()),
        ms(steps().max().unwrap_or_default())
    );
    println!("  lost (gaps in the numbers): {lost}; late or thrown away: {bad}");
    println!(
        "  age when read: {:.1} ms typical, {:.1} ms at most",
        ms(ages[ages.len() / 2]),
        ms(ages[ages.len() - 1])
    );
    let sizes = || frames.iter().map(|f| f.size);
    println!(
        "  size: {} to {} bytes",
        sizes().min().unwrap(),
        sizes().max().unwrap()
    );
}
