//! What a recorder may rely on, against the virtual camera.

use std::time::{Duration, Instant};

use caliper_camera::{
    Camera, CameraError, Format, Image, VirtualCamera, VirtualFault, list, list_virtual, open,
    read_number,
};

const VGA: Format = Format {
    width: 640,
    height: 480,
    fps: 30,
};
const SMALL: Format = Format {
    width: 160,
    height: 120,
    fps: 60,
};
/// For tests that must not lose a frame when the machine stalls: four frames held are 400 ms.
const SLOW: Format = Format { fps: 10, ..SMALL };
/// Longer than any frame takes, also on a busy machine.
const LONG: Duration = Duration::from_secs(5);

fn decode(image: &Image) -> Vec<u8> {
    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&image.jpeg[..]));
    let rgb = decoder.decode().unwrap();
    assert_eq!(
        decoder.dimensions(),
        Some((image.width as usize, image.height as usize))
    );
    rgb
}

fn shown(image: &Image) -> Option<u32> {
    read_number(&decode(image), image.width, image.height)
}

fn faulty(format: Format, faults: &[VirtualFault]) -> VirtualCamera {
    VirtualCamera::open("virtual:0", format, faults).unwrap()
}

#[test]
fn frames_show_their_number_and_keep_their_time() {
    let before = Instant::now();
    let mut camera = open("virtual:0", VGA).unwrap();
    assert_eq!(camera.format(), VGA);
    let first = camera.next(LONG).unwrap();
    for n in 1..30 {
        let image = camera.next(LONG).unwrap();
        assert_eq!((image.width, image.height), (640, 480));
        assert_eq!(shown(&image).map(u64::from), Some(image.seq));
        assert!(image.taken >= before && image.taken <= Instant::now());
        // A busy machine may lose frames, but time and number go together.
        let expected = Duration::from_secs(image.seq - first.seq) / 30;
        let real = image.taken - first.taken;
        assert!(
            real.abs_diff(expected) < Duration::from_micros(1),
            "frame {n}: {real:?}"
        );
    }
    // Paced: 29 frames cannot have come in less time than they take.
    assert!(before.elapsed() >= Duration::from_secs(29) / 30);
}

/// Two cameras mixed up must show: each has its own colour, and the picture moves.
#[test]
fn each_camera_looks_different_and_the_picture_moves() {
    let mut seen = Vec::new();
    for info in list_virtual() {
        let mut camera = open(&info.id, SMALL).unwrap();
        assert_eq!(camera.info(), &info);
        let (a, b) = (
            decode(&camera.next(LONG).unwrap()),
            decode(&camera.next(LONG).unwrap()),
        );
        let bottom = a.len() / 2;
        assert_ne!(a[bottom..], b[bottom..]);
        let strongest: [bool; 3] = std::array::from_fn(|i| {
            a[bottom..]
                .iter()
                .skip(i)
                .step_by(3)
                .map(|&v| u64::from(v))
                .sum::<u64>()
                > (a.len() / 6) as u64 * 80
        });
        assert!(
            !seen.contains(&strongest),
            "{} looks like another one",
            info.id
        );
        seen.push(strongest);
    }
    assert_eq!(seen.len(), 4);
}

#[test]
fn next_comes_back_by_its_timeout() {
    // One frame, then nothing for ever: the camera that is dead and does not say so.
    let mut camera = faulty(
        SMALL,
        &[VirtualFault::Stall {
            frames: 1,
            pause: Duration::MAX,
        }],
    );
    assert_eq!(camera.next(LONG).unwrap().seq, 0);
    for timeout in [Duration::ZERO, Duration::from_millis(80)] {
        let asked = Instant::now();
        let error = camera.next(timeout).unwrap_err();
        assert!(asked.elapsed() >= timeout && asked.elapsed() < timeout + Duration::from_secs(1));
        assert!(matches!(&error, CameraError::Timeout { waited, .. } if *waited >= timeout));
        assert!(error.can_go_on());
        assert!(
            error
                .to_string()
                .starts_with("Virtual camera 0: no frame within ")
        );
    }
}

#[test]
fn a_stall_shows_in_the_times_only() {
    let pause = Duration::from_millis(300);
    let mut camera = faulty(SLOW, &[VirtualFault::Stall { frames: 3, pause }]);
    let images: Vec<_> = (0..6).map(|_| camera.next(LONG).unwrap()).collect();
    let step = |i: usize| images[i + 1].taken - images[i].taken;
    assert!(images.windows(2).all(|w| w[1].seq == w[0].seq + 1));
    assert!(step(1) < Duration::from_millis(101));
    assert!(step(2) >= pause);
    assert!(step(3) < Duration::from_millis(101));
}

#[test]
fn an_unplugged_camera_says_gone_and_can_be_opened_again() {
    let mut camera = faulty(SMALL, &[VirtualFault::DieAfter { frames: 3 }]);
    for seq in 0..3 {
        assert_eq!(camera.next(LONG).unwrap().seq, seq);
    }
    for _ in 0..2 {
        let error = camera.next(LONG).unwrap_err();
        assert!(matches!(&error, CameraError::Gone { camera } if camera == "Virtual camera 0"));
        assert!(!error.can_go_on());
    }
    assert_eq!(open("virtual:0", SMALL).unwrap().next(LONG).unwrap().seq, 0);
}

#[test]
fn lost_frames_leave_a_gap() {
    let mut camera = faulty(SLOW, &[VirtualFault::DropEvery { nth: 3 }]);
    let images: Vec<_> = (0..6).map(|_| camera.next(LONG).unwrap()).collect();
    assert_eq!(
        images.iter().map(|i| i.seq).collect::<Vec<_>>(),
        [0, 1, 3, 4, 6, 7]
    );
    assert_eq!(shown(&images[2]), Some(3));
}

#[test]
fn a_cut_off_frame_is_an_error_and_the_next_one_comes() {
    let mut camera = faulty(SMALL, &[VirtualFault::CutEvery { nth: 2 }]);
    assert_eq!(camera.next(LONG).unwrap().seq, 0);
    let error = camera.next(LONG).unwrap_err();
    assert!(matches!(&error, CameraError::BadFrame { seq: 1, .. }));
    assert!(error.can_go_on());
    assert_eq!(camera.next(LONG).unwrap().seq, 2);
}

#[test]
fn jitter_moves_the_times_but_not_the_order() {
    // Far more than a frame's time: held back to what keeps the order.
    let mut camera = faulty(SMALL, &[VirtualFault::Jitter { most: LONG }]);
    let images: Vec<_> = (0..20).map(|_| camera.next(LONG).unwrap()).collect();
    let steps: Vec<_> = images
        .windows(2)
        .map(|w| (w[1].taken - w[0].taken).as_secs_f64() * 60.0 / (w[1].seq - w[0].seq) as f64)
        .collect();
    assert!(images.windows(2).all(|w| w[1].taken > w[0].taken));
    assert!(
        steps.iter().any(|s| *s < 0.7) && steps.iter().any(|s| *s > 1.3),
        "{steps:?}"
    );
}

/// A caller that sleeps gets the few frames the driver held for it, with their old times, then a gap.
#[test]
fn a_late_caller_loses_frames_and_can_see_it() {
    let mut camera = open("virtual:0", SMALL).unwrap();
    std::thread::sleep(Duration::from_millis(500));
    let images: Vec<_> = (0..5).map(|_| camera.next(LONG).unwrap()).collect();
    assert_eq!(images[3].seq, 3);
    assert!(images[0].taken.elapsed() >= Duration::from_millis(500));
    assert!(images[4].seq >= 29, "{}", images[4].seq);
}

#[test]
fn what_cannot_be_had_is_refused_with_what_there_is() {
    let refuse = |id: &str, format: &str| open(id, format.parse().unwrap()).err().unwrap();
    assert_eq!(
        refuse("virtual:1", "640x480@25").to_string(),
        "Virtual camera 1 does not give 640x480@25: \
         at this size it gives 10, 15, 30, 60 frames per second"
    );
    assert_eq!(
        refuse("virtual:1", "641x480@30").to_string(),
        "Virtual camera 1 does not give 641x480@30: \
         its sizes are 160x120, 320x240, 640x480, 1280x720"
    );
    for id in ["virtual:4", "virtual:x", "no such camera"] {
        assert!(matches!(refuse(id, "640x480@30"), CameraError::Gone { .. }));
    }
}

#[test]
fn virtual_cameras_are_not_among_the_real_ones() {
    // A machine that does not let us look has none to show either.
    let real = list().unwrap_or_default();
    assert!(real.iter().all(|c| !c.id.starts_with("virtual:")));
}

#[test]
fn a_format_is_written_as_it_is_read() {
    assert_eq!("640x480@30".parse::<Format>().unwrap(), VGA);
    assert_eq!(VGA.to_string(), "640x480@30");
    for wrong in [
        "",
        "640x480",
        "640@30",
        "0x480@30",
        "640x480@0",
        "640x480@29.97",
    ] {
        assert!(wrong.parse::<Format>().is_err(), "{wrong}");
    }
}
