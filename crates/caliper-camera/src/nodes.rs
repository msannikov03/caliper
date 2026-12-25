//! Which `/dev/video*` is which camera, from sysfs alone: nothing is opened.
//!
//! udev's `/dev/v4l/by-id` links are not enough. Their names leave out the USB interface, so the
//! nodes of a camera with several (a RealSense: depth and colour) fight for one name, and the loser
//! has no link at all; and two cameras of one cheap model carry the same serial number, so there
//! one name means whichever was plugged in last. Here a camera has two names:
//!
//! - by serial number, `usb-8086:0b07-850623022063-if03-index0`: the same in every USB port;
//! - by port, `pci-0000:00:14.0-usbv3-0:6:1.3-video-index0` (as in `/dev/v4l/by-path`): when there
//!   is no serial number, or when a second camera with the same one is connected.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub(crate) struct Node {
    /// `/dev/video4`.
    pub device: PathBuf,
    pub name: String,
    by_serial: Option<String>,
    pub(crate) by_port: String,
}

#[cfg(all(test, target_os = "linux"))]
impl Node {
    pub(crate) fn at(device: &Path) -> Self {
        Self {
            device: device.into(),
            name: String::new(),
            by_serial: None,
            by_port: String::new(),
        }
    }
}

/// Every video node of the system, in the order of their numbers. `sys` is `/sys`.
pub(crate) fn nodes(sys: &Path) -> Vec<Node> {
    let Ok(entries) = fs::read_dir(sys.join("class/video4linux")) else {
        // No video device was ever connected: the directory does not exist.
        return Vec::new();
    };
    let mut nodes: Vec<(u32, Node)> = entries
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let file_name = entry.file_name().into_string().ok()?;
            let number = file_name.strip_prefix("video")?.parse().ok()?;
            Some((number, node(sys, &entry.path(), &file_name)?))
        })
        .collect();
    nodes.sort_by_key(|(number, _)| *number);
    nodes.into_iter().map(|(_, node)| node).collect()
}

/// `None` when it disappears while we look.
fn node(sys: &Path, class: &Path, file_name: &str) -> Option<Node> {
    let device = Path::new("/dev").join(file_name);
    let index = read(class, "index")?;
    let driver_name = read(class, "name").unwrap_or_default();
    // uvcvideo writes "USB Camera: " and cuts names after 31 characters.
    let driver_name = driver_name.trim_end_matches([':', ' ']).to_owned();

    // .../usb2/2-6/2-6:1.3 for a USB camera; none for a purely virtual one.
    let interface = fs::canonicalize(class.join("device")).ok();
    let usb = interface.as_deref().and_then(|interface| {
        let usb = interface.parent()?;
        Some((
            interface,
            usb,
            read(usb, "idVendor")?,
            read(usb, "idProduct")?,
        ))
    });
    let Some((interface, usb, vendor, product)) = usb else {
        let place = interface.or_else(|| fs::canonicalize(class).ok())?;
        let devices = fs::canonicalize(sys).ok()?.join("devices");
        let place = place.strip_prefix(devices).ok()?.to_str()?.to_owned();
        return Some(Node {
            device,
            name: driver_name,
            by_serial: None,
            by_port: format!("sys:{place}-video-index{index}"),
        });
    };

    let serial = read(usb, "serial").map(|serial| serial.replace(char::is_whitespace, "_"));
    let by_serial = serial.and_then(|serial| {
        let number = read(interface, "bInterfaceNumber")?;
        Some(format!(
            "usb-{vendor}:{product}-{serial}-if{number}-index{index}"
        ))
    });
    Some(Node {
        device,
        name: read(usb, "product").unwrap_or(driver_name),
        by_serial,
        by_port: format!("{}-video-index{index}", port(interface, usb)?),
    })
}

/// As udev writes it in `ID_PATH_WITH_USB_REVISION`. The revision is part of it because a USB 3
/// socket is two ports with one number.
fn port(interface: &Path, usb: &Path) -> Option<String> {
    let root = usb.ancestors().find(|dir| {
        let name = dir.file_name().and_then(OsStr::to_str);
        name.and_then(|name| name.strip_prefix("usb"))
            .is_some_and(|number| number.parse::<u32>().is_ok())
    })?;
    let controller = root.parent()?;
    let bus = fs::canonicalize(controller.join("subsystem")).ok();
    let bus = bus
        .as_deref()
        .and_then(Path::file_name)
        .and_then(OsStr::to_str);
    let (_, interface) = interface.file_name()?.to_str()?.split_once(':')?;
    Some(format!(
        "{}-{}-usbv{}-0:{}:{interface}",
        bus.unwrap_or("bus"),
        controller.file_name()?.to_str()?,
        read(root, "version")?.split('.').next()?,
        read(usb, "devpath")?,
    ))
}

/// A sysfs file in one line; `None` when missing or empty.
fn read(dir: &Path, file: &str) -> Option<String> {
    let text = fs::read_to_string(dir.join(file)).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// The id to show for `node`, one of `nodes`: by serial number when that says which camera it is.
pub(crate) fn id(node: &Node, nodes: &[Node]) -> String {
    match &node.by_serial {
        Some(id)
            if nodes
                .iter()
                .filter(|n| n.by_serial.as_ref() == Some(id))
                .count()
                == 1 =>
        {
            id.clone()
        }
        _ => node.by_port.clone(),
    }
}

/// The nodes that answer to an id, by serial number or by port. More than one: cameras with the
/// same serial number.
pub(crate) fn find<'a>(nodes: &'a [Node], id: &str) -> Vec<&'a Node> {
    nodes
        .iter()
        .filter(|node| node.by_port == id || node.by_serial.as_deref() == Some(id))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    /// A made-up /sys, removed at the end.
    struct Sys(PathBuf);

    impl Drop for Sys {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const PCI: &str = "devices/pci0000:00/0000:00:14.0";

    impl Sys {
        fn new(test: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("caliper-sys-{}-{test}", std::process::id()));
            fs::create_dir_all(dir.join("class/video4linux")).unwrap();
            let sys = Self(dir);
            sys.write("bus/pci/x", "");
            sys.write(&format!("{PCI}/usb1/version"), " 2.00\n");
            sys.write(&format!("{PCI}/usb2/version"), " 3.20\n");
            symlink(sys.0.join("bus/pci"), sys.0.join(PCI).join("subsystem")).unwrap();
            sys
        }

        fn write(&self, file: &str, text: &str) {
            let file = self.0.join(file);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, text).unwrap();
        }

        /// `port` as the kernel names it (`1-6`: bus 1, port 6), `interface` as in `1.3`.
        fn camera(&self, video: u32, port: &str, interface: &str, index: u32, ids: [&str; 4]) {
            let (bus, path) = port.split_once('-').unwrap();
            let usb = format!("{PCI}/usb{bus}/{port}");
            let [vendor, product, serial, name] = ids;
            self.write(&format!("{usb}/idVendor"), vendor);
            self.write(&format!("{usb}/idProduct"), product);
            self.write(&format!("{usb}/devpath"), path);
            self.write(&format!("{usb}/product"), name);
            if !serial.is_empty() {
                self.write(&format!("{usb}/serial"), serial);
            }
            let interface_dir = format!("{usb}/{port}:{interface}");
            let number = interface.split_once('.').unwrap().1;
            self.write(
                &format!("{interface_dir}/bInterfaceNumber"),
                &format!("0{number}\n"),
            );
            let class = format!("{interface_dir}/video4linux/video{video}");
            self.write(&format!("{class}/index"), &format!("{index}\n"));
            self.write(&format!("{class}/name"), "Cut off Na: \n");
            symlink(
                self.0.join(&interface_dir),
                self.0.join(&class).join("device"),
            )
            .unwrap();
            let link = self.0.join(format!("class/video4linux/video{video}"));
            symlink(self.0.join(&class), link).unwrap();
        }

        fn ids(&self) -> Vec<(String, String)> {
            let nodes = nodes(&self.0);
            let device = |n: &Node| n.device.to_str().unwrap().to_owned();
            nodes.iter().map(|n| (device(n), id(n, &nodes))).collect()
        }
    }

    const REALSENSE: [&str; 4] = ["8086", "0b07", "850623022063", "Depth Camera 435 "];
    const WEBCAM: [&str; 4] = ["0a10", "f182", "200901010001", "USB Camera"];

    /// The machine this was written on, where udev gave the colour node no `by-id` name.
    #[test]
    fn each_node_of_a_camera_with_two_interfaces_has_its_own_id() {
        let sys = Sys::new("realsense");
        sys.camera(10, "1-6", "1.0", 0, WEBCAM);
        sys.camera(0, "2-6", "1.0", 0, REALSENSE);
        sys.camera(4, "2-6", "1.3", 0, REALSENSE);
        sys.camera(5, "2-6", "1.3", 1, REALSENSE);
        let expected = [
            ("/dev/video0", "usb-8086:0b07-850623022063-if00-index0"),
            ("/dev/video4", "usb-8086:0b07-850623022063-if03-index0"),
            ("/dev/video5", "usb-8086:0b07-850623022063-if03-index1"),
            ("/dev/video10", "usb-0a10:f182-200901010001-if00-index0"),
        ];
        assert_eq!(
            sys.ids(),
            expected.map(|(a, b)| (a.to_owned(), b.to_owned()))
        );
        assert_eq!(nodes(&sys.0)[1].name, "Depth Camera 435");
    }

    /// The id does not depend on the video number or the socket.
    #[test]
    fn a_camera_keeps_its_id_in_another_port() {
        let (before, after) = (Sys::new("before"), Sys::new("after"));
        before.camera(0, "1-6", "1.0", 0, WEBCAM);
        after.camera(2, "1-3.1", "1.0", 0, WEBCAM);
        assert_eq!(before.ids()[0].1, after.ids()[0].1);
    }

    /// Two cheap cameras of one model, both with the serial number of the factory's sample.
    #[test]
    fn cameras_with_one_serial_number_are_told_apart_by_port() {
        let sys = Sys::new("twins");
        sys.camera(0, "1-6", "1.0", 0, WEBCAM);
        sys.camera(2, "1-3.1", "1.0", 0, WEBCAM);
        let ids = sys.ids();
        assert_eq!(ids[0].1, "pci-0000:00:14.0-usbv2-0:6:1.0-video-index0");
        assert_eq!(ids[1].1, "pci-0000:00:14.0-usbv2-0:3.1:1.0-video-index0");

        let nodes = nodes(&sys.0);
        assert_eq!(find(&nodes, &ids[1].1)[0].device, Path::new("/dev/video2"));
        // By the shared serial number: both, so the caller cannot take the wrong one unnoticed.
        assert_eq!(
            find(&nodes, "usb-0a10:f182-200901010001-if00-index0").len(),
            2
        );
    }

    #[test]
    fn without_a_serial_number_the_port_is_the_id() {
        let sys = Sys::new("no-serial");
        sys.camera(0, "2-6", "1.0", 0, ["0a10", "f182", "", ""]);
        assert_eq!(
            sys.ids()[0].1,
            "pci-0000:00:14.0-usbv3-0:6:1.0-video-index0"
        );
        // No product name either: the driver's.
        assert_eq!(nodes(&sys.0)[0].name, "Cut off Na");
    }

    #[test]
    fn a_node_that_is_not_on_usb_has_an_id_too() {
        let sys = Sys::new("loopback");
        let class = "devices/virtual/video4linux/video7";
        sys.write(&format!("{class}/index"), "0\n");
        sys.write(&format!("{class}/name"), "Dummy\n");
        symlink(sys.0.join(class), sys.0.join("class/video4linux/video7")).unwrap();
        assert_eq!(
            sys.ids()[0].1,
            "sys:virtual/video4linux/video7-video-index0"
        );
        assert!(nodes(Path::new("/no/such/directory")).is_empty());
    }
}
