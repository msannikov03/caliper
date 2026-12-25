//! While an arm is connected the app runs on time.
//!
//! macOS slows an app down whose window is covered by another (App Nap): its
//! timers come late, by a tenth of a second and more. The arm would be read and
//! led in jumps, and a take be bad for it, only because the person looks at
//! something else. Nor may the Mac fall asleep while an arm holds itself up.

#[cfg(target_os = "macos")]
use objc2::{rc::Retained, runtime::ProtocolObject};
#[cfg(target_os = "macos")]
use objc2_foundation::{NSActivityOptions, NSObjectProtocol, NSProcessInfo, NSString};

/// Until it is dropped.
pub(crate) struct Awake {
    #[cfg(target_os = "macos")]
    activity: Retained<ProtocolObject<dyn NSObjectProtocol>>,
}

impl Awake {
    /// `why` is what `pmset -g assertions` shows.
    #[cfg(target_os = "macos")]
    pub(crate) fn new(why: &str) -> Self {
        let options = NSActivityOptions::UserInitiated | NSActivityOptions::LatencyCritical;
        let activity = NSProcessInfo::processInfo()
            .beginActivityWithOptions_reason(options, &NSString::from_str(why));
        Self { activity }
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn new(_why: &str) -> Self {
        Self {}
    }
}

#[cfg(target_os = "macos")]
impl Drop for Awake {
    fn drop(&mut self) {
        // SAFETY: what `beginActivityWithOptions:reason:` gave, ended once.
        unsafe { NSProcessInfo::processInfo().endActivity(&self.activity) };
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn the_mac_stays_awake_until_it_is_dropped() {
        let why = format!("caliper test {}", std::process::id());
        let said = || {
            let out = std::process::Command::new("pmset")
                .args(["-g", "assertions"])
                .output()
                .unwrap();
            String::from_utf8_lossy(&out.stdout).contains(&why)
        };
        assert!(!said());
        let awake = Awake::new(&why);
        assert!(said());
        drop(awake);
        assert!(!said());
    }
}
