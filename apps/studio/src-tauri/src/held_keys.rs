//! Linux: a Space or an Enter that is held down reaches the page once.
//!
//! A held key is repeated some 25 times a second, and WebKitGTK hands the page one key
//! event at a time: the next waits until the page has dealt with this one. A page that
//! draws slowly takes less than 25 in a second, so they line up, and the key's release
//! comes last. A policy held by Space for 8 s ran on for 7 s after the key was let go
//! (a screen without a graphics card, 25 Dec); by the mouse it stopped in 0.13 s. An Esc
//! waits in the same line. No control of ours uses these repeats, so they stop here.

use std::collections::HashMap;

/// Longer than this since the key was last heard of, and its press is a new one: the
/// release went to a list that was open, say.
const FORGET_MS: u32 = 1000;

/// The keys that are down, and when each was last heard of (the event's own clock, ms).
#[derive(Default)]
struct Held(HashMap<u16, u32>);

impl Held {
    /// Key `code` is pressed at `at`. Whether it is a repeat, that is: down already.
    fn repeats(&mut self, code: u16, at: u32) -> bool {
        // (that clock begins anew every 49 days)
        let before = self.0.insert(code, at);
        before.is_some_and(|b| at.wrapping_sub(b) < FORGET_MS)
    }

    fn let_go(&mut self, code: u16) {
        self.0.remove(&code);
    }
}

/// Keeps the repeats of Space and Enter from `window`'s page.
#[cfg(target_os = "linux")]
pub fn once(window: &gtk::ApplicationWindow) {
    use gtk::gdk::keys::constants::{space, KP_Enter, Return};
    use gtk::{glib::Propagation, prelude::*};
    use std::{cell::RefCell, rc::Rc};

    let held = Rc::new(RefCell::new(Held::default()));
    // (before the window hands the event on to the page)
    window.connect_key_press_event({
        let held = held.clone();
        move |_, e| {
            let ours = [space, Return, KP_Enter].contains(&e.keyval());
            if ours && held.borrow_mut().repeats(e.hardware_keycode(), e.time()) {
                return Propagation::Stop;
            }
            Propagation::Proceed
        }
    });
    window.connect_key_release_event({
        let held = held.clone();
        move |_, e| {
            held.borrow_mut().let_go(e.hardware_keycode());
            Propagation::Proceed
        }
    });
    // its release goes to another window
    window.connect_focus_out_event(move |_, _| {
        held.borrow_mut().0.clear();
        Propagation::Proceed
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_key_is_told_once() {
        let mut h = Held::default();
        assert!(!h.repeats(65, 5000));
        // the first repeat comes later than the others
        assert!(h.repeats(65, 5660));
        for k in 1..200 {
            assert!(h.repeats(65, 5660 + 40 * k));
        }
        // another key is no repeat, and does not end this one
        assert!(!h.repeats(36, 13_700));
        h.let_go(36);
        assert!(h.repeats(65, 13_720));
        // let go of and pressed again at once: a new press
        h.let_go(65);
        assert!(!h.repeats(65, 13_730));
    }

    #[test]
    fn a_release_that_never_came_costs_no_press() {
        let mut h = Held::default();
        assert!(!h.repeats(65, 5000));
        assert!(!h.repeats(65, 5000 + FORGET_MS));
        // the clock begins anew while the key is down
        assert!(!h.repeats(36, u32::MAX - 10));
        assert!(h.repeats(36, 29));
    }
}
