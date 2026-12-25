//! The file operations a commit is made of: write under a temporary name,
//! push to the disk, rename into place.
//!
//! Every one of them goes through [`step`], which adds nothing in a normal
//! build. The crash tests listen there: they copy the dataset folder
//! after each single operation, which is every state a kill can leave, and
//! check the order of syncs, which is every state a power cut can leave.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

/// One completed file operation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Event {
    /// The file exists; its contents are still being written.
    Created(PathBuf),
    /// The file has its full contents.
    Wrote(PathBuf),
    MadeDir(PathBuf),
    SyncedFile(PathBuf),
    /// The names in this directory are on the disk.
    SyncedDir(PathBuf),
    Renamed(PathBuf, PathBuf),
    /// The second path is another name of the first.
    Linked(PathBuf, PathBuf),
}

/// Do `op`, letting the tests refuse it before and look at the disk after.
fn step(event: impl FnOnce() -> Event, op: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    #[cfg(test)]
    {
        let event = event();
        if hook::is_refused(&event) {
            return Err(io::Error::other(format!("refused by the test: {event:?}")));
        }
        if !hook::is_flush_off(&event) {
            op()?;
        }
        hook::report(&event);
        Ok(())
    }
    #[cfg(not(test))]
    {
        let _ = event;
        op()
    }
}

/// `<path>.partial`: where a file is written before it is renamed into place.
pub(crate) fn partial_path(path: &Path) -> PathBuf {
    with_suffix(path, ".partial")
}

/// `path` with `suffix` added after its whole file name.
pub(crate) fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// What the system says for "not on this filesystem", where std has no
/// `ErrorKind` for it: ENOTTY, EOPNOTSUPP under its various numbers, ENOLCK.
pub(crate) fn is_unsupported(e: &io::Error) -> bool {
    let codes: &[i32] = if cfg!(target_vendor = "apple") {
        &[25, 45, 77, 102]
    } else if cfg!(target_os = "linux") {
        &[25, 37, 95]
    } else {
        &[]
    };
    matches!(
        e.kind(),
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
    ) || e.raw_os_error().is_some_and(|c| codes.contains(&c))
}

/// Some filesystems (network shares, some removable drives) cannot be told to
/// flush. Recording there must still work, so that is not a failure; a real
/// I/O error is.
fn unless_unsupported(result: io::Result<()>) -> io::Result<()> {
    match result {
        Err(e) if is_unsupported(&e) => Ok(()),
        other => other,
    }
}

/// Push the file's contents to the disk.
pub(crate) fn sync_file(path: &Path) -> io::Result<()> {
    let sync = || {
        // Windows flushes only through a handle that may write.
        #[cfg(windows)]
        let file = File::options().write(true).open(path)?;
        #[cfg(not(windows))]
        let file = File::open(path)?;
        unless_unsupported(file.sync_all())
    };
    step(|| Event::SyncedFile(path.to_path_buf()), sync)
}

/// Push the names in `dir` (files created, renamed) to the disk. Only unix
/// has this; elsewhere the filesystem's own journal has to do.
pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    let sync = || {
        #[cfg(unix)]
        unless_unsupported(File::open(dir)?.sync_all())?;
        Ok(())
    };
    step(|| Event::SyncedDir(dir.to_path_buf()), sync)
}

/// The directory `path` lies in.
pub(crate) fn parent(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Create `dir` and what is missing above it. The directories that got a new
/// name, which is not on the disk yet, are added to `changed`.
pub(crate) fn create_dirs(dir: &Path, changed: &mut BTreeSet<PathBuf>) -> io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    if parent(dir) != dir {
        create_dirs(parent(dir), changed)?;
    }
    changed.insert(parent(dir).to_path_buf());
    step(
        || Event::MadeDir(dir.to_path_buf()),
        || match fs::create_dir(dir) {
            Err(_) if dir.is_dir() => Ok(()), // made by someone else just now
            other => other,
        },
    )
}

/// Write `bytes` to `<path>.partial`; [`publish`] renames it onto `path`.
pub(crate) fn write_partial(path: &Path, bytes: &[u8], durable: bool) -> io::Result<()> {
    let partial = partial_path(path);
    fs::write(&partial, bytes)?;
    wrote(&partial, durable)
}

/// `path` was created and is still being written.
pub(crate) fn created(path: &Path) -> io::Result<()> {
    step(|| Event::Created(path.to_path_buf()), || Ok(()))
}

/// `path` has been written in full: with `durable`, push its contents to the
/// disk.
pub(crate) fn wrote(path: &Path, durable: bool) -> io::Result<()> {
    step(|| Event::Wrote(path.to_path_buf()), || Ok(()))?;
    if durable {
        sync_file(path)?;
    }
    Ok(())
}

/// Rename `<path>.partial` onto `path` (atomic on one filesystem: a reader
/// sees the old or the new file, never half). With `durable`, the new name is
/// on the disk before this returns, so whatever is renamed next can only be
/// there if this is too.
pub(crate) fn publish(path: &Path, durable: bool) -> io::Result<()> {
    rename(&partial_path(path), path)?;
    if durable {
        sync_dir(parent(path))?;
    }
    Ok(())
}

pub(crate) fn rename(from: &Path, to: &Path) -> io::Result<()> {
    step(
        || Event::Renamed(from.to_path_buf(), to.to_path_buf()),
        || fs::rename(from, to),
    )
}

/// Give `src` the second name `dst` without reading it (a hard link), or copy
/// it where the filesystem has no hard links. Returns true if it was copied.
/// A `dst` that is there already is an error, never written over: it may be
/// another name of a file that is all somebody has.
pub(crate) fn link_or_copy(src: &Path, dst: &Path) -> io::Result<bool> {
    let linked = step(
        || Event::Linked(src.to_path_buf(), dst.to_path_buf()),
        || fs::hard_link(src, dst),
    );
    match linked {
        Ok(()) => return Ok(false),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(e),
        Err(_) => {}
    }
    if fs::symlink_metadata(dst).is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} is there already", dst.display()),
        ));
    }
    fs::copy(src, dst)?;
    Ok(true)
}

/// `name`, or the first of `name-2`, `name-3`, … that nothing in any of `dirs`
/// has.
pub(crate) fn free_name(name: &OsStr, dirs: &[&Path]) -> OsString {
    let mut free = name.to_os_string();
    let mut n = 2;
    while dirs
        .iter()
        .any(|d| fs::symlink_metadata(d.join(&free)).is_ok())
    {
        free = name.to_os_string();
        free.push(format!("-{n}"));
        n += 1;
    }
    free
}

#[cfg(test)]
pub(crate) mod hook {
    use super::Event;
    use std::cell::{Cell, RefCell};

    type Refuse = Box<dyn FnMut(&Event) -> bool>;
    type Seen = Box<dyn FnMut(&Event)>;
    thread_local! {
        static REFUSE: RefCell<Option<Refuse>> = const { RefCell::new(None) };
        static SEEN: RefCell<Option<Seen>> = const { RefCell::new(None) };
        static NO_FLUSH: Cell<bool> = const { Cell::new(false) };
    }

    /// Report the syncs of this thread without flushing the disk: thousands of
    /// commits are checked, and none of the checks can see a flush.
    pub(crate) fn no_flush() {
        NO_FLUSH.set(true);
    }

    pub(super) fn is_flush_off(event: &Event) -> bool {
        NO_FLUSH.get() && matches!(event, Event::SyncedFile(_) | Event::SyncedDir(_))
    }

    /// Fail every operation of this thread that `f` picks, before it happens.
    pub(crate) fn refuse(f: impl FnMut(&Event) -> bool + 'static) {
        REFUSE.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }

    /// Call `f` after every operation of this thread.
    pub(crate) fn seen(f: impl FnMut(&Event) + 'static) {
        SEEN.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    }

    pub(crate) fn clear() {
        REFUSE.with(|h| *h.borrow_mut() = None);
        SEEN.with(|h| *h.borrow_mut() = None);
    }

    pub(super) fn is_refused(event: &Event) -> bool {
        REFUSE.with(|h| h.borrow_mut().as_mut().is_some_and(|f| f(event)))
    }

    pub(super) fn report(event: &Event) {
        SEEN.with(|h| {
            if let Some(f) = h.borrow_mut().as_mut() {
                f(event);
            }
        });
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_disk_that_cannot_flush_is_fine_and_one_that_fails_is_not() {
        let unsupported = if cfg!(target_vendor = "apple") {
            45
        } else {
            95
        };
        let einval = 22;
        for code in [unsupported, einval] {
            unless_unsupported(Err(io::Error::from_raw_os_error(code))).unwrap();
        }
        let (eio, enospc) = (5, 28);
        for code in [eio, enospc] {
            unless_unsupported(Err(io::Error::from_raw_os_error(code))).unwrap_err();
        }
    }
}
