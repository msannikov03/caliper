//! One change to a dataset at a time, whoever makes it.

use crate::Error;
use crate::fsops::{is_unsupported, parent};
use std::ffi::OsString;
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};

/// Held by a [`DatasetWriter`](crate::DatasetWriter) for as long as it lives
/// and by an [edit](crate::edit) while it runs: an edit replaces the whole
/// folder by a changed copy, so an episode saved meanwhile would go with the
/// old one.
///
/// It is a lock of the system's on the empty file `.<name>.caliper-lock`
/// beside the dataset folder (inside it the edit would swap it away too), so
/// it is gone when the process is, however that ends. The file itself stays:
/// removing it would let two processes lock two files of the same name.
/// Readers do not ask for it. Nor do other programs, LeRobot among them.
#[derive(Debug)]
pub(crate) struct Lock {
    /// `None` on a filesystem that has no locks, such as some network shares:
    /// recording there still has to work.
    file: Option<File>,
}

impl Lock {
    /// Take the lock of the dataset at `root`, whose folder need not exist yet
    /// (the one above it must), or say who is in the way.
    pub(crate) fn take(root: &Path) -> Result<Self, Error> {
        let file = open(root).map_err(|e| {
            Error::Io(io::Error::new(
                e.kind(),
                format!("cannot make a lock file for {}: {e}", root.display()),
            ))
        })?;
        match file.try_lock() {
            Ok(()) => Ok(Self { file: Some(file) }),
            Err(TryLockError::WouldBlock) => Err(Error::Busy(format!(
                "{} is in use: something is recording into it or editing it, in this program or \
                 in another one. Let that finish, or close it, and try again; nothing was changed",
                root.display()
            ))),
            Err(TryLockError::Error(e)) if is_unsupported(&e) => Ok(Self { file: None }),
            Err(TryLockError::Error(e)) => Err(e.into()),
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        // Not left to the closing of the file: a child process forked while it
        // was open (a data loader's worker) would keep the lock.
        if let Some(file) = &self.file {
            let _ = file.unlock();
        }
    }
}

fn open(root: &Path) -> io::Result<File> {
    let create = |path: PathBuf| {
        File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
    };
    // By its real path: two names of one dataset are one dataset.
    let real = match fs::canonicalize(root) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let name = root.file_name().ok_or(e)?;
            fs::canonicalize(parent(root))?.join(name)
        }
        other => other?,
    };
    let inside = real.join(".caliper-lock");
    let (Some(dir), Some(name)) = (real.parent(), real.file_name()) else {
        return create(inside); // the root of a disk
    };
    let mut beside = OsString::from(".");
    beside.push(name);
    beside.push(".caliper-lock");
    match create(dir.join(beside)) {
        // A dataset at the top of a drive or of a container's volume. An edit
        // needs to write beside it as well, so none can swap the folder away
        // from under a lock inside it.
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
            ) && real.is_dir() =>
        {
            create(inside)
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("caliper_lock_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn one_at_a_time_under_every_name_of_the_dataset() {
        let dir = tmpdir("names");
        let root = dir.join("set");
        let held = Lock::take(&root).unwrap(); // not there yet
        fs::create_dir(&root).unwrap();
        let mut names = vec![root.clone(), dir.join("./set/"), root.join("../set")];
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&root, dir.join("link")).unwrap();
            names.push(dir.join("link"));
        }
        for name in &names {
            let e = Lock::take(name).unwrap_err();
            assert!(matches!(e, Error::Busy(_)), "{e}");
            let e = e.to_string();
            assert!(e.contains("is in use") && e.contains("try again"), "{e}");
        }
        drop(Lock::take(&dir.join("other")).unwrap());
        drop(held);
        for name in &names {
            Lock::take(name).unwrap();
        }
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0, "it lies beside");
    }

    #[test]
    fn a_lock_that_was_inherited_goes_with_its_owner() {
        let dir = tmpdir("fork");
        let held = Lock::take(&dir.join("set")).unwrap();
        // what a forked child has: the same open file
        let childs = held.file.as_ref().unwrap().try_clone().unwrap();
        drop(held);
        Lock::take(&dir.join("set")).unwrap();
        drop(childs);
    }

    #[cfg(unix)]
    #[test]
    fn a_dataset_nothing_can_be_put_beside_has_its_lock_inside() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tmpdir("top");
        let root = dir.join("set");
        fs::create_dir(&root).unwrap();
        let allow = |mode| fs::set_permissions(&dir, fs::Permissions::from_mode(mode)).unwrap();
        allow(0o555);
        let held = Lock::take(&root);
        let second = Lock::take(&root);
        let missing = Lock::take(&dir.join("new"));
        allow(0o755);
        held.unwrap();
        // (root may write anywhere: nothing to see then)
        if !dir.join(".set.caliper-lock").exists() {
            assert!(matches!(second, Err(Error::Busy(_))));
            assert!(root.join(".caliper-lock").is_file());
            let e = missing.unwrap_err().to_string();
            assert!(e.contains("cannot make a lock file"), "{e}");
        }
    }
}
