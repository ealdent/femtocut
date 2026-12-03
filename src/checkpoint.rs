use std::fs::{self, File, OpenOptions};
use std::io::{Error, ErrorKind};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::Result;

/// Save model or dataset output through the path supplied by the caller.
pub(crate) fn save_output(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let mut path = path.to_owned();
    // Bound resolution even when the final symlink points back to itself.
    for _ in 0..=40 {
        #[cfg(unix)]
        if path.starts_with("/dev/fd") || path.starts_with("/proc/self/fd") {
            // A redirected descriptor can refer to a regular file. Its owner
            // still expects the output on that same file.
            return write(&mut OpenOptions::new().write(true).open(path)?);
        }
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_symlink() => {
                let target = fs::read_link(&path)?;
                path.pop();
                path.push(target);
                continue;
            }
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => return replace(&path, write),
            Err(e) => return Err(e.into()),
        }
        // Opening without truncation checks write access and gives streams a
        // single open handle for the entire write (important for FIFOs).
        let mut file = OpenOptions::new().write(true).open(&path)?;
        if !file.metadata()?.is_file() {
            return write(&mut file);
        }
        return replace(&path, write);
    }
    Err(Error::new(ErrorKind::InvalidInput, "too many symbolic links in output path").into())
}

/// Publish a complete file with a single same-directory rename.
pub(crate) fn replace(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    if path.file_name().is_none() {
        return Err(Error::new(ErrorKind::InvalidInput, "expected a file path").into());
    }
    let permissions = match fs::metadata(path) {
        Ok(meta) if !meta.is_file() => {
            return Err(Error::new(ErrorKind::InvalidInput, "expected a regular file").into());
        }
        #[cfg(windows)]
        Ok(meta) if meta.permissions().readonly() => {
            return Err(Error::new(ErrorKind::PermissionDenied, "destination is read-only").into());
        }
        Ok(meta) => Some(meta.permissions()),
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if permissions.is_some() {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let (temp, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!(".femtocut-{}-{id}.tmp", std::process::id());
        if path.file_name().is_some_and(|dest| dest.eq_ignore_ascii_case(name.as_str())) {
            continue;
        }
        let temp = path.with_file_name(name);
        match options.open(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };

    let result = (|| {
        write(&mut file)?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn failed_write_preserves_the_checkpoint_and_removes_the_temporary_file() {
        let dir = std::env::temp_dir().join(format!("femtocut-failed-save-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("trainer.state");
        fs::write(&path, b"previous checkpoint").unwrap();

        let result = replace(&path, |file| {
            file.write_all(b"partial replacement")?;
            Err(Error::other("write failed").into())
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&path).unwrap(), b"previous checkpoint");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        assert!(replace(Path::new(""), |_| Ok(())).is_err());
        assert!(replace(&dir, |_| Ok(())).is_err());
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
