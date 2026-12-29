//! Folder scanning and mirrored output shared by the CLI and desktop app.
use crate::media::{FileKind, detect_kind_from_path};
use anyhow::{Context, Result, ensure};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// Folders the system presents as one item. Rewriting files inside can break a
/// code signature or a library database, so their contents are only copied.
const PACKAGES: &[&str] = &[
    "app",
    "bundle",
    "framework",
    "photoslibrary",
    "fcpbundle",
    "imovielibrary",
    "logicx",
    "xcassets",
];

#[derive(Debug, Clone)]
pub struct Entry {
    pub source: PathBuf,
    /// Path below the scanned folder.
    pub relative: PathBuf,
    /// None for files that can only be copied.
    pub kind: Option<FileKind>,
    pub size: u64,
}

#[derive(Debug)]
pub struct Scan {
    pub root: PathBuf,
    pub name: OsString,
    /// Subfolders, parents first, including empty ones.
    pub dirs: Vec<PathBuf>,
    pub entries: Vec<Entry>,
    /// Symlinks and special files, which are never followed or copied.
    pub skipped: usize,
    pub errors: Vec<(PathBuf, String)>,
}

fn is_system_file(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with("._")
        || [".DS_Store", "Thumbs.db", "desktop.ini"]
            .iter()
            .any(|s| name.eq_ignore_ascii_case(s))
}

fn is_package(name: &OsStr) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|ext| PACKAGES.iter().any(|p| ext.eq_ignore_ascii_case(p)))
}

/// Turn a panic on one malformed file into an error, so a batch can go on.
pub fn guard<T>(job: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("internal error, the file may be damaged")))
}

/// List a folder at any depth. Unreadable items are reported, not fatal.
pub fn scan(root: &Path) -> Result<Scan> {
    // "." and ".." have no name of their own.
    let root = if root.file_name().is_some() {
        std::path::absolute(root)?
    } else {
        fs::canonicalize(root).with_context(|| format!("reading {}", root.display()))?
    };
    let name = root
        .file_name()
        .context("choose a folder, not a whole disk")?
        .to_owned();
    fs::read_dir(&root).with_context(|| format!("reading {}", root.display()))?;

    let mut out = Scan {
        root: root.clone(),
        dirs: Vec::new(),
        entries: Vec::new(),
        skipped: 0,
        errors: Vec::new(),
        name: name.clone(),
    };
    let mut pending = vec![(PathBuf::new(), is_package(&name))];
    while let Some((dir, packaged)) = pending.pop() {
        let path = root.join(&dir);
        let items = match fs::read_dir(&path) {
            Ok(items) => items,
            Err(e) => {
                out.errors.push((path, e.to_string()));
                continue;
            }
        };
        for item in items {
            let item = match item {
                Ok(item) => item,
                Err(e) => {
                    out.errors.push((path.clone(), e.to_string()));
                    continue;
                }
            };
            let name = item.file_name();
            let source = item.path();
            let relative = dir.join(&name);
            // Neither call follows symlinks, so a link cannot create a loop.
            let (file_type, size) = match item.metadata() {
                Ok(meta) => (meta.file_type(), meta.len()),
                Err(e) => {
                    out.errors.push((source, e.to_string()));
                    continue;
                }
            };
            if file_type.is_dir() {
                pending.push((relative.clone(), packaged || is_package(&name)));
                out.dirs.push(relative);
            } else if !file_type.is_file() {
                out.skipped += 1;
            } else if !is_system_file(&name) {
                let kind = detect_kind_from_path(&source).filter(|_| !packaged && size > 0);
                out.entries.push(Entry {
                    source,
                    relative,
                    kind,
                    size,
                });
            }
        }
    }
    out.dirs.sort();
    out.entries.sort_by(|a, b| a.relative.cmp(&b.relative));
    Ok(out)
}

/// `name_2.ext`, `name_3.ext` and so on. The first attempt keeps the name.
fn numbered(path: &Path, number: u64) -> PathBuf {
    if number < 2 {
        return path.to_owned();
    }
    let mut name = path.file_stem().unwrap_or_default().to_owned();
    name.push(format!("_{number}"));
    if let Some(ext) = path.extension() {
        name.push(".");
        name.push(ext);
    }
    path.with_file_name(name)
}

/// A new folder that repeats the structure of a scanned one.
#[derive(Debug, Clone)]
pub struct Mirror {
    source: PathBuf,
    pub root: PathBuf,
}

impl Mirror {
    /// Create `<name>_compressed` in `parent`, or beside the source. An
    /// existing folder is never reused.
    pub fn create(scan: &Scan, parent: Option<&Path>) -> Result<Self> {
        let parent = match parent {
            Some(parent) => parent,
            None => scan.root.parent().context("missing parent folder")?,
        };
        check_outside(&scan.root, parent)?;
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        let mut number = 1u64;
        loop {
            let mut name = scan.name.clone();
            name.push("_compressed");
            if number > 1 {
                name.push(format!("_{number}"));
            }
            let root = parent.join(name);
            match fs::create_dir(&root) {
                Ok(()) => return Self::fill(scan, root),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => number += 1,
                Err(e) => return Err(e).with_context(|| format!("creating {}", root.display())),
            }
        }
    }

    /// Create the output at an exact, unused path.
    pub fn create_at(scan: &Scan, root: &Path) -> Result<Self> {
        check_outside(&scan.root, root)?;
        if let Some(parent) = root.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(root).with_context(|| format!("creating {}", root.display()))?;
        Self::fill(scan, root.to_owned())
    }

    fn fill(scan: &Scan, root: PathBuf) -> Result<Self> {
        for dir in &scan.dirs {
            let path = root.join(dir);
            fs::create_dir_all(&path).with_context(|| format!("creating {}", path.display()))?;
        }
        Ok(Self {
            source: scan.root.clone(),
            root,
        })
    }

    /// Output path for a source file, with `ext` when its format changes. A
    /// converted file never takes a name that belongs to another source file.
    pub fn target(&self, relative: &Path, ext: Option<&str>) -> PathBuf {
        let converted = ext.filter(|ext| {
            !relative
                .extension()
                .is_some_and(|old| old.eq_ignore_ascii_case(ext))
        });
        let Some(ext) = converted else {
            return self.root.join(relative);
        };
        let wanted = relative.with_extension(ext);
        (1..)
            .map(|n| numbered(&wanted, n))
            .find(|p| !self.source.join(p).exists() && !self.root.join(p).exists())
            .map(|p| self.root.join(p))
            .expect("unbounded names")
    }

    /// Copy a source file unchanged.
    pub fn copy(&self, source: &Path, relative: &Path) -> Result<PathBuf> {
        let target = self.root.join(relative);
        // The folder may have appeared after the scan.
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        ensure!(!target.exists(), "{} already exists", target.display());
        if let Err(e) = fs::copy(source, &target) {
            let _ = fs::remove_file(&target);
            return Err(e).with_context(|| format!("copying {}", source.display()));
        }
        Ok(target)
    }
}

/// Writing into the source would mix copies with originals.
fn check_outside(source: &Path, output: &Path) -> Result<()> {
    let output = std::path::absolute(output)?;
    // The output may not exist yet, so resolve its nearest existing parent.
    let existing = output.ancestors().find_map(|p| fs::canonicalize(p).ok());
    let source = fs::canonicalize(source)?;
    ensure!(
        !existing.is_some_and(|p| p.starts_with(&source)),
        "the output folder must be outside {}",
        source.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("kroshka-folder-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn file(&self, path: &str, data: &[u8]) {
            let path = self.0.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, data).unwrap();
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_panic_becomes_an_error() {
        assert!(guard::<()>(|| panic!("bad file")).is_err());
        assert_eq!(guard(|| Ok(1)).unwrap(), 1);
    }

    #[test]
    fn scans_every_level_and_skips_system_files() {
        let t = Temp::new("scan");
        t.file("in/a/b/c/deep.PDF", b"x");
        t.file("in/notes.txt", b"x");
        t.file("in/zero.pdf", b"");
        t.file("in/Tool.app/icon.png", b"x");
        for junk in ["in/.DS_Store", "in/a/Thumbs.db", "in/a/._deep.pdf"] {
            t.file(junk, b"x");
        }
        fs::create_dir(t.0.join("in/empty")).unwrap();
        let scan = scan(&t.0.join("in/")).unwrap();
        let found: Vec<_> = scan
            .entries
            .iter()
            .map(|e| (e.relative.clone(), e.kind))
            .collect();
        let copied = |p: &str| (PathBuf::from(p), None);
        assert_eq!(
            found,
            [
                copied("Tool.app/icon.png"),
                (PathBuf::from("a/b/c/deep.PDF"), Some(FileKind::Pdf)),
                copied("notes.txt"),
                copied("zero.pdf"),
            ]
        );
        assert!(scan.dirs.contains(&PathBuf::from("empty")));
        assert_eq!(scan.name, "in");
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_counted_but_never_followed() {
        let t = Temp::new("links");
        t.file("in/a.pdf", b"x");
        std::os::unix::fs::symlink(t.0.join("in"), t.0.join("in/loop")).unwrap();
        std::os::unix::fs::symlink(t.0.join("in/a.pdf"), t.0.join("in/b.pdf")).unwrap();
        let scan = scan(&t.0.join("in")).unwrap();
        assert_eq!((scan.entries.len(), scan.skipped), (1, 2));
    }

    #[test]
    fn output_is_a_new_sibling_and_never_inside_the_source() {
        let t = Temp::new("mirror");
        t.file("v1.2/a/x.pdf", b"x");
        let scan = scan(&t.0.join("v1.2")).unwrap();
        let first = Mirror::create(&scan, None).unwrap();
        let second = Mirror::create(&scan, None).unwrap();
        assert_eq!(first.root, t.0.join("v1.2_compressed"));
        assert_eq!(second.root, t.0.join("v1.2_compressed_2"));
        assert!(first.root.join("a").is_dir());
        assert!(Mirror::create(&scan, Some(&t.0.join("v1.2/out"))).is_err());
        assert!(Mirror::create_at(&scan, &t.0.join("v1.2/new/deep")).is_err());
        assert!(!t.0.join("v1.2/out").exists() && !t.0.join("v1.2/new").exists());
    }

    #[test]
    fn converted_names_do_not_displace_real_files() {
        let t = Temp::new("names");
        for name in ["in/a.bmp", "in/a.png", "in/a_2.png", "in/b.BMP"] {
            t.file(name, b"x");
        }
        let mirror = Mirror::create(&scan(&t.0.join("in")).unwrap(), None).unwrap();
        let name = |p: &str, ext| mirror.target(Path::new(p), ext);
        assert_eq!(name("a.bmp", Some("png")), mirror.root.join("a_3.png"));
        assert_eq!(name("b.BMP", Some("png")), mirror.root.join("b.png"));
        assert_eq!(name("a.PNG", Some("png")), mirror.root.join("a.PNG"));
        assert_eq!(name("a.png", None), mirror.root.join("a.png"));
    }
}
