//! The videos reviewed lately, kept in a small JSON file so the start screen can list them.

use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Entries kept, newest first.
pub const MAX_RECENT: usize = 8;
const FILE_NAME: &str = "recent.json";

/// A video and the run folder its review was opened from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recent {
    pub video: PathBuf,
    pub run: PathBuf,
    /// Seconds since the Unix epoch when the review was last opened.
    pub opened: u64,
}

impl Recent {
    /// An entry for `run` (made from `video`) opened now.
    #[must_use]
    pub fn now(video: PathBuf, run: PathBuf) -> Self {
        let opened = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        Self { video, run, opened }
    }
}

/// Where the list is stored: the per-user application data folder, or `None` where there is no home
/// folder.
#[must_use]
pub fn default_file() -> Option<PathBuf> {
    let base = if cfg!(target_os = "macos") {
        std::env::home_dir()?.join("Library/Application Support/Anonymizer")
    } else if cfg!(target_os = "windows") {
        PathBuf::from(std::env::var_os("APPDATA")?).join("Anonymizer")
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::home_dir().map(|h| h.join(".local/share")))?
            .join("anonymizer")
    };
    Some(base.join(FILE_NAME))
}

/// Reads the list; a missing or unreadable file gives an empty one, since the list is only a
/// convenience.
#[must_use]
pub fn load(file: &Path) -> Vec<Recent> {
    std::fs::read(file)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Vec<Recent>>(&bytes).ok())
        .map(|mut list| {
            list.truncate(MAX_RECENT);
            list
        })
        .unwrap_or_default()
}

/// `entry` first, followed by the others except an earlier entry for the same run, at most
/// [`MAX_RECENT`] in all.
#[must_use]
pub fn push(list: &[Recent], entry: Recent) -> Vec<Recent> {
    let mut out = Vec::with_capacity(MAX_RECENT);
    out.extend(list.iter().filter(|r| r.run != entry.run).take(MAX_RECENT - 1).cloned());
    out.insert(0, entry);
    out
}

/// Writes the list, creating its folder; replaces the file atomically so a crash cannot leave half
/// a list.
///
/// # Errors
/// The folder or file cannot be written.
pub fn save(file: &Path, list: &[Recent]) -> io::Result<()> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let json = serde_json::to_vec_pretty(list).map_err(io::Error::other)?;
    let partial = file.with_extension("json.partial");
    std::fs::write(&partial, json)?;
    std::fs::rename(&partial, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(run: &str, opened: u64) -> Recent {
        Recent { video: PathBuf::from(format!("{run}.mp4")), run: PathBuf::from(run), opened }
    }

    #[test]
    fn reopening_a_run_moves_it_to_the_top_without_a_duplicate() {
        let list = vec![entry("a", 3), entry("b", 2), entry("c", 1)];
        let list = push(&list, entry("b", 4));
        assert_eq!(list.iter().map(|r| r.run.to_str().unwrap_or("")).collect::<Vec<_>>(), ["b", "a", "c"]);
        assert_eq!(list[0].opened, 4);
    }

    #[test]
    fn the_list_keeps_the_newest_entries_only() {
        let list = (0..20).fold(Vec::new(), |list, n| push(&list, entry(&n.to_string(), n)));
        assert_eq!(list.len(), MAX_RECENT);
        assert_eq!(list[0].run, PathBuf::from("19"));
    }

    #[test]
    fn saved_lists_load_back_and_bad_files_load_empty() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("nested/recent.json");
        assert!(load(&file).is_empty());
        let list = vec![entry("a", 1), entry("b", 2)];
        save(&file, &list).expect("saves");
        assert_eq!(load(&file), list);
        std::fs::write(&file, b"{not json").expect("writes");
        assert!(load(&file).is_empty());
    }
}
