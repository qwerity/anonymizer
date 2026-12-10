//! Saves screenshots of the window, rendered off-screen: `shot <out dir> [video | run dir]`.

use std::path::{Path, PathBuf};

use anon_detect::Backend;
use anon_pipeline::Models;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let out =
        PathBuf::from(args.next().ok_or_else(|| anyhow::anyhow!("usage: shot <out dir> [video | run dir]"))?);
    let open = args.next().map(PathBuf::from);
    std::fs::create_dir_all(&out)?;
    let models =
        Models::in_dir(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")), Backend::Cpu);
    anon_review::shot::capture(models, open, &out)
}
