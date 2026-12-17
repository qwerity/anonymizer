//! Metadata sidecar: allow-listed source metadata plus the provenance of the run.

use std::io::Read;
use std::path::Path;

use anon_core::Params;
use anon_video::VideoInfo;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{Models, PipelineError, io_error};

/// Container tags that are kept; every other tag can carry identity or location.
const ALLOWED_TAGS: [&str; 2] = ["creation_time", "timecode"];

/// Hex SHA-256 of a file, streamed.
fn sha256(path: &Path) -> Result<String, PipelineError> {
    let mut file = std::fs::File::open(path).map_err(io_error("cannot open", path))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(io_error("cannot read", path))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Builds the sidecar: kept tags, names of stripped tags, stream facts, source hash, model hashes
/// and parameters. The source path is not recorded, since it can contain names; the hash links
/// output to source for audits.
///
/// # Errors
/// [`PipelineError::Io`] if the source or a model cannot be read.
pub fn build(src: &Path, info: &VideoInfo, params: &Params, models: &Models) -> Result<Value, PipelineError> {
    let allowed = |k: &str| ALLOWED_TAGS.contains(&k.to_lowercase().as_str());
    let kept: serde_json::Map<String, Value> =
        info.tags.iter().filter(|(k, _)| allowed(k)).map(|(k, v)| (k.clone(), json!(v))).collect();
    let stripped: Vec<&String> = info.tags.keys().filter(|k| !allowed(k)).collect();
    let audio = if info.has_audio && !params.keep_audio { "dropped" } else { "none" };
    let model_hash = |path: &Path| -> Result<(String, Value), PipelineError> {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok((name, json!(sha256(path)?)))
    };
    let mut model_hashes: serde_json::Map<String, Value> =
        [model_hash(&models.yunet)?, model_hash(&models.retinaface)?].into_iter().collect();
    if let Some(persons) = &models.persons {
        let (name, hash) = model_hash(persons)?;
        model_hashes.insert(name, hash);
    }
    Ok(json!({
        "source_sha256": sha256(src)?,
        "video": {
            "codec": info.codec,
            "width": info.width,
            "height": info.height,
            "avg_frame_rate": format!("{}/{}", info.avg_frame_rate.num, info.avg_frame_rate.den),
            "duration_s": info.duration_s,
            "frames": info.frames,
        },
        "kept_tags": kept,
        "stripped_tags": stripped,
        "audio": audio,
        "models": model_hashes,
        "params": params,
    }))
}
