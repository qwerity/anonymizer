//! `anonymizer`: anonymize egocentric video, re-render from edited masks, verify outputs, and open
//! the application window (without a command, or with `review`).
//!
//! Exit codes of `anonymize`: 0 delivered, 2 rejected at QC, 3 delivered but needs review.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anon_core::{EdgeHeads, Params};
use anon_detect::Backend;
use anon_pipeline::{JobOptions, JobOutcome, Models, read_mask_log, render, render_copy, run_job, scan};
use anon_review::Run;
use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(name = "anonymizer", version, about = "Face anonymization for egocentric workplace video")]
struct Cli {
    /// Directory holding yunet_2023mar_dynamic.onnx and retinaface_r50.onnx [default: ./models, else
    /// the models directory of the installed package]
    #[arg(long, global = true)]
    models: Option<PathBuf>,
    /// Where the detectors run: auto uses the first GPU backend of this build that starts (CoreML on
    /// macOS; CUDA, then DirectML on Windows; CUDA on Linux) and falls back to the CPU. cpu gives
    /// bit-identical results run to run.
    #[arg(long, global = true, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// Without a command, the application window opens.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Auto,
    Cpu,
    Coreml,
    Cuda,
    Directml,
}

impl From<BackendArg> for Backend {
    fn from(arg: BackendArg) -> Self {
        match arg {
            BackendArg::Auto => Self::Auto,
            BackendArg::Cpu => Self::Cpu,
            BackendArg::Coreml => Self::CoreMl,
            BackendArg::Cuda => Self::Cuda,
            BackendArg::Directml => Self::DirectMl,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EdgeMode {
    Off,
    Review,
    Mask,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// QC, anonymize, verify and build the review queue; writes everything into --out.
    Anonymize {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Detect on every frame (baseline for comparisons).
        #[arg(long)]
        dense: bool,
        /// libx264, h264_videotoolbox or h264_nvenc.
        #[arg(long, default_value = "libx264")]
        encoder: String,
        #[arg(long)]
        no_verify: bool,
        /// Partial heads cut off by the top edge: ignore, send to review, or mask.
        #[arg(long, value_enum, default_value = "review")]
        edge_heads: EdgeMode,
        /// Width of the downscaled frame the detectors and tracker work on; larger finds smaller
        /// faces at a higher cost.
        #[arg(long, default_value_t = Params::default().analysis_width, value_parser = clap::value_parser!(u32).range(64..))]
        analysis_width: u32,
        /// Also run the primary detector at 2x the analysis width on every Nth keyframe; 0 disables.
        #[arg(long, default_value_t = Params::default().hires_every)]
        hires_every: u32,
        /// COCO YOLO person model (ONNX, fixed input size, as exported by Ultralytics). Faces are
        /// then also looked for, enlarged, in the head region of each person: for wide shots such
        /// as CCTV, where faces are a few pixels wide.
        #[arg(long)]
        persons: Option<PathBuf>,
        /// Score at which a face inside a person's head region is masked; needs --persons.
        #[arg(long, default_value_t = Params::default().head_face_score, requires = "persons")]
        head_face_score: f32,
    },
    /// Re-render from a (reviewer-edited) masks.json without running detection.
    Render {
        source: PathBuf,
        masks: PathBuf,
        out: PathBuf,
        #[arg(long, default_value = "libx264")]
        encoder: String,
        /// Stream-copy GOPs without masks and keep the source codec (VP9 sources; .webm/.mkv output).
        #[arg(long, conflicts_with = "reencode_all")]
        copy_unmasked: bool,
        /// With the source codec, re-encode every GOP (baseline for --copy-unmasked).
        #[arg(long)]
        reencode_all: bool,
    },
    /// Leak scan and SSIM of an anonymized output against its source and mask log.
    Verify { source: PathBuf, output: PathBuf, masks: PathBuf },
    /// Application window: open and anonymize videos, then review them; with RUN_DIR (an --out
    /// directory of `anonymize`), starts on its review.
    Review {
        run_dir: Option<PathBuf>,
        /// Source video, if it has moved since `anonymize` recorded it in report.json.
        #[arg(long)]
        source: Option<PathBuf>,
    },
}

fn models(cli: &Cli) -> Models {
    let dir = cli.models.clone().unwrap_or_else(|| {
        // Canonical, so a symlink onto PATH still finds the package beside the real binary.
        let exe_dir = std::env::current_exe()
            .and_then(std::fs::canonicalize)
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_owned));
        default_models_dir(Path::new("models"), exe_dir.as_deref())
    });
    Models::in_dir(&dir, cli.backend.into())
}

/// `local` if it exists (running from the source tree), else `<exe dir>/../models` (the `dist`
/// folder layout) or `<exe dir>/../Resources/models` (inside the macOS app bundle) if one exists, else
/// `local`, so the missing-model error names the usual place.
fn default_models_dir(local: &Path, exe_dir: Option<&Path>) -> PathBuf {
    if local.is_dir() {
        return local.to_owned();
    }
    exe_dir
        .into_iter()
        .flat_map(|dir| [dir.join("../models"), dir.join("../Resources/models")])
        .find(|dir| dir.is_dir())
        .unwrap_or_else(|| local.to_owned())
}

fn anonymize(input: &Path, out: &Path, params: Params, models: Models, no_verify: bool) -> Result<ExitCode> {
    let options = JobOptions { params, models, verify: !no_verify };
    let outcome =
        run_job(input, out, &options).with_context(|| format!("anonymizing {}", input.display()))?;
    Ok(match outcome {
        JobOutcome::Rejected { issues } => {
            eprintln!("REJECTED at QC: {issues:?}");
            ExitCode::from(2)
        }
        JobOutcome::Delivered { review_segments, summary } => {
            println!("{}", serde_json::to_string_pretty(&summary).context("printing the summary")?);
            ExitCode::from(if review_segments > 0 { 3 } else { 0 })
        }
    })
}

fn run(cli: &Cli) -> Result<ExitCode> {
    let Some(command) = &cli.command else { return review(cli, None, None) };
    match command {
        Command::Anonymize {
            input,
            out,
            dense,
            encoder,
            no_verify,
            edge_heads,
            analysis_width,
            hires_every,
            persons,
            head_face_score,
        } => {
            let edge_heads = match edge_heads {
                EdgeMode::Off => EdgeHeads::Off,
                EdgeMode::Review => EdgeHeads::Review,
                EdgeMode::Mask => EdgeHeads::Mask,
            };
            let params = Params {
                dense: *dense,
                encoder: encoder.clone(),
                edge_heads,
                analysis_width: *analysis_width,
                hires_every: *hires_every,
                head_face_score: *head_face_score,
                ..Params::default()
            };
            let models = Models { persons: persons.clone(), ..models(cli) };
            anonymize(input, out, params, models, *no_verify)
        }
        Command::Render { source, masks, out, encoder, copy_unmasked, reencode_all } => {
            let log = read_mask_log(masks)?;
            if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            }
            if *copy_unmasked || *reencode_all {
                let stats = render_copy(source, &log, out, !reencode_all)
                    .with_context(|| format!("rendering {}", out.display()))?;
                println!("{}", serde_json::to_string_pretty(&stats).context("printing stats")?);
            } else {
                let frames = render(source, &log, out, encoder, Params::default().crf)
                    .with_context(|| format!("rendering {}", out.display()))?;
                println!("rendered {frames} frames");
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Verify { source, output, masks } => {
            let log = read_mask_log(masks)?;
            let result = scan(source, output, &log.frames, &models(cli))
                .with_context(|| format!("verifying {}", output.display()))?;
            println!("{}", serde_json::to_string_pretty(&result).context("printing the result")?);
            Ok(ExitCode::from(if result.leak_candidates.is_empty() { 0 } else { 3 }))
        }
        Command::Review { run_dir, source } => review(cli, run_dir.as_deref(), source.as_deref()),
    }
}

/// Opens the application window, on the review of `run_dir` if given; returns when it is closed.
/// Only this path starts the GUI.
fn review(cli: &Cli, run_dir: Option<&Path>, source: Option<&Path>) -> Result<ExitCode> {
    let run = run_dir
        .map(|dir| Run::open(dir, source).with_context(|| format!("opening {}", dir.display())))
        .transpose()?;
    anon_review::open(run, models(cli));
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_found_locally_then_beside_the_binary() {
        let root = tempfile::tempdir().expect("temp dir");
        let (local, bin) = (root.path().join("models"), root.path().join("pkg/bin"));
        let packaged = root.path().join("pkg/models");
        std::fs::create_dir_all(&bin).expect("bin dir");
        assert_eq!(default_models_dir(&local, Some(&bin)), local);
        std::fs::create_dir_all(&packaged).expect("packaged models");
        assert_eq!(default_models_dir(&local, Some(&bin)), bin.join("../models"));
        assert_eq!(default_models_dir(&local, None), local);
        let app = root.path().join("App.app/Contents");
        std::fs::create_dir_all(app.join("Resources/models")).expect("bundled models");
        std::fs::create_dir_all(app.join("MacOS")).expect("bundle binary dir");
        assert_eq!(
            default_models_dir(&local, Some(&app.join("MacOS"))),
            app.join("MacOS/../Resources/models")
        );
        std::fs::create_dir_all(&local).expect("local models");
        assert_eq!(default_models_dir(&local, Some(&bin)), local);
    }
}
