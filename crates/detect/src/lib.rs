//! Face detectors running on ONNX Runtime.
//!
//! [`YuNet`] is the primary detector (boxes and five landmarks); [`RetinaFace`] is the independently
//! trained verifier. Both return [`Detection`]s in the pixels of the image they were given.

mod nms;
mod persons;
mod retinaface;
mod sessions;
mod yunet;

use std::path::Path;
use std::sync::OnceLock;

pub use anon_core::Detection;
pub use nms::nms;
pub use persons::{Person, Persons};
pub use retinaface::RetinaFace;
pub use yunet::YuNet;

use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;

/// Errors from loading or running a detector.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DetectError {
    #[error("cannot load detector model {path}: {message}")]
    Load { path: String, message: String },
    #[error("detector inference failed: {0}")]
    Inference(String),
    #[error("unexpected detector output {name} with shape {dims:?}")]
    OutputShape { name: String, dims: Vec<i64> },
}

/// Where inference runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    /// ONNX Runtime's CPU kernels: deterministic and numerically closest to the reference.
    #[default]
    Cpu,
    /// Apple's CoreML (GPU and neural engine); unsupported nodes run on the CPU. macOS builds only.
    CoreMl,
    /// NVIDIA CUDA. Linux (x86_64, aarch64) and Windows x86_64 builds; needs the CUDA 13 and cuDNN
    /// runtime libraries on the machine.
    Cuda,
    /// DirectML, any DirectX 12 GPU. Windows builds only.
    DirectMl,
    /// The first of [`Backend::gpus`] that opens on this machine, else the CPU.
    Auto,
}

impl Backend {
    /// The GPU backends this build supports, in the order [`Backend::Auto`] tries them.
    #[must_use]
    pub const fn gpus() -> &'static [Self] {
        if cfg!(target_os = "macos") {
            &[Self::CoreMl]
        } else if cfg!(target_os = "windows") && cfg!(target_arch = "x86_64") {
            &[Self::Cuda, Self::DirectMl]
        } else if cfg!(target_os = "windows") {
            &[Self::DirectMl]
        } else if cfg!(all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )) {
            &[Self::Cuda]
        } else {
            &[]
        }
    }

    /// A short name for logs and reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::CoreMl => "CoreML",
            Self::Cuda => "CUDA",
            Self::DirectMl => "DirectML",
            Self::Auto => "auto",
        }
    }

    /// The execution provider of a GPU backend, set to fail loudly rather than run on the CPU.
    fn provider(self) -> Result<Option<ExecutionProviderDispatch>, String> {
        if !matches!(self, Self::Cpu | Self::Auto) && !Self::gpus().contains(&self) {
            return Err(format!("this build has no {} support", self.name()));
        }
        Ok(match self {
            Self::Cpu | Self::Auto => None,
            #[cfg(target_os = "macos")]
            Self::CoreMl => Some(ort::ep::CoreML::default().build().error_on_failure()),
            #[cfg(any(
                all(
                    target_os = "linux",
                    target_env = "gnu",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ),
                all(target_os = "windows", target_arch = "x86_64")
            ))]
            Self::Cuda => Some(ort::ep::CUDA::default().build().error_on_failure()),
            #[cfg(target_os = "windows")]
            Self::DirectMl => Some(ort::ep::DirectML::default().build().error_on_failure()),
            #[allow(unreachable_patterns, reason = "the arms above depend on the target")]
            _ => None,
        })
    }
}

/// ONNX Runtime allows one environment per process, so it is created once and shared.
fn environment() -> Result<&'static Environment, String> {
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| ort::environment::init().with_name("anonymizer").build().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

/// Opens an ONNX model on `backend`, fixing the named symbolic dimensions. A GPU backend that cannot
/// start is an error, never a silent switch to the CPU; [`Backend::Auto`] is opened on the CPU here
/// (resolve it with [`open`] instead).
fn load_session(model: &Path, backend: Backend, dimensions: &[(&str, i64)]) -> Result<Session, DetectError> {
    let load_error = |message: String| DetectError::Load { path: model.display().to_string(), message };
    if !model.is_file() {
        return Err(load_error("file not found".to_owned()));
    }
    let mut builder =
        Session::builder(environment().map_err(load_error)?).map_err(|e| load_error(e.to_string()))?;
    if let Some(provider) = backend.provider().map_err(load_error)? {
        builder = builder
            .with_execution_providers([provider])
            .map_err(|e| load_error(format!("{} unavailable: {e}", backend.name())))?;
    }
    for &(name, size) in dimensions {
        builder = builder.with_dimension_override(name, size).map_err(|e| load_error(e.to_string()))?;
    }
    builder.commit_from_file(model).map_err(|e| load_error(e.to_string()))
}

/// Opens `model` on `backend`, returning the backend it actually runs on. [`Backend::Auto`] tries
/// each of [`Backend::gpus`] in turn and falls back to the CPU; the others fail if they cannot start.
fn open(
    model: &Path,
    backend: Backend,
    dimensions: &[(&str, i64)],
) -> Result<(Session, Backend), DetectError> {
    if backend != Backend::Auto {
        return Ok((load_session(model, backend, dimensions)?, backend));
    }
    if model.is_file() {
        for &gpu in Backend::gpus() {
            if let Ok(session) = load_session(model, gpu, dimensions) {
                return Ok((session, gpu));
            }
        }
    }
    Ok((load_session(model, Backend::Cpu, dimensions)?, Backend::Cpu))
}

/// The GPU backend that really runs a model on this machine, found by opening `model` (a YuNet
/// file) with `backend` (a GPU, or [`Backend::Auto`] for the first that starts) and detecting on a
/// blank frame; `None` when it does not start, or the model cannot be read. Takes up to a few
/// seconds (CoreML compiles the model).
#[must_use]
pub fn probe_gpu(model: &Path, backend: Backend) -> Option<Backend> {
    if Backend::gpus().is_empty() || backend == Backend::Cpu {
        return None;
    }
    let mut yunet = YuNet::load(model, backend, 0.5).ok()?;
    let blank = anon_imgproc::Bgr::zeros(160, 90).ok()?;
    yunet.detect(&blank).ok()?;
    Some(yunet.backend()).filter(|b| *b != Backend::Cpu)
}

/// The processor's marketing name (for example `Apple M4 Pro`) where the OS reports it (macOS).
#[must_use]
pub fn processor_name() -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    let name = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (output.status.success() && !name.is_empty()).then_some(name)
}

fn inference(error: ort::Error) -> DetectError {
    DetectError::Inference(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use anon_imgproc::Bgr;

    use super::*;

    fn model(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models").join(name)
    }

    /// What `Auto` must pick: CoreML is always there on macOS; elsewhere the GPU of the build may be
    /// absent from the machine (CI runners have none), so any GPU of the build or the CPU will do.
    fn assert_auto_choice(backend: Backend) {
        if cfg!(target_os = "macos") {
            assert_eq!(backend, Backend::CoreMl);
        } else {
            assert!(backend == Backend::Cpu || Backend::gpus().contains(&backend), "{backend:?}");
        }
    }

    #[test]
    fn auto_runs_on_a_gpu_of_this_build_or_the_cpu() -> Result<(), DetectError> {
        let mut yunet = YuNet::load(&model("yunet_2023mar_dynamic.onnx"), Backend::Auto, 0.5)?;
        let image = Bgr::zeros(160, 90).map_err(|e| DetectError::Inference(e.to_string()))?;
        assert!(yunet.detect(&image)?.is_empty());
        assert_auto_choice(yunet.backend());
        let mut retina = RetinaFace::load(&model("retinaface_r50.onnx"), Backend::Auto, 0.5)?;
        assert!(retina.detect(&image)?.is_empty());
        assert_auto_choice(retina.backend());
        Ok(())
    }

    #[test]
    fn a_backend_this_build_lacks_is_an_error_not_a_cpu_run() {
        let missing = [Backend::CoreMl, Backend::Cuda, Backend::DirectMl]
            .into_iter()
            .filter(|b| !Backend::gpus().contains(b));
        for backend in missing {
            let result = RetinaFace::load(&model("retinaface_r50.onnx"), backend, 0.5);
            assert!(
                matches!(&result, Err(DetectError::Load { message, .. }) if message.contains(backend.name())),
                "{backend:?}"
            );
        }
    }

    #[test]
    fn the_probe_finds_a_gpu_of_this_build_that_starts() {
        let yunet = model("yunet_2023mar_dynamic.onnx");
        assert_auto_choice(probe_gpu(&yunet, Backend::Auto).unwrap_or(Backend::Cpu));
        if cfg!(target_os = "macos") {
            assert_eq!(probe_gpu(&yunet, Backend::CoreMl), Some(Backend::CoreMl));
        }
        assert_eq!(probe_gpu(&yunet, Backend::Cpu), None);
        assert_eq!(probe_gpu(Path::new("no-such-model.onnx"), Backend::Auto), None);
        if cfg!(target_os = "macos") {
            assert!(processor_name().is_some_and(|n| !n.is_empty()));
        }
    }

    #[test]
    fn auto_with_a_missing_model_reports_the_file() {
        let result = YuNet::load(Path::new("no-such-model.onnx"), Backend::Auto, 0.5);
        assert!(matches!(result, Err(DetectError::Load { message, .. }) if message == "file not found"));
        let result = RetinaFace::load(Path::new("no-such-model.onnx"), Backend::Auto, 0.5);
        assert!(matches!(result, Err(DetectError::Load { message, .. }) if message == "file not found"));
    }
}
