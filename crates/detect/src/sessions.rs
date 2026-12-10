//! ONNX Runtime sessions for models with symbolic input sizes.

use std::path::{Path, PathBuf};

use ort::session::Session;

use crate::{Backend, DetectError, load_session, open};

/// Names of a model's symbolic input dimensions, and values for any others (such as batch).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub height: &'static str,
    pub width: &'static str,
    pub fixed: &'static [(&'static str, i64)],
}

/// CoreML compiles a model for one input shape and fails on symbolic ones, so on that backend
/// each padded input size gets its own session; a video uses at most two sizes.
pub(crate) enum Sessions {
    Shared(Session, Backend),
    /// With `fallback`, a CoreML session that fails to open replaces everything with one CPU session.
    PerSize {
        model: PathBuf,
        shape: Shape,
        cache: Vec<((usize, usize), Session)>,
        fallback: bool,
    },
}

impl Sessions {
    /// Opens `model` on `backend`: per input size on CoreML (chosen by name or by
    /// [`Backend::Auto`], which then falls back to the CPU if CoreML fails), else one session.
    pub(crate) fn load(model: &Path, backend: Backend, shape: Shape) -> Result<Self, DetectError> {
        Ok(match backend {
            Backend::CoreMl if Backend::gpus().contains(&Backend::CoreMl) => {
                Self::per_size(model, shape, false)?
            }
            Backend::Auto if Backend::gpus().first() == Some(&Backend::CoreMl) => {
                Self::per_size(model, shape, true)?
            }
            Backend::Cpu | Backend::CoreMl | Backend::Cuda | Backend::DirectMl | Backend::Auto => {
                let (session, backend) = open(model, backend, &[])?;
                Self::Shared(session, backend)
            }
        })
    }

    /// The backend inference runs on (never [`Backend::Auto`]).
    pub(crate) const fn backend(&self) -> Backend {
        match self {
            Self::Shared(_, backend) => *backend,
            Self::PerSize { .. } => Backend::CoreMl,
        }
    }

    fn per_size(model: &Path, shape: Shape, fallback: bool) -> Result<Self, DetectError> {
        if !model.is_file() {
            return Err(DetectError::Load {
                path: model.display().to_string(),
                message: "file not found".to_owned(),
            });
        }
        Ok(Self::PerSize { model: model.to_owned(), shape, cache: Vec::new(), fallback })
    }

    /// The session for a padded input of `pw` x `ph`, opening it on first use.
    pub(crate) fn get(&mut self, pw: usize, ph: usize) -> Result<&mut Session, DetectError> {
        if let Self::PerSize { model, shape, cache, fallback } = self
            && !cache.iter().any(|(size, _)| *size == (pw, ph))
        {
            let mut dims = vec![(shape.height, dimension(ph)?), (shape.width, dimension(pw)?)];
            dims.extend_from_slice(shape.fixed);
            match load_session(model, Backend::CoreMl, &dims) {
                Ok(session) => cache.push(((pw, ph), session)),
                Err(_) if *fallback => {
                    *self = Self::Shared(load_session(model, Backend::Cpu, &[])?, Backend::Cpu)
                }
                Err(error) => return Err(error),
            }
        }
        match self {
            Self::Shared(session, _) => Ok(session),
            Self::PerSize { cache, .. } => cache
                .iter_mut()
                .find(|(size, _)| *size == (pw, ph))
                .map(|(_, session)| session)
                .ok_or_else(|| DetectError::Inference("no session for this input size".to_owned())),
        }
    }
}

fn dimension(size: usize) -> Result<i64, DetectError> {
    i64::try_from(size).map_err(|_| DetectError::Inference(format!("input size {size} out of range")))
}
