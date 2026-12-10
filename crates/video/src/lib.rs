//! Video I/O through the FFmpeg libraries.
//!
//! Bindings are used instead of the `ffmpeg` command line because the pipeline must write every
//! output frame at its exact source timestamp and copy untouched packets bit for bit; neither is
//! reliable through a raw-video pipe.

mod colour;
mod decode;
mod encode;
mod probe;
mod selective;
mod timing;

use std::path::{Path, PathBuf};
use std::sync::Once;

pub use colour::Colour;
pub use decode::{DecodedFrame, Decoder};
pub use encode::{Encoder, EncoderSettings};
pub use probe::{QcReport, VideoInfo, probe, qc_report};
pub use selective::{SelectiveStats, render_selective};
pub use timing::{TimingCheck, frame_timestamps, timing_check};

/// A rational number such as a time base or frame rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Ratio {
    pub num: i32,
    pub den: i32,
}

impl Ratio {
    /// The value as a float; zero when the denominator is zero.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        if self.den == 0 { 0.0 } else { f64::from(self.num) / f64::from(self.den) }
    }
}

impl From<ffmpeg_next::Rational> for Ratio {
    fn from(r: ffmpeg_next::Rational) -> Self {
        Self { num: r.numerator(), den: r.denominator() }
    }
}

impl From<Ratio> for ffmpeg_next::Rational {
    fn from(r: Ratio) -> Self {
        Self::new(r.num, r.den)
    }
}

/// Errors from video I/O.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    #[error("{action} {path}: {source}")]
    Ffmpeg {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: ffmpeg_next::Error,
    },
    #[error("{path} has no video stream")]
    NoVideo { path: PathBuf },
    #[error("encoder {0} is not available in this FFmpeg build")]
    EncoderMissing(String),
    #[error("frame is {got:?}, encoder expects {expected:?}")]
    FrameSize { got: (u32, u32), expected: (u32, u32) },
    #[error("decoded frame has no timestamp in {path}")]
    NoTimestamp { path: PathBuf },
    #[error("{0}")]
    Image(#[from] anon_imgproc::ImageError),
    #[error("selective copy supports VP9 sources only, {path} is {codec}")]
    UnsupportedCopy { path: PathBuf, codec: String },
    #[error("frame with pts {pts} is missing from the mask log")]
    MissingMasks { pts: i64 },
}

/// Initialises FFmpeg once per process and silences its console logging; errors are returned
/// through [`VideoError`] instead.
pub fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        // Registration cannot fail on FFmpeg 4+, where it is a no-op kept for compatibility.
        let _ = ffmpeg_next::init();
        ffmpeg_next::util::log::set_level(ffmpeg_next::util::log::Level::Fatal);
    });
}

fn ff_error(action: &'static str, path: &Path) -> impl FnOnce(ffmpeg_next::Error) -> VideoError + use<> {
    let path = path.to_owned();
    move |source| VideoError::Ffmpeg { action, path, source }
}
