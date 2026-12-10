//! Frames for the stage, decoded on a thread of their own.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anon_imgproc::{Bgr, ImageError, resize_area};
use anon_pipeline::obscure;
use anon_video::{Decoder, VideoError, frame_timestamps};
use futures::channel::mpsc::UnboundedSender;

use crate::latest::Latest;

/// Wider frames are scaled down before display; the stage is never larger than this.
const MAX_WIDTH: u32 = 1920;

/// Which file a frame is read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Video {
    /// The recorded video; frames are found by their pts in the mask log.
    Source,
    /// A rendered video, whose frames are found by position, as the pipeline's verify pairs them
    /// (its time base differs from the source's). `version` changes whenever the file is rewritten,
    /// so a decoder of the old file is never reused.
    Output { path: PathBuf, version: u64 },
}

/// One frame to show.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameRequest {
    pub index: usize,
    pub pts: i64,
    pub video: Video,
    /// Regions to obscure first (the preview view); `None` shows the frame as recorded.
    pub preview: Option<Vec<[i32; 4]>>,
    /// Bumped by the window on every request, so stale replies can be told apart.
    pub generation: u64,
}

/// A decoded frame, ready for the GPU: BGRA, 4 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Still {
    pub index: usize,
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

/// Why a frame could not be shown.
#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("no frame at pts {0}")]
    NotFound(i64),
    #[error("the rendered video has no frame {0}")]
    NoFrame(usize),
    #[error(transparent)]
    Video(#[from] VideoError),
    #[error(transparent)]
    Image(#[from] ImageError),
}

/// The decoder of the file last read, with the presentation timestamps of a rendered one.
struct Open {
    video: Video,
    decoder: Decoder,
    output_pts: Option<Vec<i64>>,
}

impl Open {
    fn new(source: &Path, video: &Video) -> Result<Self, VideoError> {
        Ok(match video {
            Video::Source => Self { video: Video::Source, decoder: Decoder::open(source)?, output_pts: None },
            Video::Output { path, .. } => Self {
                video: video.clone(),
                decoder: Decoder::open(path)?,
                output_pts: Some(frame_timestamps(path)?.0),
            },
        })
    }
}

/// Requests to the decoding thread. FFmpeg's decoder cannot move between threads, and one long-lived
/// decoder lets stepping through nearby frames decode forward instead of seeking.
#[derive(Debug)]
pub struct Frames {
    requests: Arc<Latest<FrameRequest>>,
    /// Under test, requests are decoded on the caller's thread: a reply sent from the frame thread
    /// would wake the window from outside gpui's test scheduler, which fails the test as
    /// non-deterministic.
    #[cfg(test)]
    inline: std::sync::Mutex<Inline>,
}

#[cfg(test)]
struct Inline {
    source: PathBuf,
    open: Option<Open>,
    replies: UnboundedSender<(u64, Result<Still, FrameError>)>,
}

#[cfg(test)]
impl std::fmt::Debug for Inline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inline").field("source", &self.source).finish_non_exhaustive()
    }
}

impl Frames {
    /// Starts the decoding thread for `source`; replies go to `replies` until `Frames` is dropped.
    ///
    /// # Errors
    /// An I/O error if the thread cannot be spawned.
    pub fn start(
        source: PathBuf,
        replies: UnboundedSender<(u64, Result<Still, FrameError>)>,
    ) -> std::io::Result<Self> {
        let requests = Arc::new(Latest::<FrameRequest>::default());
        #[cfg(test)]
        return Ok(Self { requests, inline: std::sync::Mutex::new(Inline { source, open: None, replies }) });
        #[cfg(not(test))]
        let inbox = Arc::clone(&requests);
        #[cfg(not(test))]
        std::thread::Builder::new().name("frames".to_owned()).spawn(move || {
            let mut open = None;
            while let Some(request) = inbox.take() {
                let generation = request.generation;
                let result = still(&mut open, &source, request);
                if replies.unbounded_send((generation, result)).is_err() {
                    break;
                }
            }
        })?;
        #[cfg(not(test))]
        Ok(Self { requests })
    }

    /// Asks for a frame; an earlier request not started yet is dropped.
    pub fn request(&self, request: FrameRequest) {
        #[cfg(test)]
        if let Ok(mut inline) = self.inline.lock() {
            let Inline { source, open, replies } = &mut *inline;
            let generation = request.generation;
            let _ = replies.unbounded_send((generation, still(open, source, request)));
            return;
        }
        self.requests.put(request);
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        self.requests.close();
    }
}

fn still(open: &mut Option<Open>, source: &Path, request: FrameRequest) -> Result<Still, FrameError> {
    let mut image = decode(open, source, &request)?;
    if let Some(regions) = &request.preview {
        obscure(&mut image, regions)?;
    }
    let image = fit_width(image, MAX_WIDTH)?;
    Ok(Still {
        index: request.index,
        generation: request.generation,
        width: image.width(),
        height: image.height(),
        bgra: to_bgra(&image),
    })
}

fn decode(open: &mut Option<Open>, source: &Path, request: &FrameRequest) -> Result<Bgr, FrameError> {
    let current = match open {
        Some(current) if current.video == request.video => current,
        _ => {
            // Close the old file before opening the next.
            *open = None;
            open.insert(Open::new(source, &request.video)?)
        }
    };
    let pts = match &current.output_pts {
        None => request.pts,
        Some(table) => *table.get(request.index).ok_or(FrameError::NoFrame(request.index))?,
    };
    match current.decoder.frame_at(pts) {
        Ok(Some(frame)) => Ok(frame.image),
        Ok(None) => Err(FrameError::NotFound(pts)),
        Err(error) => {
            // A failed decoder may be in any state; open a fresh one next time.
            *open = None;
            Err(error.into())
        }
    }
}

/// Scales `image` down to at most `max_width` pixels wide, never up.
fn fit_width(image: Bgr, max_width: u32) -> Result<Bgr, ImageError> {
    if image.width() <= max_width {
        return Ok(image);
    }
    let height = (u64::from(image.height()) * u64::from(max_width) / u64::from(image.width())).max(1);
    resize_area(&image, max_width, u32::try_from(height).unwrap_or(1))
}

fn to_bgra(image: &Bgr) -> Vec<u8> {
    image.as_bytes().as_chunks::<3>().0.iter().flat_map(|&[b, g, r]| [b, g, r, u8::MAX]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_frames_are_scaled_down_only() {
        let wide = Bgr::from_vec(40, 20, vec![9; 40 * 20 * 3]).expect("valid size");
        let fitted = fit_width(wide.clone(), 20).expect("scales");
        assert_eq!((fitted.width(), fitted.height()), (20, 10));
        let same = fit_width(wide, 40).expect("keeps");
        assert_eq!((same.width(), same.height()), (40, 20));
    }

    #[test]
    fn bgra_keeps_channel_order_and_is_opaque() {
        let image = Bgr::from_vec(2, 1, vec![1, 2, 3, 4, 5, 6]).expect("valid size");
        assert_eq!(to_bgra(&image), vec![1, 2, 3, 255, 4, 5, 6, 255]);
    }

    fn difference(a: &Bgr, b: &Bgr) -> f64 {
        let total: u64 = a.as_bytes().iter().zip(b.as_bytes()).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum();
        #[expect(clippy::cast_precision_loss, reason = "a test statistic")]
        let mean = total as f64 / a.as_bytes().len().max(1) as f64;
        mean
    }

    #[test]
    #[ignore = "needs a real run: REVIEW_RUN_DIR=<anonymize --out dir>, REVIEW_SOURCE=<its video>; \
                REVIEW_OUTPUT picks the rendered file (default anonymized.mp4)"]
    fn rendered_frames_line_up_with_the_source_by_position() {
        let var = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
        let (dir, source) = (var("REVIEW_RUN_DIR"), var("REVIEW_SOURCE"));
        let log = anon_pipeline::read_mask_log(&dir.join("masks.json")).expect("reads masks.json");
        let name = std::env::var("REVIEW_OUTPUT").unwrap_or_else(|_| crate::run::DELIVERED_VIDEO.to_owned());
        let output = Video::Output { path: dir.join(name), version: 0 };
        let frames = log.frames.len();
        let (mut src, mut out) = (None, None);
        let at = |open: &mut Option<Open>, video: &Video, index: usize| {
            let pts = log.frames.get(index).map_or(i64::MAX, |f| f.pts);
            let request = FrameRequest { index, pts, video: video.clone(), preview: None, generation: 0 };
            decode(open, &source, &request)
        };
        // The last check goes backwards, so it seeks.
        for index in [1, frames / 2, frames - 2, 10] {
            let rendered = at(&mut out, &output, index).expect("decodes the output");
            let here = difference(&rendered, &at(&mut src, &Video::Source, index).expect("decodes"));
            for other in [index - 1, index + 1] {
                let there = difference(&rendered, &at(&mut src, &Video::Source, other).expect("decodes"));
                assert!(here < there, "output frame {index}: {here:.2} vs source frame {other}: {there:.2}");
            }
        }
        assert_eq!(out.as_ref().and_then(|o| o.output_pts.as_ref()).map(Vec::len), Some(frames));
        at(&mut out, &output, 0).expect("first frame");
        at(&mut out, &output, frames - 1).expect("last frame");
        assert!(matches!(at(&mut out, &output, frames), Err(FrameError::NoFrame(_))));
    }
}
