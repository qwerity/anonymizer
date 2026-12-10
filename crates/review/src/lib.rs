//! Native application window: open a video, anonymize it with progress, then review the run.
//!
//! The review lists the review queue and leak candidates and shows any frame with its masks. A
//! reviewer can add or remove boxes over a frame range, then re-render and re-verify. Edits are
//! saved to `masks.edited.json` (never over `masks.json`), and the new video goes to
//! `anonymized.edited.mp4`.
//!
//! Everything but [`open`] is free of GPUI, so the review logic is tested without a window.

mod edit;
mod frames;
mod geometry;
mod latest;
mod process;
mod recent;
mod run;
mod session;
mod view;

pub use edit::{Edit, EditError, apply};
pub use geometry::{Fit, box_at, runs, timeline_index, timeline_span};
pub use process::{JobResult, Processing, Tracker, claim_output_dir, overall_fraction};
pub use run::{EDITED_MASKS, EDITED_VIDEO, ReviewQueue, Run, RunError};
pub use session::{BoxKind, RenderJob, RenderReport, ReviewError, Session};
pub use view::open;
#[cfg(feature = "shot")]
#[doc(hidden)]
pub use view::shot;
