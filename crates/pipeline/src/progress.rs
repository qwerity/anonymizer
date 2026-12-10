//! Progress reports of a running job, for interfaces that show a progress bar.

/// The part of a job that is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Detecting, tracking and masking faces, and encoding the output.
    Anonymize,
    /// Scanning the output for leaks and measuring SSIM.
    Verify,
}

/// `done` of `total` frames of `stage` are through. `total` comes from the container's packet
/// count, so `done` can end slightly above or below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub stage: Stage,
    pub done: u64,
    pub total: u64,
}
