//! Per-stage wall-clock accounting.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde::Serialize;

/// Seconds and call counts per named stage.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageTimer {
    stages: BTreeMap<&'static str, (Duration, u64)>,
}

/// One stage in the report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StageSummary {
    pub s: f64,
    pub calls: u64,
}

impl StageTimer {
    /// Runs `f` and adds its wall time to `stage`.
    pub fn time<T>(&mut self, stage: &'static str, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.add(stage, start.elapsed());
        out
    }

    /// Adds an already measured duration to `stage` as one call.
    pub fn add(&mut self, stage: &'static str, elapsed: Duration) {
        let entry = self.stages.entry(stage).or_default();
        entry.0 += elapsed;
        entry.1 += 1;
    }

    /// `{stage: {"s": seconds, "calls": n}}`, rounded for reporting.
    #[must_use]
    pub fn summary(&self) -> BTreeMap<&'static str, StageSummary> {
        self.stages
            .iter()
            .map(|(k, (d, n))| (*k, StageSummary { s: crate::round(d.as_secs_f64(), 3), calls: *n }))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_calls_per_stage() {
        let mut timer = StageTimer::default();
        assert_eq!(timer.time("a", || 1) + timer.time("a", || 2), 3);
        timer.time("b", || ());
        let summary = timer.summary();
        assert_eq!(summary["a"].calls, 2);
        assert_eq!(summary["b"].calls, 1);
    }
}
