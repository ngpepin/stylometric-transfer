//! Cooperative cancellation and progress reporting for long tool calls.
//!
//! A rewrite can take many minutes. Requests in flight cannot be aborted
//! safely, so the pipeline checks for cancellation between provider calls and
//! during backoff, and reports progress at the same points.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Error returned by a run that stopped because its caller cancelled it.
pub const CANCELLED: &str = "request cancelled by the client";

/// Receives completed steps, total steps and a short description.
pub type ProgressFn = dyn Fn(u64, u64, &str) + Send + Sync;

/// Handle shared between a running tool call and the transport that started it.
///
/// The default handle never cancels and discards progress.
#[derive(Clone, Default)]
pub struct RunControl {
    cancelled: Option<Arc<AtomicBool>>,
    progress: Option<Arc<ProgressFn>>,
}

impl std::fmt::Debug for RunControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunControl")
            .field("cancelled", &self.is_cancelled())
            .field("reports_progress", &self.progress.is_some())
            .finish()
    }
}

impl RunControl {
    pub fn new(cancelled: Arc<AtomicBool>, progress: Option<Arc<ProgressFn>>) -> Self {
        Self {
            cancelled: Some(cancelled),
            progress,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Stop the run when the caller no longer wants the result.
    pub fn check(&self) -> Result<(), String> {
        if self.is_cancelled() {
            Err(CANCELLED.to_string())
        } else {
            Ok(())
        }
    }

    pub fn report(&self, done: u64, total: u64, message: &str) {
        if let Some(progress) = &self.progress {
            progress(done, total, message);
        }
    }

    /// Sleep, waking early when the run is cancelled.
    pub fn pause(&self, duration: Duration) -> Result<(), String> {
        let deadline = Instant::now() + duration;
        loop {
            self.check()?;
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(());
            }
            std::thread::sleep(left.min(Duration::from_millis(100)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_interrupts_a_pause() {
        let flag = Arc::new(AtomicBool::new(false));
        let control = RunControl::new(flag.clone(), None);
        assert!(control.pause(Duration::from_millis(1)).is_ok());
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            flag.store(true, Ordering::Relaxed);
        });
        let started = Instant::now();
        assert_eq!(
            control.pause(Duration::from_secs(30)).unwrap_err(),
            CANCELLED
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        canceller.join().unwrap();
        assert!(RunControl::default().check().is_ok());
    }
}
