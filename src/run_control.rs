//! Cooperative pause / cancel controls shared by every conversion backend.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Returned by a backend when the user asked to stop & save progress.
#[derive(Debug)]
pub struct RunCancelled;

impl std::fmt::Display for RunCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("run stopped by the user")
    }
}
impl std::error::Error for RunCancelled {}

#[derive(Default, Debug)]
pub struct RunControl {
    paused: AtomicBool,
    cancelled: AtomicBool,
}

impl RunControl {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }
    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }
    /// Returns true if now paused.
    pub fn toggle_pause(&self) -> bool {
        !self.paused.fetch_xor(true, Ordering::SeqCst)
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.resume(); // wake a paused worker so it can see the cancel
    }
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
    /// Block while paused. Ok(true) if it actually waited.
    pub fn wait_if_paused(&self) -> Result<bool, RunCancelled> {
        let mut waited = false;
        while self.is_paused() {
            waited = true;
            self.check()?;
            std::thread::sleep(Duration::from_millis(100));
        }
        self.check()?;
        Ok(waited)
    }
    pub fn check(&self) -> Result<(), RunCancelled> {
        if self.is_cancelled() {
            Err(RunCancelled)
        } else {
            Ok(())
        }
    }
}

static CURRENT: Mutex<Option<Arc<RunControl>>> = Mutex::new(None);

/// Make `run` the control the Pause/Stop buttons act on (or None).
pub fn register(run: Option<Arc<RunControl>>) {
    *CURRENT.lock().unwrap() = run;
}

pub fn current() -> Option<Arc<RunControl>> {
    CURRENT.lock().unwrap().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_wakes_a_paused_run() {
        let c = RunControl::new();
        assert!(c.toggle_pause());
        c.cancel();
        assert!(!c.is_paused());
        assert!(c.wait_if_paused().is_err());
    }
}
