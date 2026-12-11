//! Time limits of node attempts, Python's `TimeoutPolicy`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tokio::time::Instant;

use langchain_core::{Error, Result, TimeoutKind};
use serde::{Deserialize, Serialize};

/// Which signals refresh an idle limit, Python's `refresh_on`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefreshOn {
    /// `"auto"`: the progress a node shows (stream output, model chunks,
    /// tool events, custom events, the start and end of what it runs) and
    /// explicit [`heartbeat`](crate::Context::heartbeat)s.
    #[default]
    Auto,
    /// `"heartbeat"`: only explicit
    /// [`heartbeat`](crate::Context::heartbeat)s.
    Heartbeat,
}

/// Time limits of one node attempt, Python's `TimeoutPolicy`. A node that
/// exceeds one fails with [`Error::NodeTimeout`], which the default retry
/// policy retries, as in Python.
///
/// A [`Duration`] converts into a policy with only a
/// [`run_timeout`](Self::run_timeout), as Python reads a number.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TimeoutPolicy {
    /// Hard cap on one attempt; never refreshed.
    #[serde(default, with = "seconds")]
    pub run_timeout: Option<Duration>,
    /// Longest an attempt may go without progress.
    #[serde(default, with = "seconds")]
    pub idle_timeout: Option<Duration>,
    /// What counts as progress for `idle_timeout`.
    #[serde(default)]
    pub refresh_on: RefreshOn,
}

impl From<Duration> for TimeoutPolicy {
    fn from(run_timeout: Duration) -> Self {
        Self { run_timeout: Some(run_timeout), ..Self::default() }
    }
}

impl TimeoutPolicy {
    /// A policy with a hard cap on each attempt.
    pub fn run(run_timeout: Duration) -> Self {
        Self::from(run_timeout)
    }

    /// A policy with a limit on the time without progress.
    pub fn idle(idle_timeout: Duration) -> Self {
        Self { idle_timeout: Some(idle_timeout), ..Self::default() }
    }

    /// Also caps each attempt.
    #[must_use]
    pub fn with_run_timeout(mut self, run_timeout: Duration) -> Self {
        self.run_timeout = Some(run_timeout);
        self
    }

    /// Also limits the time without progress.
    #[must_use]
    pub fn with_idle_timeout(mut self, idle_timeout: Duration) -> Self {
        self.idle_timeout = Some(idle_timeout);
        self
    }

    /// Sets what refreshes the idle limit.
    #[must_use]
    pub fn with_refresh_on(mut self, refresh_on: RefreshOn) -> Self {
        self.refresh_on = refresh_on;
        self
    }

    /// Python's `TimeoutPolicy.coerce`: a limit of zero fails with
    /// [`Error::Value`] `run_timeout must be greater than 0` (or
    /// `idle_timeout ...`); a policy without limits is no policy.
    pub fn coerce(self) -> Result<Option<Self>> {
        for (limit, field) in
            [(self.run_timeout, "run_timeout"), (self.idle_timeout, "idle_timeout")]
        {
            if limit.is_some_and(|limit| limit.is_zero()) {
                return Err(Error::Value(format!("{field} must be greater than 0")));
            }
        }
        Ok((self.run_timeout.is_some() || self.idle_timeout.is_some()).then_some(self))
    }
}

/// Seconds as a JSON number, as Python's policy holds them.
mod seconds {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        value: &Option<Duration>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(duration) => serializer.serialize_f64(duration.as_secs_f64()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Duration>, D::Error> {
        let seconds = Option::<f64>::deserialize(deserializer)?;
        Ok(seconds.and_then(|seconds| Duration::try_from_secs_f64(seconds).ok()))
    }
}

/// The progress clock of one timed attempt, Python's `_TimedAttemptScope`.
#[derive(Debug)]
pub(crate) struct IdleClock {
    last: Mutex<Instant>,
    refresh_on: Option<RefreshOn>,
    active: AtomicBool,
}

impl IdleClock {
    pub fn new(refresh_on: Option<RefreshOn>) -> Arc<Self> {
        Arc::new(Self {
            last: Mutex::new(Instant::now()),
            refresh_on,
            active: AtomicBool::new(true),
        })
    }

    /// An explicit heartbeat: refreshes the idle limit in either mode.
    pub fn touch(&self) {
        if self.refresh_on.is_some() {
            *self.last.lock().unwrap_or_else(PoisonError::into_inner) = Instant::now();
        }
    }

    /// Progress the node shows: refreshes the idle limit in `auto` mode.
    pub fn progress(&self) {
        if self.refresh_on == Some(RefreshOn::Auto) && self.active.load(Ordering::Relaxed) {
            *self.last.lock().unwrap_or_else(PoisonError::into_inner) = Instant::now();
        }
    }

    pub fn close(&self) {
        self.active.store(false, Ordering::Relaxed);
    }

    /// Waits until the attempt has gone `idle` without progress.
    pub async fn idle_for(&self, idle: Duration) {
        loop {
            let last = *self.last.lock().unwrap_or_else(PoisonError::into_inner);
            let deadline = last + idle;
            let now = Instant::now();
            if now >= deadline {
                return;
            }
            tokio::time::sleep(deadline - now).await;
        }
    }
}

/// Runs one attempt of `node` within `policy`, Python's timed attempt:
/// whichever limit fires first fails it with [`Error::NodeTimeout`].
pub(crate) async fn guard<T>(
    node: &str,
    policy: Option<&TimeoutPolicy>,
    clock: Option<&IdleClock>,
    attempt: impl std::future::Future<Output = T>,
) -> Result<T> {
    let Some(policy) = policy else { return Ok(attempt.await) };
    let started = Instant::now();
    let fail = |kind| Error::NodeTimeout {
        node: node.to_owned(),
        elapsed: started.elapsed(),
        kind,
        idle_timeout: policy.idle_timeout,
        run_timeout: policy.run_timeout,
    };
    let run = async {
        match policy.run_timeout {
            Some(limit) => tokio::time::sleep(limit).await,
            None => std::future::pending().await,
        }
    };
    let idle = async {
        match (policy.idle_timeout, clock) {
            (Some(limit), Some(clock)) => clock.idle_for(limit).await,
            _ => std::future::pending().await,
        }
    };
    let result = tokio::select! {
        biased;
        value = attempt => Ok(value),
        () = run => Err(fail(TimeoutKind::Run)),
        () = idle => Err(fail(TimeoutKind::Idle)),
    };
    if let Some(clock) = clock {
        clock.close();
    }
    result
}
