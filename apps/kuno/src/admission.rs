//! Admission: which requests run now. A request holds lanes: some GPUs (a model the scheduler
//! placed on them) or all of them (everything else: requests forwarded to Ollama, pictures,
//! maintenance). Requests holding no common GPU run at the same time; each GPU runs one at a
//! time. Waiting requests go highest priority first, then first come, first served: what a
//! better-placed waiter is waiting for is kept for it (docs/kuno-scheduler.md).
use crate::{
    journal::Journal,
    lifecycle::{Outcome, Span, Stage},
};
use kuno_protocol::AdmissionStatus;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A request's priority (`"low" | "normal" | "high"`; absent: normal).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    Low,
    #[default]
    Normal,
    High,
}

impl Priority {
    /// A request's `priority` field.
    pub fn parse(value: Option<&serde_json::Value>) -> Result<Self, &'static str> {
        match value {
            None | Some(serde_json::Value::Null) => Ok(Self::Normal),
            Some(v) => match v.as_str() {
                Some("low") => Ok(Self::Low),
                Some("normal") => Ok(Self::Normal),
                Some("high") => Ok(Self::High),
                _ => Err("priority_invalid"),
            },
        }
    }
}

/// The GPUs (PCI addresses) a request uses, or all of them.
#[derive(Clone, Debug, PartialEq)]
pub enum Lanes {
    All,
    Devices(Vec<String>),
}

impl Lanes {
    pub fn touches(&self, device: &str) -> bool {
        match self {
            Lanes::All => true,
            Lanes::Devices(d) => d.iter().any(|x| x.eq_ignore_ascii_case(device)),
        }
    }
    fn meets(&self, other: &Lanes) -> bool {
        match (self, other) {
            (Lanes::All, _) | (_, Lanes::All) => true,
            (Lanes::Devices(a), Lanes::Devices(_)) => a.iter().any(|d| other.touches(d)),
        }
    }
}

/// What a waiting request may not use now: lanes held by running requests, and lanes that
/// better-placed waiters wait for.
#[derive(Clone, Debug, Default)]
pub struct View {
    pub held: Vec<Lanes>,
    pub reserved: Vec<Lanes>,
}

impl View {
    /// Whether `device` is free for this waiter.
    pub fn free(&self, device: &str) -> bool {
        !self.held.iter().chain(&self.reserved).any(|l| l.touches(device))
    }
    /// Whether a running request holds `device`.
    pub fn held(&self, device: &str) -> bool {
        self.held.iter().any(|l| l.touches(device))
    }
    fn allows(&self, lanes: &Lanes) -> bool {
        !self.held.iter().chain(&self.reserved).any(|l| l.meets(lanes))
    }
}

/// One try at placing a waiting request.
pub enum Attempt<T> {
    /// Run now on these lanes.
    Go(Lanes, T),
    /// Not now; these are what it waits for (kept from lower-placed waiters).
    Wait(Lanes),
    /// Never (an error for the client).
    Fail(&'static str),
}

/// A running request asked to make way for a higher-priority one (it pauses, or an
/// Ollama reply ends after a grace; pictures finish first and ignore it).
#[derive(Default)]
pub struct Yield {
    asked: std::sync::atomic::AtomicBool,
    notify: tokio::sync::Notify,
}

impl Yield {
    pub fn asked(&self) -> bool {
        self.asked.load(std::sync::atomic::Ordering::Acquire)
    }
    /// Until asked.
    pub async fn wait(&self) {
        loop {
            let n = self.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.asked() {
                return;
            }
            n.await;
        }
    }
    fn ask(&self) {
        if !self.asked.swap(true, std::sync::atomic::Ordering::AcqRel) {
            self.notify.notify_waiters();
        }
    }
}

struct Active {
    id: u64,
    lanes: Lanes,
    priority: Priority,
    yields: Arc<Yield>,
}

struct Waiter {
    id: u64,
    priority: Priority,
    blocked: Option<Lanes>,
}

#[derive(Default)]
struct State {
    active: Vec<Active>,
    /// In rank order: priority, then arrival.
    waiting: Vec<Waiter>,
    next_id: u64,
    /// Dispatched requests not yet finished (the in-flight marker is on disk while any is).
    in_flight: usize,
    paused: bool,
    recovery_required: bool,
    completed: u64,
    rejected: u64,
}

impl State {
    fn view(&self, id: u64) -> View {
        let mut view = View { held: self.active.iter().map(|a| a.lanes.clone()).collect(), reserved: Vec::new() };
        for w in &self.waiting {
            if w.id == id {
                break;
            }
            if let Some(l) = &w.blocked {
                view.reserved.push(l.clone());
            }
        }
        view
    }
}

pub struct Admission {
    state: Mutex<State>,
    changed: tokio::sync::Notify,
    max_waiting: usize,
    timeout: Duration,
    journal: Option<Journal>,
}

impl Admission {
    pub fn new(max_waiting: usize, timeout: Duration) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::default()),
            changed: tokio::sync::Notify::new(),
            max_waiting,
            timeout,
            journal: None,
        })
    }

    pub fn persistent(
        max_waiting: usize,
        timeout: Duration,
        directory: &Path,
    ) -> Result<Arc<Self>, &'static str> {
        let journal =
            Journal::open(directory).map_err(|_| "admission_state_unavailable_or_in_use")?;
        let recovery_required = journal
            .uncertain()
            .map_err(|_| "admission_state_unreadable")?;
        if recovery_required {
            Span::event(Stage::AdmissionRecovery, Outcome::Required, None, None);
        }
        Ok(Arc::new(Self {
            state: Mutex::new(State {
                recovery_required,
                ..State::default()
            }),
            changed: tokio::sync::Notify::new(),
            max_waiting,
            timeout,
            journal: Some(journal),
        }))
    }

    pub fn status(&self) -> AdmissionStatus {
        let s = self.state.lock().unwrap();
        AdmissionStatus {
            active: !s.active.is_empty(),
            waiting: s.waiting.len(),
            paused: s.paused,
            recovery_required: s.recovery_required,
            completed: s.completed,
            rejected: s.rejected,
        }
    }

    /// Pause denies new work; active work is allowed to finish. Resume never
    /// clears an uncertain upstream. The caller must observe `active == false`
    /// before treating a pause as an exclusive maintenance reservation.
    pub fn pause(&self, paused: bool) {
        self.state.lock().unwrap().paused = paused;
        self.changed.notify_waiters();
    }

    /// Wakes waiting requests to try again (something they wait for may have changed: a
    /// protection window ended, a model was released).
    pub fn wake(&self) {
        self.changed.notify_waiters();
    }

    /// Every GPU, at normal priority.
    pub async fn acquire(self: &Arc<Self>) -> Result<Lease, &'static str> {
        self.acquire_all(Priority::Normal).await
    }

    /// Every GPU (nothing else runs meanwhile).
    pub async fn acquire_all(self: &Arc<Self>, priority: Priority) -> Result<Lease, &'static str> {
        self.acquire_placed(priority, |_| async { Attempt::Go(Lanes::All, ()) }).await.map(|(lease, ())| lease)
    }

    /// Waits until `attempt` (asked again whenever something changed, and every half
    /// second) places the request on lanes free for it, then holds them.
    pub async fn acquire_placed<T, F, Fut>(self: &Arc<Self>, priority: Priority, mut attempt: F) -> Result<(Lease, T), &'static str>
    where
        F: FnMut(View) -> Fut,
        Fut: std::future::Future<Output = Attempt<T>>,
    {
        let id = {
            let mut s = self.state.lock().unwrap();
            let error = if s.recovery_required {
                Some("upstream_recovery_required")
            } else if s.paused {
                Some("admission_paused")
            } else if s.waiting.len() >= self.max_waiting && (!s.active.is_empty() || !s.waiting.is_empty()) {
                Some("queue_full")
            } else {
                None
            };
            if let Some(error) = error {
                s.rejected += 1;
                return Err(error);
            }
            s.next_id += 1;
            let id = s.next_id;
            let at = s.waiting.iter().position(|w| w.priority < priority).unwrap_or(s.waiting.len());
            s.waiting.insert(at, Waiter { id, priority, blocked: None });
            id
        };
        // RAII also removes clients cancelled while they are waiting.
        let waiting = Waiting(self.clone(), id);
        let deadline = tokio::time::Instant::now() + self.timeout;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let view = {
                let s = self.state.lock().unwrap();
                if s.paused || s.recovery_required {
                    let code = if s.recovery_required { "upstream_recovery_required" } else { "admission_paused" };
                    drop(s);
                    self.state.lock().unwrap().rejected += 1;
                    return Err(code);
                }
                s.view(id)
            };
            let blocked = match attempt(view).await {
                Attempt::Go(lanes, value) => {
                    let mut s = self.state.lock().unwrap();
                    // Placed on a view that may have changed meanwhile: checked again.
                    if s.view(id).allows(&lanes) {
                        s.waiting.retain(|w| w.id != id);
                        let yields = Arc::new(Yield::default());
                        s.active.push(Active { id, lanes, priority, yields: yields.clone() });
                        drop(s);
                        drop(waiting);
                        return Ok((Lease { admission: self.clone(), id, yields, dispatched: false, complete: false }, value));
                    }
                    lanes
                }
                Attempt::Wait(lanes) => lanes,
                Attempt::Fail(code) => {
                    self.state.lock().unwrap().rejected += 1;
                    return Err(code);
                }
            };
            {
                let mut s = self.state.lock().unwrap();
                // Lower-priority requests in the way make room (same priorities never do).
                for a in s.active.iter().filter(|a| a.priority < priority && a.lanes.meets(&blocked)) {
                    a.yields.ask();
                }
                if let Some(w) = s.waiting.iter_mut().find(|w| w.id == id) {
                    w.blocked = Some(blocked);
                }
            }
            if tokio::time::Instant::now() >= deadline {
                self.state.lock().unwrap().rejected += 1;
                return Err("queue_timeout");
            }
            let tick = tokio::time::sleep_until(deadline.min(tokio::time::Instant::now() + Duration::from_millis(500)));
            tokio::select! {
                _ = changed => {}
                _ = tick => {}
            }
        }
    }
}

struct Waiting(Arc<Admission>, u64);
impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().waiting.retain(|w| w.id != self.1);
        // What it reserved is free for the others now.
        self.0.changed.notify_waiters();
    }
}

pub struct Lease {
    admission: Arc<Admission>,
    id: u64,
    yields: Arc<Yield>,
    dispatched: bool,
    complete: bool,
}

impl Lease {
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Asked to make way for a higher-priority request.
    pub fn yields(&self) -> Arc<Yield> {
        self.yields.clone()
    }
    pub fn dispatched(&mut self) -> Result<(), &'static str> {
        if self.dispatched {
            return Ok(());
        }
        let mut state = self.admission.state.lock().unwrap();
        if state.in_flight == 0
            && let Some(journal) = &self.admission.journal
            && journal.begin().is_err()
        {
            if !state.recovery_required {
                Span::event(Stage::AdmissionRecovery, Outcome::Required, None, None);
            }
            state.recovery_required = true;
            return Err("admission_state_write_failed");
        }
        state.in_flight += 1;
        self.dispatched = true;
        Ok(())
    }
    pub fn complete(&mut self) {
        self.complete = true;
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.admission.state.lock().unwrap();
        let was_recovery_required = s.recovery_required;
        s.active.retain(|a| a.id != self.id);
        if self.dispatched {
            s.in_flight -= 1;
            if !self.complete {
                s.recovery_required = true;
            }
        }
        // The marker goes when the last request in flight finished cleanly.
        if self.dispatched
            && s.in_flight == 0
            && !s.recovery_required
            && let Some(journal) = &self.admission.journal
            && journal.finish().is_err()
        {
            s.recovery_required = true;
        }
        if self.complete {
            s.completed += 1;
        }
        if s.recovery_required && !was_recovery_required {
            Span::event(Stage::AdmissionRecovery, Outcome::Required, None, None);
        }
        drop(s);
        self.admission.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn devices(d: &[&str]) -> Lanes {
        Lanes::Devices(d.iter().map(|s| s.to_string()).collect())
    }

    #[tokio::test]
    async fn requests_on_different_gpus_run_together() {
        let a = Admission::new(8, Duration::from_secs(5));
        let (one, _) = a.acquire_placed(Priority::Normal, |_| async { Attempt::Go(devices(&["b70"]), ()) }).await.unwrap();
        let (two, _) = a.acquire_placed(Priority::Normal, |_| async { Attempt::Go(devices(&["rtx"]), ()) }).await.unwrap();
        assert!(a.status().active);
        drop((one, two));
        assert!(!a.status().active);
    }

    #[tokio::test]
    async fn a_held_gpu_waits_and_all_waits_for_everything() {
        let a = Admission::new(8, Duration::from_secs(5));
        let (held, _) = a.acquire_placed(Priority::Normal, |_| async { Attempt::Go(devices(&["b70"]), ()) }).await.unwrap();
        let a2 = a.clone();
        let same = tokio::spawn(async move { a2.acquire_placed(Priority::Normal, |_| async { Attempt::Go(devices(&["b70"]), ()) }).await.map(|_| ()) });
        let a3 = a.clone();
        let all = tokio::spawn(async move { a3.acquire().await.map(|_| ()) });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!same.is_finished() && !all.is_finished());
        drop(held);
        same.await.unwrap().unwrap();
        all.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn higher_priority_goes_first_and_keeps_what_it_waits_for() {
        let a = Admission::new(8, Duration::from_secs(5));
        let (held, _) = a.acquire_placed(Priority::Normal, |_| async { Attempt::Go(devices(&["b70"]), ()) }).await.unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));
        let spawn = |p: Priority, name: &'static str| {
            let (a, order) = (a.clone(), order.clone());
            tokio::spawn(async move {
                let (lease, _) = a.acquire_placed(p, |_| async { Attempt::Go(devices(&["b70"]), ()) }).await.unwrap();
                order.lock().unwrap().push(name);
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(lease);
            })
        };
        let low = spawn(Priority::Low, "low");
        tokio::time::sleep(Duration::from_millis(20)).await;
        let high = spawn(Priority::High, "high");
        tokio::time::sleep(Duration::from_millis(20)).await;
        // A low request elsewhere still runs (the reservation is the B70 only).
        let (other, _) = a.acquire_placed(Priority::Low, |_| async { Attempt::Go(devices(&["rtx"]), ()) }).await.unwrap();
        drop(other);
        drop(held);
        high.await.unwrap();
        low.await.unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["high", "low"]);
    }

    #[tokio::test]
    async fn lower_priority_work_in_the_way_is_asked_to_yield() {
        let a = Admission::new(8, Duration::from_secs(5));
        let (low, ()) = a.acquire_placed(Priority::Low, |_| async { Attempt::Go(devices(&["b70"]), ()) }).await.unwrap();
        let (same, ()) = a.acquire_placed(Priority::Normal, |_| async { Attempt::Go(devices(&["3060"]), ()) }).await.unwrap();
        // A normal request waiting for both GPUs: only the low one is asked.
        let waiter = {
            let a = a.clone();
            tokio::spawn(async move {
                a.acquire_placed(Priority::Normal, |v: View| async move {
                    if v.free("b70") { Attempt::Go(devices(&["b70"]), ()) } else { Attempt::Wait(devices(&["b70", "3060"])) }
                })
                .await
                .map(|(l, ())| l)
            })
        };
        tokio::time::timeout(Duration::from_secs(2), low.yields().wait()).await.unwrap();
        assert!(!same.yields().asked());
        drop(low);
        let placed = tokio::time::timeout(Duration::from_secs(2), waiter).await.unwrap().unwrap().unwrap();
        assert!(!placed.yields().asked());
    }

    #[tokio::test]
    async fn waiting_times_out_and_fails_pass_through() {
        let a = Admission::new(8, Duration::from_millis(200));
        let r = a.acquire_placed(Priority::Normal, |_| async { Attempt::<()>::Wait(devices(&["b70"])) }).await;
        assert_eq!(r.err(), Some("queue_timeout"));
        let r = a.acquire_placed(Priority::Normal, |_| async { Attempt::<()>::Fail("model_too_large") }).await;
        assert_eq!(r.err(), Some("model_too_large"));
        assert_eq!(a.status().waiting, 0);
    }
}
