//! Reads of device tensors on the host, for runs that may wait and runs that may not.
//!
//! Operators are synchronous and read a tensor with `read`, for example a shape that the model
//! computed. A synchronous run waits for the data. An asynchronous run cannot wait: the read
//! suspends the operator, the run awaits the data, and [`step`] calls the operator again, which
//! then finds the data. So no operator needs an asynchronous variant or a list of the inputs it
//! reads. Device work that an operator queues before a read is queued once more, which is why
//! operators read their settings first.

use std::{
    cell::{Cell, RefCell},
    future::{Future, poll_fn},
    pin::{Pin, pin},
    sync::{Mutex, PoisonError},
    task::{Context, Poll, Waker},
    time::Duration,
};

use burn::tensor::TensorData;
use burn_std::{RuntimeKind, runtime_kind, set_runtime_kind};
use web_time::Instant;

use crate::{
    Result, TynxError,
    session::{CancelScope, CancelToken, check_cancelled},
};

/// A read of one device tensor that is on its way.
pub(crate) type Read = Pin<Box<dyn Future<Output = Result<TensorData>> + Send>>;

/// What a read does on the calling thread.
#[derive(Default)]
enum Mode {
    /// Wait for the data.
    #[default]
    Wait,
    /// Fail: an asynchronous run is polled, but no operator that could be called again runs.
    Refuse,
    /// Answer from the log, or suspend the operator.
    Replay(Log),
}

/// The reads of one operator call, in their order.
#[derive(Default)]
struct Log {
    data: Vec<TensorData>,
    next: usize,
    pending: Option<Read>,
}

thread_local! {
    static MODE: RefCell<Mode> = const { RefCell::new(Mode::Wait) };
    // When the budget of the poll on this thread is used up.
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Makes a deadline the calling thread's until dropped, then restores the one before it.
struct DeadlineScope {
    previous: Option<Instant>,
}

impl DeadlineScope {
    fn enter(deadline: Option<Instant>) -> Self {
        Self {
            previous: DEADLINE.replace(deadline),
        }
    }
}

impl Drop for DeadlineScope {
    fn drop(&mut self) {
        DEADLINE.set(self.previous);
    }
}

/// Hand the thread back once if the budget of this poll is used up, and ask for the next poll.
pub(crate) async fn pause() {
    let mut paused = false;
    poll_fn(|context| {
        let spent = DEADLINE
            .get()
            .is_some_and(|deadline| Instant::now() >= deadline);
        if paused || !spent {
            return Poll::Ready(());
        }
        paused = true;
        context.waker().wake_by_ref();
        Poll::Pending
    })
    .await;
}

/// Makes a mode the calling thread's until dropped, then restores the one before it.
struct ModeScope {
    previous: Mode,
}

impl ModeScope {
    fn enter(mode: Mode) -> Self {
        Self {
            previous: MODE.replace(mode),
        }
    }
}

impl Drop for ModeScope {
    fn drop(&mut self) {
        MODE.set(std::mem::take(&mut self.previous));
    }
}

/// Read a tensor on the host: with `wait`, or with `start` in an asynchronous run.
///
/// An error may only mean that the data is not there yet, so an operator must return it.
pub(crate) fn read<T>(
    tensor: T,
    wait: fn(T) -> Result<TensorData>,
    start: fn(T) -> Read,
) -> Result<TensorData> {
    // The thread keeps the default mode meanwhile: a backend may run other work on it.
    let mut mode = MODE.take();
    let result = match &mut mode {
        Mode::Wait => wait(tensor),
        Mode::Refuse => Err(TynxError::DeviceSynchronization(
            "an asynchronous run read a device tensor outside of an operator".to_string(),
        )),
        Mode::Replay(log) => log.read(|| start(tensor)),
    };
    MODE.set(mode);
    result
}

impl Log {
    fn read(&mut self, start: impl FnOnce() -> Read) -> Result<TensorData> {
        let suspended = || {
            TynxError::DeviceSynchronization("the operator waits for a device tensor".to_string())
        };
        if self.pending.is_some() {
            return Err(suspended());
        }
        if let Some(data) = self.data.get(self.next) {
            self.next += 1;
            return Ok(data.clone());
        }
        let mut read = start();
        // Data that is already on the host needs no second call.
        match read.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(data) => {
                let data = data?;
                self.data.push(data.clone());
                self.next += 1;
                Ok(data)
            }
            Poll::Pending => {
                self.pending = Some(read);
                Err(suspended())
            }
        }
    }
}

/// Call `operator` until it has all the data it reads.
///
/// A synchronous run calls it once. An asynchronous run may call it several times, so it must
/// read before it changes anything that outlives the call.
pub(crate) async fn step<T>(mut operator: impl FnMut() -> Result<T>) -> Result<T> {
    if MODE.with_borrow(|mode| matches!(mode, Mode::Wait)) {
        return operator();
    }
    let mut data = Vec::new();
    loop {
        let (result, log) = {
            let _scope = ModeScope::enter(Mode::Replay(Log {
                data,
                ..Log::default()
            }));
            let result = operator();
            let log = match MODE.take() {
                Mode::Replay(log) => log,
                Mode::Wait | Mode::Refuse => Log::default(),
            };
            (result, log)
        };
        // The read decides, not the result: an operator may have dropped the error.
        let Some(read) = log.pending else {
            return result;
        };
        data = log.data;
        data.push(read.await?);
        check_cancelled()?;
    }
}

/// Run a graph without ever waiting on the calling thread, under `cancel`.
///
/// Runs may take turns on one thread, so the thread's mode, token and deadline are set for each
/// poll. A poll has `budget` time until [`pause`] hands the thread back.
pub(crate) async fn suspending<T>(
    cancel: Option<CancelToken>,
    budget: Option<Duration>,
    run: impl Future<Output = Result<T>>,
) -> Result<T> {
    let mut run = pin!(run);
    poll_fn(|context| {
        let _mode = ModeScope::enter(Mode::Refuse);
        let _cancel = CancelScope::enter(cancel.clone());
        let deadline = budget.and_then(|budget| Instant::now().checked_add(budget));
        let _deadline = DeadlineScope::enter(deadline);
        run.as_mut().poll(context)
    })
    .await
}

/// The guards of [`EagerReads`] and the switch as it was before the first of them.
static EAGER_READS: Mutex<(usize, RuntimeKind)> = Mutex::new((0, RuntimeKind::Sync));

/// Makes reads that start meanwhile copy from the device inside of their future.
///
/// Outside of a browser Burn hands out a buffer at once that copies when somebody looks into it,
/// which blocks that thread. Burn copies inside of the future if the process has declared an
/// asynchronous runtime. That switch is global, so it is only set while a read is polled. A read
/// of another thread that starts meanwhile just copies right away.
struct EagerReads;

impl EagerReads {
    fn enter() -> Self {
        let mut state = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
        if state.0 == 0 {
            state.1 = runtime_kind();
            set_runtime_kind(RuntimeKind::Async);
        }
        state.0 += 1;
        Self
    }
}

impl Drop for EagerReads {
    fn drop(&mut self) {
        let mut state = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
        state.0 -= 1;
        if state.0 == 0 {
            set_runtime_kind(state.1);
        }
    }
}

/// A read that copies inside of its future, see [`EagerReads`], and that always finishes.
///
/// CubeCL maps a staging buffer for a read and reuses it later. If the future were dropped while
/// the buffer is being mapped, the next read would get the same buffer and fail. So a dropped
/// future goes on without its owner.
pub(crate) struct DeviceRead {
    read: Option<Read>,
    started: bool,
}

impl DeviceRead {
    pub(crate) fn new(read: impl Future<Output = Result<TensorData>> + Send + 'static) -> Self {
        Self {
            read: Some(Box::pin(read)),
            started: false,
        }
    }
}

impl Future for DeviceRead {
    type Output = Result<TensorData>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        self.started = true;
        let Some(read) = &mut self.read else {
            return Poll::Pending;
        };
        let _eager = EagerReads::enter();
        let data = read.as_mut().poll(context);
        if data.is_ready() {
            self.read = None;
        }
        data
    }
}

impl Drop for DeviceRead {
    fn drop(&mut self) {
        if let Some(read) = self.read.take()
            && self.started
        {
            finish_alone(read);
        }
    }
}

/// Finish a read whose result nobody wants.
#[cfg(not(target_family = "wasm"))]
fn finish_alone(read: Read) {
    let finish = move || {
        let _ = burn_std::future::block_on(read);
    };
    let thread = std::thread::Builder::new().name("tynx-read".to_string());
    if let Err(error) = thread.spawn(finish) {
        log::warn!("a dropped device read could not be finished: {error}");
    }
}

/// Finish a read whose result nobody wants.
#[cfg(target_family = "wasm")]
fn finish_alone(read: Read) {
    wasm_bindgen_futures::spawn_local(async move {
        let _ = read.await;
    });
}

/// Finish a run whose reads wait, so that its future never does.
pub(crate) fn waiting<T>(run: impl Future<Output = Result<T>>) -> Result<T> {
    let _mode = ModeScope::enter(Mode::Wait);
    let _deadline = DeadlineScope::enter(None);
    match pin!(run).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => Err(TynxError::DeviceSynchronization(
            "a synchronous run was suspended".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        task::Wake,
    };

    use super::*;

    /// Data that arrives at the next poll of the run, as from a device.
    fn late(value: i64) -> Read {
        // The operator polls once to start the read, and the run polls right after it.
        let mut polls = 0;
        Box::pin(poll_fn(move |context| {
            polls += 1;
            if polls > 2 {
                return Poll::Ready(Ok(TensorData::new(vec![value], [1])));
            }
            context.waker().wake_by_ref();
            Poll::Pending
        }))
    }

    fn block(_: i64) -> Result<TensorData> {
        panic!("a read waited")
    }

    fn poll_to_end<T>(run: impl Future<Output = Result<T>>) -> (Result<T>, usize) {
        let mut run = pin!(run);
        for polls in 1.. {
            if let Poll::Ready(result) = run.as_mut().poll(&mut Context::from_waker(Waker::noop()))
            {
                return (result, polls);
            }
        }
        unreachable!()
    }

    fn sum_of_two(calls: &Cell<usize>) -> Result<i64> {
        calls.set(calls.get() + 1);
        let first = read(20, block, late)?;
        let second = read(22, block, late)?;
        Ok(first.iter::<i64>().chain(second.iter::<i64>()).sum())
    }

    #[test]
    fn an_operator_is_called_again_after_each_read() {
        let calls = Cell::new(0);

        let (sum, polls) = poll_to_end(suspending(None, None, step(|| sum_of_two(&calls))));

        assert_eq!((sum, polls, calls.get()), (Ok(42), 3, 3));
    }

    #[test]
    fn a_read_counts_even_if_the_operator_drops_its_error() {
        let operator = || {
            let value = read(7, block, late).map_or(-1, |data| data.iter::<i64>().sum::<i64>());
            Ok(value)
        };

        let (value, _) = poll_to_end(suspending(None, None, step(operator)));

        assert_eq!(value, Ok(7));
    }

    #[test]
    fn a_synchronous_run_waits_and_calls_an_operator_once() {
        let calls = Cell::new(0);
        let operator = || {
            calls.set(calls.get() + 1);
            read(5, |value| Ok(TensorData::new(vec![value], [1])), late)
        };

        let data = waiting(step(operator)).unwrap();

        assert_eq!(data.iter::<i64>().collect::<Vec<_>>(), [5]);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn an_asynchronous_run_refuses_a_read_that_cannot_be_repeated() {
        let run = async { read(1, block, late) };

        let (result, _) = poll_to_end(suspending(None, None, run));

        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("outside of an operator")
        );
        // The thread waits again once the run is over.
        assert!(read(1, |value| Ok(TensorData::new(vec![value], [1])), late).is_ok());
    }

    #[test]
    fn a_dropped_read_finishes_if_it_has_started() {
        for started in [false, true] {
            let (sender, receiver) = std::sync::mpsc::channel();
            let mut read = DeviceRead::new(async move {
                let data = late(1).await;
                let _ = sender.send(());
                data
            });
            if started {
                let poll = pin!(&mut read).poll(&mut Context::from_waker(Waker::noop()));
                assert!(poll.is_pending());
            }

            drop(read);

            // Without a start the sender is dropped with the future.
            assert_eq!(receiver.recv().is_ok(), started);
        }
    }

    #[test]
    fn reads_declare_an_asynchronous_runtime_only_while_they_are_polled() {
        let mut read = pin!(DeviceRead::new(async {
            assert_eq!(runtime_kind(), RuntimeKind::Async);
            // Another read may start and end in between.
            let other = async { Ok(TensorData::new(vec![1_i64], [1])) };
            DeviceRead::new(other).await?;
            assert_eq!(runtime_kind(), RuntimeKind::Async);
            late(1).await
        }));
        let mut context = Context::from_waker(Waker::noop());

        assert!(read.as_mut().poll(&mut context).is_pending());

        // Reads of tests on other threads may still be polled, but not for long.
        while runtime_kind() != RuntimeKind::Sync {
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_run_without_time_left_pauses_once_and_asks_for_the_next_poll() {
        struct Count(AtomicUsize);
        impl Wake for Count {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let count = Arc::new(Count(AtomicUsize::new(0)));
        let waker = Waker::from(count.clone());
        let mut context = Context::from_waker(&waker);
        let steps = async {
            pause().await;
            // A synchronous run inside of a poll has no budget.
            let inner = waiting(async {
                pause().await;
                Ok(())
            });
            assert!(inner.is_ok());
            pause().await;
            Ok(())
        };

        let mut run = pin!(suspending(None, Some(Duration::ZERO), steps));

        assert!(run.as_mut().poll(&mut context).is_pending());
        assert!(run.as_mut().poll(&mut context).is_pending());
        assert_eq!(run.as_mut().poll(&mut context), Poll::Ready(Ok(())));
        assert_eq!(count.0.load(Ordering::Relaxed), 2);
        assert_eq!(DEADLINE.get(), None);
    }

    #[test]
    fn runs_that_take_turns_keep_their_own_reads_and_tokens() {
        let token = CancelToken::new();
        let calls = Cell::new(0);
        let mut cancelled = pin!(suspending(
            Some(token.clone()),
            None,
            step(|| sum_of_two(&calls))
        ));
        let mut other = pin!(suspending(None, None, step(|| sum_of_two(&calls))));
        let mut context = Context::from_waker(Waker::noop());

        assert!(cancelled.as_mut().poll(&mut context).is_pending());
        assert!(other.as_mut().poll(&mut context).is_pending());
        token.cancel();

        assert_eq!(
            cancelled.as_mut().poll(&mut context),
            Poll::Ready(Err(TynxError::Cancelled))
        );
        assert!(other.as_mut().poll(&mut context).is_pending());
        assert_eq!(other.as_mut().poll(&mut context), Poll::Ready(Ok(42)));
    }
}
