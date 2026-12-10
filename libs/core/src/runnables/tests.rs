use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::*;
use crate::utils::RetryPolicy;
use crate::{Error, Result};

fn add(n: i32) -> impl Runnable<Input = i32, Output = i32> {
    runnable_fn(move |x: i32| async move { Ok(x + n) })
}

fn fail() -> impl Runnable<Input = i32, Output = i32> {
    runnable_fn(|_: i32| async { Err::<i32, _>(Error::Timeout(Duration::ZERO)) })
}

#[tokio::test]
async fn composes() {
    let chain = add(1).pipe(add(10)).join(add(100));
    assert_eq!(chain.invoke(0).await.unwrap(), (11, 100));
    let map = ParallelMap::new().step("a", add(1)).step("b", add(2).boxed());
    assert_eq!(map.invoke(0).await.unwrap().into_values().collect::<Vec<_>>(), [1, 2]);
}

#[tokio::test]
async fn falls_back() {
    assert_eq!(fail().with_fallback(add(5)).invoke(0).await.unwrap(), 5);
}

#[tokio::test(start_paused = true)]
async fn retries_then_succeeds() {
    let calls = AtomicUsize::new(0);
    let flaky = runnable_fn(|x: i32| {
        let call = calls.fetch_add(1, Ordering::Relaxed);
        async move { if call < 2 { Err(Error::Timeout(Duration::ZERO)) } else { Ok(x) } }
    });
    assert_eq!(flaky.with_retry_policy(RetryPolicy::default()).invoke(7).await.unwrap(), 7);
}

#[tokio::test(start_paused = true)]
async fn times_out() {
    let slow = runnable_fn(|x: i32| async move {
        tokio::time::sleep(Duration::from_secs(60)).await;
        Ok(x)
    });
    let result = slow.with_timeout(Duration::from_secs(1)).invoke(1).await;
    assert!(matches!(result, Err(Error::Timeout(_))));
}

#[tokio::test(start_paused = true)]
async fn batch_keeps_order_and_bounds_concurrency() {
    let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let step = runnable_fn(|x: u64| {
        let (active, peak) = (&active, &peak);
        async move {
            peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(100 - x)).await;
            active.fetch_sub(1, Ordering::SeqCst);
            if x == 3 { Err(Error::InvalidInput("three".into())) } else { Ok(x) }
        }
    });
    let results: Vec<Result<u64>> = step.batch((0..10).collect(), 4).await;
    assert_eq!(peak.load(Ordering::SeqCst), 4);
    assert!(results[3].is_err());
    assert_eq!(*results[9].as_ref().unwrap(), 9);
}

#[tokio::test(start_paused = true)]
async fn batch_as_completed_yields_in_completion_order() {
    use futures::StreamExt;
    let slow = runnable_fn(|ms: u64| async move {
        tokio::time::sleep(Duration::from_millis(ms)).await;
        if ms == 20 { Err(Error::Timeout(Duration::ZERO)) } else { Ok(ms) }
    });
    let results: Vec<(usize, Result<u64>)> =
        slow.batch_as_completed(vec![30, 10, 20], 3).collect().await;
    let order: Vec<usize> = results.iter().map(|(i, _)| *i).collect();
    assert_eq!(order, [1, 2, 0]);
    assert_eq!(results[0].1.as_ref().ok(), Some(&10));
    assert!(results[1].1.is_err());
    // One at a time keeps the input order.
    let serial: Vec<usize> =
        slow.batch_as_completed(vec![30, 10], 1).map(|(i, _)| i).collect().await;
    assert_eq!(serial, [0, 1]);
}
