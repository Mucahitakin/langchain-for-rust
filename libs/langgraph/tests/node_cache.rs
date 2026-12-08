//! Node caches given at compile time, Python `compile(cache=...)`.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain_core::Result;
use langgraph::*;
use langgraph_checkpoint_sqlite::SqliteCache;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Log(Vec<String>);

impl State for Log {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

fn graph(cache: Arc<dyn Cache>, calls: &Arc<AtomicUsize>) -> Graph<Log> {
    let counter = Arc::clone(calls);
    let options = CompileOptions { cache: Some(cache), ..Default::default() };
    StateGraph::<Log>::new()
        .add_node_with("slow", NodeOptions::new().cache(CachePolicy::default()), move |_, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Ok("computed".to_owned()) }
        })
        .add_node("plain", |_, _| async { Ok("plain".to_owned()) })
        .add_edge(START, "slow")
        .add_edge("slow", "plain")
        .compile_with(options)
        .unwrap()
}

#[tokio::test]
async fn results_live_in_the_given_cache() {
    for cache in [
        Arc::new(InMemoryCache::new()) as Arc<dyn Cache>,
        Arc::new(SqliteCache::in_memory().unwrap()),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let config = RunConfig::default();
        let first = graph(Arc::clone(&cache), &calls);
        let output = first.invoke("same".into(), &config).await.unwrap();
        assert_eq!(output.state.0, ["same", "computed", "plain"]);
        // Another graph on the same cache reuses the result.
        let second = graph(Arc::clone(&cache), &calls);
        let _ = second.invoke("same".into(), &config).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // Python's namespace: ("__pregel_ns_writes", identifier, node).
        let namespace: Vec<String> =
            ["__pregel_ns_writes", "__dynamic__", "slow"].map(String::from).into();
        cache.clear(Some(&[namespace])).await.unwrap();
        let _ = second.invoke("same".into(), &config).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        // `clear_cache` clears only the named nodes, or every cached node.
        second.clear_cache(Some(&["plain"])).await.unwrap();
        let _ = second.invoke("same".into(), &config).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        second.clear_cache(None).await.unwrap();
        let _ = second.invoke("same".into(), &config).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }
}
