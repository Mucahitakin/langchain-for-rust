//! Times the CPU-bound parts of the library.
//!
//! `cargo run --release -p langchain --example speed`

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use langchain::testing::HashEmbeddings;
use langchain::text_splitters::{RecursiveCharacterTextSplitter, SplitterConfig, TextSplitter};
use langchain::{Document, InMemoryVectorStore, Result};

const ROUNDS: u32 = 20;

fn median(mut run: impl FnMut()) -> Duration {
    let mut times: Vec<_> = (0..ROUNDS)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed()
        })
        .collect();
    times.sort();
    times[times.len() / 2]
}

fn main() -> Result<()> {
    let paragraph = "Rust bellek güvenliğini çöp toplayıcı olmadan sağlar. ".repeat(12) + "\n\n";
    let text = paragraph.repeat(10 * 1024 * 1024 / paragraph.len());
    let splitter = RecursiveCharacterTextSplitter::new(SplitterConfig::new(1000, 200)?);
    let chunks = splitter.split_text(&text)?.len();
    let time = median(|| {
        let _ = black_box(splitter.split_text(black_box(&text)));
    });
    println!("split {} MiB into {chunks} chunks: {time:.2?}", text.len() / 1024 / 1024);

    const ROWS: usize = 100_000;
    const DIMENSIONS: usize = 768;
    let mut rng = fastrand::Rng::with_seed(1);
    let mut vector = || (0..DIMENSIONS).map(|_| rng.f32() - 0.5).collect::<Vec<_>>();
    let store = InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(DIMENSIONS)));
    let documents = (0..ROWS).map(|i| Document::new(i.to_string())).collect();
    store.add_vectors(documents, (0..ROWS).map(|_| vector()).collect())?;
    let query = vector();
    let time = median(|| {
        let _ = black_box(store.search_by_vector(black_box(query.clone()), 10, None));
    });
    println!("top 10 of {ROWS} vectors with {DIMENSIONS} dimensions: {time:.2?}");
    Ok(())
}
