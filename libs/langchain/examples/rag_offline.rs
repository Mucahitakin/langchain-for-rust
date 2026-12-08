//! Splits, indexes, and searches a document without network access.
//!
//! `cargo run -p langchain --example rag_offline`

use std::sync::Arc;

use langchain::prompts::{ChatPromptTemplate, PromptArgs};
use langchain::testing::HashEmbeddings;
use langchain::text_splitters::{RecursiveCharacterTextSplitter, SplitterConfig, TextSplitter};
use langchain::{Document, InMemoryVectorStore, Result, VectorStore};

const TEXT: &str = "Rust bellek güvenliğini derleme zamanında sağlar.\n\n\
    Tokio, Rust için yaygın bir asenkron çalışma zamanıdır.\n\n\
    Vektör deposu, benzer metinleri bulmak için gömme vektörlerini saklar.";

#[tokio::main]
async fn main() -> Result<()> {
    let splitter = RecursiveCharacterTextSplitter::new(SplitterConfig::new(80, 0)?);
    let parts =
        splitter.split_documents(&[Document::new(TEXT).with_metadata("kaynak", "örnek")])?;

    let store = InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(512)));
    store.add_documents(parts).await?;

    let question = "Rust için asenkron çalışma zamanı hangisidir?";
    let hits = store.similarity_search(question, 1, None).await?;
    let context: Vec<_> = hits.iter().map(|h| h.document.page_content.as_str()).collect();

    let prompt = ChatPromptTemplate::new()
        .system("Yalnızca verilen bağlama göre cevap ver.")?
        .human("Bağlam:\n{context}\n\nSoru: {question}")?;
    let args = PromptArgs::from([("context", context.join("\n").as_str()), ("question", question)]);
    for message in prompt.format_messages(&args)? {
        println!("{}\n", message.text());
    }
    Ok(())
}
