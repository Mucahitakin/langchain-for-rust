//! Reranking all documents at once with a chat model. Python's
//! `langchain.retrievers.document_compressors.listwise_rerank`.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::messages::StopReason;
use langchain_core::prompts::{ChatPromptTemplate, PromptArgs};
use langchain_core::utils::OutputSchema;
use langchain_core::{ChatModel, ChatRequest, Document, DocumentCompressor, Error, Result};
use serde_json::{Value, json};

/// Python's `_default_system_tmpl`; `{context}` is filled in with the
/// numbered documents.
pub const LISTWISE_RERANK_SYSTEM_TEMPLATE: &str =
    "{context}\n\nSort the Documents by their relevance to the Query.";

/// The name of the structured answer, Python's `RankDocuments` model.
const SCHEMA_NAME: &str = "RankDocuments";

/// The JSON Schema Pydantic gives `RankDocuments`, closed as strict
/// structured output requires.
fn rank_documents_schema() -> OutputSchema {
    OutputSchema {
        name: SCHEMA_NAME.into(),
        schema: json!({
            "title": SCHEMA_NAME,
            "description": "Rank the documents by their relevance to the user question.\nRank from most to least relevant.",
            "type": "object",
            "properties": {
                "ranked_document_ids": {
                    "title": "Ranked Document Ids",
                    "description": "The integer IDs of the documents, sorted from most to least relevant to the user question.",
                    "type": "array",
                    "items": {"type": "integer"}
                }
            },
            "required": ["ranked_document_ids"],
            "additionalProperties": false
        }),
    }
}

/// Python's `_get_prompt_input`: the documents numbered from 0, each in a
/// code fence, then the list of ids.
fn prompt_context(documents: &[Document]) -> String {
    let mut context = String::new();
    for (index, doc) in documents.iter().enumerate() {
        context.push_str(&format!("Document ID: {index}\n```{}```\n\n", doc.page_content));
    }
    let range = if documents.is_empty() {
        "empty list".to_owned()
    } else {
        format!("Document ID: 0, ..., Document ID: {}", documents.len() - 1)
    };
    context.push_str(&format!("Documents = [{range}]"));
    context
}

/// Reads one id as Pydantic's lax `int` does: an integer, a float without
/// a fraction, or a string holding an integer.
fn as_index(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9.0e18).map(|f| f as i64)
        }),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(i64::from(*b)),
        _ => None,
    }
}

/// Python's `_parse_ranking`: `docs[i]` for each id, negative ids counting
/// from the end as Python's list indexing does; an id out of range fails.
fn parse_ranking(answer: &Value, documents: &[Document]) -> Result<Vec<Document>> {
    let ids = answer.get("ranked_document_ids").and_then(Value::as_array).ok_or_else(|| {
        Error::Parse(format!("expected {{\"ranked_document_ids\": [...]}}, got {answer}"))
    })?;
    let len = i64::try_from(documents.len()).unwrap_or(i64::MAX);
    ids.iter()
        .map(|id| {
            let raw = as_index(id).ok_or_else(|| {
                Error::Parse(format!("ranked_document_ids: {id} is not an integer"))
            })?;
            let index = if raw < 0 { raw + len } else { raw };
            usize::try_from(index)
                .ok()
                .and_then(|i| documents.get(i))
                .cloned()
                .ok_or_else(|| Error::Parse("list index out of range".into()))
        })
        .collect()
}

/// Reranks documents by asking a chat model to sort all of them at once,
/// then keeps the first `top_n` (3 by default). Python's
/// `LLMListwiseRerank`.
///
/// The model answers with Python's `RankDocuments` structure,
/// `{"ranked_document_ids": [...]}`, requested as structured output (this
/// crate's `with_structured_output`). A model that answers with a tool call
/// of that name instead is read the same way.
#[derive(Clone)]
pub struct LLMListwiseRerank {
    model: Arc<dyn ChatModel>,
    prompt: ChatPromptTemplate,
    top_n: usize,
}

impl LLMListwiseRerank {
    /// Uses Python's default prompt: a system message with the numbered
    /// documents and the instruction, then the query as a human message.
    pub fn from_llm(model: Arc<dyn ChatModel>) -> Result<Self> {
        let prompt =
            ChatPromptTemplate::new().system(LISTWISE_RERANK_SYSTEM_TEMPLATE)?.human("{query}")?;
        Ok(Self { model, prompt, top_n: 3 })
    }

    /// Replaces the prompt; it is filled with `context` (the numbered
    /// documents) and `query`.
    #[must_use]
    pub fn with_prompt(mut self, prompt: ChatPromptTemplate) -> Self {
        self.prompt = prompt;
        self
    }

    /// Sets how many documents to keep. Python's `top_n`.
    #[must_use]
    pub fn with_top_n(mut self, top_n: usize) -> Self {
        self.top_n = top_n;
        self
    }

    /// All documents in the model's order, before `top_n` is applied.
    pub async fn rank(&self, documents: &[Document], query: &str) -> Result<Vec<Document>> {
        let args =
            PromptArgs::new().text("context", prompt_context(documents)).text("query", query);
        let messages = self.prompt.aformat_messages(&args).await?;
        let request = ChatRequest::new(messages).with_output_schema(rank_documents_schema());
        let reply = self.model.generate(&request).await?;
        let answer = match reply.tool_calls().find(|call| call.name == SCHEMA_NAME) {
            Some(call) => call.args.clone(),
            None => {
                match reply.stop_reason {
                    Some(StopReason::Refusal) => {
                        return Err(Error::Parse("the model declined to answer".into()));
                    }
                    Some(StopReason::MaxTokens) => {
                        return Err(Error::Parse(
                            "the answer was cut off by the token limit".into(),
                        ));
                    }
                    _ => {}
                }
                serde_json::from_str(&reply.text()).map_err(|e| Error::Parse(e.to_string()))?
            }
        };
        parse_ranking(&answer, documents)
    }
}

#[async_trait]
impl DocumentCompressor for LLMListwiseRerank {
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>> {
        let mut ranked = self.rank(&documents, query).await?;
        ranked.truncate(self.top_n);
        Ok(ranked)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::testing::FakeChatModel;
    use langchain_core::{AiMessage, Message};

    use super::*;

    fn docs() -> Vec<Document> {
        [
            "Sally is my friend from school",
            "Steve is my friend from home",
            "I didn't always like yogurt",
            "I wonder why it's called football",
            "Where's waldo",
        ]
        .into_iter()
        .map(Document::new)
        .collect()
    }

    #[tokio::test]
    async fn sends_python_prompt_and_keeps_top_n() {
        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new(
            r#"{"ranked_document_ids": [1, 0, 4, 2, 3]}"#,
        ))]));
        let reranker = LLMListwiseRerank::from_llm(model.clone()).unwrap().with_top_n(2);
        let out = reranker.compress(docs()[..2].to_vec(), "Who is steve?").await.unwrap_err();
        // Id 4 is out of range for two documents, as Python's IndexError.
        assert!(out.to_string().contains("out of range"));

        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new(
            r#"{"ranked_document_ids": [1, 0, 4, 2, 3]}"#,
        ))]));
        let reranker = LLMListwiseRerank::from_llm(model.clone()).unwrap().with_top_n(2);
        let out = reranker.compress(docs(), "Who is steve?").await.unwrap();
        let texts: Vec<_> = out.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(texts, ["Steve is my friend from home", "Sally is my friend from school"]);

        let request = &model.requests()[0];
        assert_eq!(request.output_schema.as_ref().unwrap().name, "RankDocuments");
        assert!(matches!(request.messages[0], Message::System { .. }));
        let expected = "Document ID: 0\n```Sally is my friend from school```\n\n\
            Document ID: 1\n```Steve is my friend from home```\n\n\
            Document ID: 2\n```I didn't always like yogurt```\n\n\
            Document ID: 3\n```I wonder why it's called football```\n\n\
            Document ID: 4\n```Where's waldo```\n\n\
            Documents = [Document ID: 0, ..., Document ID: 4]\n\n\
            Sort the Documents by their relevance to the Query.";
        assert_eq!(request.messages[0].text(), expected);
        assert_eq!(request.messages[1].text(), "Who is steve?");
    }

    #[test]
    fn empty_context_and_python_indexing() {
        assert_eq!(prompt_context(&[]), "Documents = [empty list]");
        let ranked =
            parse_ranking(&json!({"ranked_document_ids": [-1, "0", 1.0]}), &docs()).unwrap();
        let texts: Vec<_> = ranked.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(
            texts,
            ["Where's waldo", "Sally is my friend from school", "Steve is my friend from home"]
        );
        assert!(parse_ranking(&json!({"ranked_document_ids": [-6]}), &docs()).is_err());
        assert!(parse_ranking(&json!({"ids": []}), &docs()).is_err());
    }

    #[tokio::test]
    async fn reads_a_tool_call_answer() {
        let reply = AiMessage {
            content: vec![langchain_core::ContentBlock::ToolCall(langchain_core::ToolCall {
                extras: Default::default(),
                id: "c1".into(),
                name: "RankDocuments".into(),
                args: json!({"ranked_document_ids": [2]}),
            })],
            ..AiMessage::new("")
        };
        let model = Arc::new(FakeChatModel::new([Ok(reply)]));
        let out = LLMListwiseRerank::from_llm(model).unwrap().compress(docs(), "q").await.unwrap();
        assert_eq!(out, vec![docs()[2].clone()]);
    }
}
