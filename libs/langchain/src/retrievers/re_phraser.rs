//! Rewriting a question for search before retrieving.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{ChatModel, ChatRequest, Document, Error, Message, Result, Retriever};

use crate::query_constructor::py_format;

/// Python's `DEFAULT_TEMPLATE` of `RePhraseQueryRetriever`; `{question}` is
/// filled in.
pub const DEFAULT_REPHRASE_TEMPLATE: &str = "You are an assistant tasked with taking a natural language \
query from a user and converting it into a query for a vectorstore. \
In this process, you strip out information that is not relevant for \
the retrieval task. Here is the user query: {question}";

/// Asks a chat model to rewrite the question, then retrieves with the
/// rewritten text. Python's `RePhraseQueryRetriever`.
///
/// The prompt is sent as one human message and the reply's text is used
/// as is, as Python's `StrOutputParser` does.
#[derive(Clone)]
pub struct RePhraseQueryRetriever {
    retriever: Arc<dyn Retriever>,
    model: Arc<dyn ChatModel>,
    template: String,
}

impl RePhraseQueryRetriever {
    /// Uses [`DEFAULT_REPHRASE_TEMPLATE`]. Python's `from_llm`.
    pub fn from_llm(retriever: Arc<dyn Retriever>, model: Arc<dyn ChatModel>) -> Self {
        Self { retriever, model, template: DEFAULT_REPHRASE_TEMPLATE.into() }
    }

    /// Replaces the prompt, a Python format string with the variable
    /// `question`.
    pub fn with_prompt(mut self, template: impl Into<String>) -> Result<Self> {
        let template = template.into();
        py_format(&template, &[("question", "")])
            .map_err(|e| Error::Template(format!("invalid prompt: {e}")))?;
        self.template = template;
        Ok(self)
    }

    /// The rewritten question.
    pub async fn rephrase(&self, query: &str) -> Result<String> {
        let prompt = py_format(&self.template, &[("question", query)])?;
        let reply = self.model.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?;
        Ok(reply.text())
    }
}

#[async_trait]
impl Retriever for RePhraseQueryRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let rephrased = self.rephrase(query).await?;
        tracing::info!("Re-phrased question: {rephrased}");
        self.retriever.retrieve(&rephrased).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::AiMessage;
    use langchain_core::testing::FakeChatModel;

    use super::*;

    struct Echo;

    #[async_trait]
    impl Retriever for Echo {
        async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
            Ok(vec![Document::new(query)])
        }
    }

    #[tokio::test]
    async fn retrieves_with_the_rewritten_question() {
        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("cats"))]));
        let retriever = RePhraseQueryRetriever::from_llm(Arc::new(Echo), model.clone());
        assert_eq!(
            retriever.retrieve("tell me about cats please").await.unwrap(),
            vec![Document::new("cats")]
        );
        let sent = model.requests()[0].messages[0].text();
        assert!(sent.ends_with("Here is the user query: tell me about cats please"));
        assert!(
            RePhraseQueryRetriever::from_llm(Arc::new(Echo), model).with_prompt("{nope}").is_err()
        );
    }
}
