//! Retrieving with several rewordings of a question.

use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::try_join_all;
use langchain_core::{ChatModel, ChatRequest, Document, Error, Message, Result, Retriever};

/// The default prompt; `{count}` and `{question}` are filled in.
pub const DEFAULT_MULTI_QUERY_PROMPT: &str = "You are an AI language model assistant. Your task is \
to generate {count} different versions of the given user question to retrieve relevant documents \
from a vector database. By generating multiple perspectives on the user question, your goal is to \
help the user overcome some of the limitations of distance-based similarity search.\n\n\
Provide these alternative questions separated by newlines, with nothing else.\n\n\
Original question: {question}";

/// Asks a chat model for several versions of the query, retrieves for each
/// one concurrently with a base retriever, and returns the unique documents
/// in the order they were first found.
///
/// The model's reply is read line by line: blank lines are dropped, and
/// list markers such as `1.`, `2)` or `-` are removed. If the reply has no
/// usable line, the original query is used. Documents are the same when they
/// have the same [`Document::id`], or, without ids, the same text and
/// metadata.
#[derive(Clone)]
pub struct MultiQueryRetriever {
    retriever: Arc<dyn Retriever>,
    model: Arc<dyn ChatModel>,
    count: usize,
    prompt: String,
    include_original: bool,
}

impl MultiQueryRetriever {
    /// Generates 3 queries with `model` and searches with `retriever`.
    pub fn new(retriever: Arc<dyn Retriever>, model: Arc<dyn ChatModel>) -> Self {
        Self {
            retriever,
            model,
            count: 3,
            prompt: DEFAULT_MULTI_QUERY_PROMPT.into(),
            include_original: false,
        }
    }

    /// Asks for `count` queries (at least 1); extra lines in the reply are
    /// ignored.
    #[must_use]
    pub fn with_query_count(mut self, count: usize) -> Self {
        self.count = count.max(1);
        self
    }

    /// Replaces the prompt. It must contain `{question}`; `{count}` is
    /// optional.
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Result<Self> {
        let prompt = prompt.into();
        if !prompt.contains("{question}") {
            return Err(Error::Template("the prompt must contain {question}".into()));
        }
        self.prompt = prompt;
        Ok(self)
    }

    /// Also searches with the original query.
    #[must_use]
    pub fn with_original_query(mut self, include: bool) -> Self {
        self.include_original = include;
        self
    }

    /// The queries the model proposes for `question`.
    pub async fn generate_queries(&self, question: &str) -> Result<Vec<String>> {
        let prompt =
            self.prompt.replace("{count}", &self.count.to_string()).replace("{question}", question);
        let reply = self.model.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?;
        Ok(parse_lines(&reply.text(), self.count))
    }
}

/// Non-empty lines without list markers, at most `limit`, without repeats.
fn parse_lines(text: &str, limit: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    text.lines()
        .map(strip_marker)
        .filter(|line| !line.is_empty() && seen.insert(line.to_owned()))
        .take(limit)
        .map(str::to_owned)
        .collect()
}

fn strip_marker(line: &str) -> &str {
    let line = line.trim();
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    let rest = &line[digits..];
    let rest = if digits > 0 {
        match rest.strip_prefix('.').or_else(|| rest.strip_prefix(')')) {
            Some(after) => after,
            None => return line,
        }
    } else {
        rest.strip_prefix(['-', '*', '•']).unwrap_or(rest)
    };
    rest.trim()
}

fn identity(document: &Document) -> String {
    match &document.id {
        Some(id) => format!("i:{id}"),
        None => format!(
            "t:{}\u{0}{}",
            document.page_content,
            serde_json::Value::Object(document.metadata.clone())
        ),
    }
}

#[async_trait]
impl Retriever for MultiQueryRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let mut queries = self.generate_queries(query).await?;
        if self.include_original || queries.is_empty() {
            queries.insert(0, query.to_owned());
        }
        let results =
            try_join_all(queries.iter().map(|query| self.retriever.retrieve(query))).await?;
        let mut seen = HashSet::new();
        Ok(results
            .into_iter()
            .flatten()
            .filter(|document| seen.insert(identity(document)))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::Mutex;

    use langchain_core::AiMessage;
    use langchain_core::testing::FakeChatModel;

    use super::*;

    /// Returns one document per query word, and records the queries.
    #[derive(Default)]
    struct Echo(Mutex<Vec<String>>);

    #[async_trait]
    impl Retriever for Echo {
        async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
            self.0.lock().unwrap().push(query.to_owned());
            Ok(query.split_whitespace().map(Document::new).collect())
        }
    }

    #[test]
    fn parses_lists_of_queries() {
        let text = "1. alpha beta\n\n2) gamma\n- delta\n* alpha beta\n  • eps  \n2024 plan\nzeta";
        assert_eq!(
            parse_lines(text, 9),
            ["alpha beta", "gamma", "delta", "eps", "2024 plan", "zeta"]
        );
        assert_eq!(parse_lines(text, 2), ["alpha beta", "gamma"]);
    }

    #[tokio::test]
    async fn retrieves_for_each_query_and_unions() {
        let echo = Arc::new(Echo::default());
        let model =
            Arc::new(FakeChatModel::new([Ok(AiMessage::new("1. a b\n2. b c\n3. c d\n4. e"))]));
        let retriever =
            MultiQueryRetriever::new(echo.clone(), model.clone()).with_original_query(true);
        let found = retriever.retrieve("q").await.unwrap();
        let texts: Vec<_> = found.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(texts, ["q", "a", "b", "c", "d"]);
        let mut asked = echo.0.lock().unwrap().clone();
        asked.sort();
        assert_eq!(asked, ["a b", "b c", "c d", "q"]);
        let prompt = model.requests()[0].messages[0].text();
        assert!(
            prompt.contains("generate 3 different versions") && prompt.ends_with("question: q")
        );
    }

    #[tokio::test]
    async fn falls_back_to_the_question_and_checks_prompts() {
        let echo = Arc::new(Echo::default());
        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("  \n"))]));
        let retriever = MultiQueryRetriever::new(echo.clone(), model);
        assert_eq!(retriever.retrieve("only").await.unwrap().len(), 1);
        assert!(retriever.clone().with_prompt("no placeholder").is_err());
        let failing = MultiQueryRetriever::new(echo, Arc::new(FakeChatModel::new([])));
        assert!(failing.retrieve("q").await.is_err());
    }
}
