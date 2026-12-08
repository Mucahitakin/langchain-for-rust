//! Chat message history, as Python's `Neo4jChatMessageHistory`.

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::ToolMessage;
use langchain_core::{Error, Message, Result};
use serde_json::{Map, Value, json};

use crate::client::Neo4jClient;
use crate::schema::quote;

/// The messages of one session, stored as a linked list: a session node
/// (label `Session` by default, with `id`) points with `LAST_MESSAGE` to the
/// newest `Message` node, and every message points with `NEXT` to the one
/// after it. Messages hold `role` (`human`, `ai`, `system` or `tool`),
/// `content` and `createdAt`; the queries are those of `neo4j_graphrag`.
///
/// Reading returns the last `2 * window` + 1 messages at most (window 3 by
/// default), as Python does. Only the text of each message is kept: tool
/// calls, ids and names are not stored.
#[derive(Debug, Clone)]
pub struct Neo4jChatMessageHistory {
    client: Neo4jClient,
    session_id: String,
    node_label: String,
    window: usize,
}

impl Neo4jChatMessageHistory {
    /// Opens the history of `session_id`, creating its session node, with
    /// the label `Session` and a window of 3.
    pub async fn new(client: Neo4jClient, session_id: &str) -> Result<Self> {
        Self::with_options(client, session_id, "Session", 3).await
    }

    /// Opens the history with another session label and window.
    pub async fn with_options(
        client: Neo4jClient,
        session_id: &str,
        node_label: &str,
        window: usize,
    ) -> Result<Self> {
        if session_id.is_empty() {
            return Err(Error::InvalidInput(
                "Please ensure that the session_id parameter is provided".into(),
            ));
        }
        let history = Self {
            client,
            session_id: session_id.to_owned(),
            node_label: node_label.to_owned(),
            window,
        };
        let query = format!(
            "MERGE (s:{} {{id:$session_id}}) ON CREATE SET s.createdAt=datetime() ON MATCH SET \
             s.updatedAt=datetime() ",
            quote(&history.node_label)
        );
        history.client.query(&query, &history.session_params()).await?;
        Ok(history)
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    fn session_params(&self) -> Map<String, Value> {
        let mut params = Map::new();
        params.insert("session_id".into(), Value::String(self.session_id.clone()));
        params
    }

    /// Removes the messages, and with `delete_session_node` the session
    /// node too.
    pub async fn clear_session(&self, delete_session_node: bool) -> Result<()> {
        let label = quote(&self.node_label);
        let query = if delete_session_node {
            format!(
                "MATCH (s:{label}) WHERE s.id = $session_id OPTIONAL MATCH \
                 p=(s)-[:LAST_MESSAGE]->(:Message)<-[:NEXT*0..]-(:Message) WITH CASE WHEN p IS \
                 NULL THEN [s] ELSE nodes(p) END AS nodes UNWIND nodes AS node DETACH DELETE node;"
            )
        } else {
            format!(
                "MATCH (s:{label})-[:LAST_MESSAGE]->(last_message:Message) WHERE s.id = \
                 $session_id MATCH p=(last_message)<-[:NEXT*0..]-(:Message) UNWIND nodes(p) as \
                 node DETACH DELETE node;"
            )
        };
        self.client.query(&query, &self.session_params()).await?;
        Ok(())
    }
}

fn role(message: &Message) -> &'static str {
    match message {
        Message::System { .. } => "system",
        Message::Human { .. } => "human",
        Message::Ai(_) => "ai",
        Message::Tool(_) => "tool",
    }
}

fn from_stored(role: &str, content: String) -> Result<Message> {
    Ok(match role {
        "human" | "user" => Message::human(content),
        "ai" | "assistant" => Message::ai(content),
        "system" => Message::system(content),
        "tool" => Message::Tool(ToolMessage { content, ..ToolMessage::default() }),
        other => {
            return Err(Error::Parse(format!("Got unexpected message type: {other}")));
        }
    })
}

#[async_trait]
impl ChatMessageHistory for Neo4jChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        let query = format!(
            "MATCH (s:{})-[:LAST_MESSAGE]->(last_message) WHERE s.id = $session_id MATCH \
             p=(last_message)<-[:NEXT*0..{}]-() WITH p, length(p) AS length ORDER BY length DESC \
             LIMIT 1 UNWIND reverse(nodes(p)) AS node RETURN {{data:{{content: node.content}}, \
             role:node.role}} AS result",
            quote(&self.node_label),
            self.window * 2
        );
        let rows = self.client.query(&query, &self.session_params()).await?;
        rows.into_iter()
            .map(|row| {
                let result = row.get("result").cloned().unwrap_or(Value::Null);
                let role =
                    result.get("role").and_then(Value::as_str).unwrap_or_default().to_owned();
                let content = match result.pointer("/data/content") {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Null) | None => String::new(),
                    Some(other) => other.to_string(),
                };
                from_stored(&role, content)
            })
            .collect()
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        let query = format!(
            "MATCH (s:{}) WHERE s.id = $session_id OPTIONAL MATCH \
             (s)-[lm:LAST_MESSAGE]->(last_message) CREATE (s)-[:LAST_MESSAGE]->(new:Message) SET \
             new += {{role:$role, content:$content, createdAt: datetime()}} WITH new, lm, \
             last_message WHERE last_message IS NOT NULL CREATE (last_message)-[:NEXT]->(new) \
             DELETE lm",
            quote(&self.node_label)
        );
        for message in messages {
            let mut params = self.session_params();
            params.insert("role".into(), json!(role(&message)));
            params.insert("content".into(), json!(message.text()));
            self.client.query(&query, &params).await?;
        }
        Ok(())
    }

    /// Removes the messages and keeps the session node, as Python's
    /// `clear()`.
    async fn clear(&self) -> Result<()> {
        self.clear_session(false).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_roles() {
        assert_eq!(role(&Message::human("x")), "human");
        assert!(matches!(from_stored("ai", "y".into()), Ok(Message::Ai(_))));
        assert!(from_stored("chat", "y".into()).is_err());
    }
}
