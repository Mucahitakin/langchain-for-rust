//! Discord tools, like the Discord tools of LangChain JS
//! (`DiscordGetMessagesTool`, `DiscordChannelSearchTool`,
//! `DiscordSendMessagesTool`, `DiscordGetGuildsTool`,
//! `DiscordGetTextChannelsTool`), over the Discord REST API v10.
//!
//! # Auth
//!
//! A bot token (`DISCORD_BOT_TOKEN` for [`DiscordClient::from_env`]), sent
//! as `Authorization: Bot <token>` and removed from errors. The bot needs
//! the *Message Content* intent to read message text, and the permissions
//! to view and send in the channels.
//!
//! # Safety
//!
//! Ids from the model must be Discord snowflakes (digits only) and are
//! encoded into one path segment. [`DiscordSendMessage`] sends only to the
//! channel it was created for, requires approval by default, is not retried,
//! and sets `allowed_mentions` so that the bot cannot ping `@everyone`,
//! `@here`, roles or users unless allowed.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, approval_setter, default_config, definition, limit_chars, parse_args,
    path_segment, required, shorten, to_json, tool_setters, visible,
};

const PROVIDER: &str = "discord";
const ENDPOINT: &str = "https://discord.com/api/v10";
/// Environment variable read by [`DiscordClient::from_env`].
pub const DISCORD_BOT_TOKEN_VARIABLE: &str = "DISCORD_BOT_TOKEN";
/// Environment variable of the default channel, read by
/// [`DiscordClient::from_env`].
pub const DISCORD_CHANNEL_ID_VARIABLE: &str = "DISCORD_CHANNEL_ID";
/// Longest message Discord accepts, in characters.
const MAX_MESSAGE_CHARS: usize = 2000;
const MAX_CONTENT_CHARS: usize = 2000;

/// The bot's connection to Discord, shared by the Discord tools. Cloning is
/// cheap.
#[derive(Clone)]
pub struct DiscordClient {
    read: HttpClient,
    write: HttpClient,
    channel_id: Option<String>,
}

impl fmt::Debug for DiscordClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscordClient")
            .field("channel_id", &self.channel_id)
            .finish_non_exhaustive()
    }
}

impl DiscordClient {
    /// A client with this bot token.
    pub fn new(bot_token: &SecretString) -> Result<Self> {
        Self::with_config(bot_token, default_config(ENDPOINT))
    }

    /// Reads the token from `DISCORD_BOT_TOKEN`, and the default channel
    /// from `DISCORD_CHANNEL_ID` if set.
    pub fn from_env() -> Result<Self> {
        let client = Self::new(&SecretString::from_env(DISCORD_BOT_TOKEN_VARIABLE)?)?;
        match std::env::var(DISCORD_CHANNEL_ID_VARIABLE) {
            Ok(id) if !id.trim().is_empty() => client.with_channel_id(id.trim()),
            _ => Ok(client),
        }
    }

    /// Uses another endpoint or limits, for example a test server;
    /// `config.base_url` includes `/api/v10`. Sending never retries,
    /// whatever `config.retry` says.
    pub fn with_config(bot_token: &SecretString, config: HttpConfig) -> Result<Self> {
        let mut once = config.clone();
        once.retry = langchain_core::utils::RetryPolicy::none();
        let build = |config: HttpConfig| -> Result<HttpClient> {
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bot ", bot_token)
        };
        Ok(Self { read: build(config)?, write: build(once)?, channel_id: None })
    }

    /// The channel used when the model names none, and the one
    /// [`DiscordSendMessage`] sends to.
    pub fn with_channel_id(mut self, channel_id: &str) -> Result<Self> {
        self.channel_id = Some(snowflake("channel id", channel_id)?);
        Ok(self)
    }

    /// The reading tools, plus [`DiscordSendMessage`] when a channel is set.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        let mut tools: Vec<Arc<dyn Tool>> = vec![
            Arc::new(DiscordGetMessages::new(self)),
            Arc::new(DiscordChannelSearch::new(self)),
            Arc::new(DiscordGetGuilds::new(self)),
            Arc::new(DiscordGetTextChannels::new(self)),
        ];
        if let Ok(send) = DiscordSendMessage::new(self) {
            tools.push(Arc::new(send));
        }
        tools
    }

    /// The channel `given` by the model, else the default one.
    fn channel(&self, given: Option<&str>) -> Result<String> {
        match given.map(str::trim).filter(|c| !c.is_empty()) {
            Some(id) => snowflake("channel id", id),
            None => self.channel_id.clone().ok_or_else(|| {
                Error::InvalidInput("no channel id was given and none is configured".into())
            }),
        }
    }

    async fn messages(&self, channel: &str, limit: u32) -> Result<Vec<Value>> {
        let path = format!("/channels/{channel}/messages?limit={}", limit.clamp(1, 100));
        let reply: Value = self.read.get_json(&path).await.map_err(visible)?;
        Ok(reply.as_array().cloned().unwrap_or_default())
    }
}

/// A Discord id: 1 to 20 digits, encoded for a path segment.
fn snowflake(what: &str, id: &str) -> Result<String> {
    let id = id.trim();
    if id.is_empty() || id.len() > 20 || !id.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::InvalidInput(format!("the {what} must be a Discord id (digits)")));
    }
    path_segment(what, id)
}

fn summarize_message(message: &Value) -> Value {
    json!({
        "id": message.get("id"),
        "author": message.pointer("/author/username"),
        "content": shorten(
            message.get("content").and_then(Value::as_str).unwrap_or_default(),
            MAX_CONTENT_CHARS,
        ),
        "timestamp": message.get("timestamp"),
    })
}

// ----------------------------------------------------------- get messages --

/// Arguments of [`DiscordGetMessages`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscordGetMessagesInput {
    /// The channel id; the configured channel when left out.
    #[serde(default)]
    pub channel_id: Option<String>,
    /// How many recent messages to return (1 to 100, 10 by default).
    #[serde(default)]
    pub limit: Option<u32>,
}

/// Returns the latest messages of a channel as a JSON array of `{id,
/// author, content, timestamp}`, newest first.
#[derive(Clone)]
pub struct DiscordGetMessages {
    definition: ToolDefinition,
    client: DiscordClient,
    max_output_chars: usize,
}

tool_setters!(DiscordGetMessages);

impl fmt::Debug for DiscordGetMessages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscordGetMessages")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl DiscordGetMessages {
    /// The tool `discord-get-messages`.
    pub fn new(client: &DiscordClient) -> Self {
        let description = "A discord tool. useful for reading messages from a discord channel. \
             Input is an optional channel id and number of messages.";
        Self {
            definition: definition::<DiscordGetMessagesInput>("discord-get-messages", description),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for DiscordGetMessages {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: DiscordGetMessagesInput = parse_args(args)?;
        let channel = self.client.channel(input.channel_id.as_deref())?;
        let messages = self.client.messages(&channel, input.limit.unwrap_or(10)).await?;
        let messages: Vec<Value> = messages.iter().map(summarize_message).collect();
        Ok(limit_chars(to_json(&messages)?, self.max_output_chars))
    }
}

// --------------------------------------------------------- channel search --

/// Arguments of [`DiscordChannelSearch`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscordChannelSearchInput {
    /// Text to look for in the messages (case-insensitive).
    pub query: String,
    /// The channel id; the configured channel when left out.
    #[serde(default)]
    pub channel_id: Option<String>,
}

/// Looks for text in the last 100 messages of a channel, as LangChain JS
/// does (bots cannot use Discord's search), and returns the matches as JSON.
#[derive(Clone)]
pub struct DiscordChannelSearch {
    definition: ToolDefinition,
    client: DiscordClient,
    max_output_chars: usize,
}

tool_setters!(DiscordChannelSearch);

impl fmt::Debug for DiscordChannelSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscordChannelSearch")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl DiscordChannelSearch {
    /// The tool `discord-channel-search`.
    pub fn new(client: &DiscordClient) -> Self {
        let description = "A discord tool. useful for searching for messages within a discord \
             channel. Input should be the text to look for, and optionally the channel id.";
        Self {
            definition: definition::<DiscordChannelSearchInput>(
                "discord-channel-search",
                description,
            ),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for DiscordChannelSearch {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: DiscordChannelSearchInput = parse_args(args)?;
        let needle = required("query", &input.query)?.to_lowercase();
        let channel = self.client.channel(input.channel_id.as_deref())?;
        let matches: Vec<Value> = self
            .client
            .messages(&channel, 100)
            .await?
            .iter()
            .filter(|m| {
                m.get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c.to_lowercase().contains(&needle))
            })
            .map(summarize_message)
            .collect();
        if matches.is_empty() {
            return Ok("No messages found.".into());
        }
        Ok(limit_chars(to_json(&matches)?, self.max_output_chars))
    }
}

// ------------------------------------------------------------ get guilds --

/// Arguments of [`DiscordGetGuilds`]: none.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscordGetGuildsInput {}

/// Lists the servers (guilds) the bot is in, as a JSON array of `{id,
/// name}`.
#[derive(Clone)]
pub struct DiscordGetGuilds {
    definition: ToolDefinition,
    client: DiscordClient,
    max_output_chars: usize,
}

tool_setters!(DiscordGetGuilds);

impl fmt::Debug for DiscordGetGuilds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscordGetGuilds")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl DiscordGetGuilds {
    /// The tool `discord-get-guilds`.
    pub fn new(client: &DiscordClient) -> Self {
        let description = "A discord tool. useful for getting a list of all servers/guilds \
             the bot is a member of. No input required.";
        Self {
            definition: definition::<DiscordGetGuildsInput>("discord-get-guilds", description),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for DiscordGetGuilds {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        // `null` is accepted as no arguments.
        let args = if args.is_null() { json!({}) } else { args };
        let DiscordGetGuildsInput {} = parse_args(args)?;
        let reply: Value = self.client.read.get_json("/users/@me/guilds").await.map_err(visible)?;
        let guilds: Vec<Value> = reply
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|g| json!({"id": g.get("id"), "name": g.get("name")}))
            .collect();
        Ok(limit_chars(to_json(&guilds)?, self.max_output_chars))
    }
}

// ------------------------------------------------------ get text channels --

/// Arguments of [`DiscordGetTextChannels`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscordGetTextChannelsInput {
    /// The server (guild) id.
    pub guild_id: String,
}

/// Lists the text channels of a server, as a JSON array of `{id, name}`.
#[derive(Clone)]
pub struct DiscordGetTextChannels {
    definition: ToolDefinition,
    client: DiscordClient,
    max_output_chars: usize,
}

tool_setters!(DiscordGetTextChannels);

impl fmt::Debug for DiscordGetTextChannels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscordGetTextChannels")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl DiscordGetTextChannels {
    /// The tool `discord-get-text-channels`.
    pub fn new(client: &DiscordClient) -> Self {
        let description = "A discord tool. useful for getting a list of all text channels in a \
             server/guild. Input should be a discord server id.";
        Self {
            definition: definition::<DiscordGetTextChannelsInput>(
                "discord-get-text-channels",
                description,
            ),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for DiscordGetTextChannels {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: DiscordGetTextChannelsInput = parse_args(args)?;
        let guild = snowflake("guild id", &input.guild_id)?;
        let reply: Value = self
            .client
            .read
            .get_json(&format!("/guilds/{guild}/channels"))
            .await
            .map_err(visible)?;
        let channels: Vec<Value> = reply
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            // 0: text channel, 5: announcement channel.
            .filter(|c| matches!(c.get("type").and_then(Value::as_u64), Some(0 | 5)))
            .map(|c| json!({"id": c.get("id"), "name": c.get("name")}))
            .collect();
        Ok(limit_chars(to_json(&channels)?, self.max_output_chars))
    }
}

// ----------------------------------------------------------- send message --

/// Who a sent message may notify.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiscordMentions {
    /// Nobody: mentions show as text but notify no one.
    #[default]
    None,
    /// Mentioned users only.
    Users,
    /// Mentioned users and roles, but never `@everyone` or `@here`.
    UsersAndRoles,
}

/// Arguments of [`DiscordSendMessage`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscordSendMessageInput {
    /// The text to send, at most 2000 characters.
    pub message: String,
}

/// Sends a message to the channel the tool was created for. Requires
/// approval by default.
#[derive(Clone)]
pub struct DiscordSendMessage {
    definition: ToolDefinition,
    client: DiscordClient,
    channel: String,
    mentions: DiscordMentions,
    approval: bool,
    max_output_chars: usize,
}

tool_setters!(DiscordSendMessage);
approval_setter!(DiscordSendMessage);

impl fmt::Debug for DiscordSendMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscordSendMessage")
            .field("name", &self.definition.name)
            .field("channel", &self.channel)
            .field("mentions", &self.mentions)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl DiscordSendMessage {
    /// The tool `discord-send-messages`, sending to the client's channel;
    /// an error when the client has none.
    pub fn new(client: &DiscordClient) -> Result<Self> {
        let channel = client.channel_id.clone().ok_or_else(|| {
            Error::Config("set a channel id on the Discord client to send messages".into())
        })?;
        let description = "A discord tool useful for sending messages to a discord channel. \
             Input should be the message to send.";
        Ok(Self {
            definition: definition::<DiscordSendMessageInput>("discord-send-messages", description),
            client: client.clone(),
            channel,
            mentions: DiscordMentions::None,
            approval: true,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Who messages may notify; nobody by default. `@everyone` and `@here`
    /// are never allowed.
    #[must_use]
    pub fn with_mentions(mut self, mentions: DiscordMentions) -> Self {
        self.mentions = mentions;
        self
    }
}

#[async_trait]
impl Tool for DiscordSendMessage {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: DiscordSendMessageInput = parse_args(args)?;
        let message = required("message", &input.message)?;
        if message.chars().count() > MAX_MESSAGE_CHARS {
            return Err(Error::InvalidInput(format!(
                "the message is longer than {MAX_MESSAGE_CHARS} characters"
            )));
        }
        let parse = match self.mentions {
            DiscordMentions::None => json!([]),
            DiscordMentions::Users => json!(["users"]),
            DiscordMentions::UsersAndRoles => json!(["users", "roles"]),
        };
        let body = json!({"content": message, "allowed_mentions": {"parse": parse}});
        let path = format!("/channels/{}/messages", self.channel);
        let reply: Value = self.client.write.post_json(&path, &body).await.map_err(visible)?;
        let id = reply.get("id").and_then(Value::as_str).unwrap_or_default();
        Ok(limit_chars(
            format!("Message sent successfully. Message id: {id}"),
            self.max_output_chars,
        ))
    }
}
