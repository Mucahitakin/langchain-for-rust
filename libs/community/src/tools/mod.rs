//! Tools for agents, one module per integration, laid out like
//! `@langchain/community/tools`. Each module is behind the feature named in
//! the table of the crate documentation, and every tool implements
//! `langchain_core::Tool`: it describes typed arguments with a JSON schema,
//! checks the arguments it is given, and returns concise text (JSON where
//! LangChain JS returns JSON).
//!
//! The tools that call web APIs use `langchain-http`, so they have its
//! safeguards: TLS, no redirects, deadlines (30 seconds by default here),
//! bounded replies (8 MiB by default here), and keys removed from errors.
//! Text a tool returns is cut to a configurable number of characters.
//! Failures that the model may see (API errors, timeouts) become
//! `langchain_core::Error::Tool` with the key removed;
//! configuration problems stay hidden from the model.
//!
//! Arguments come from the model. Values that end up in a URL path are
//! percent-encoded and checked, so they cannot reach other API endpoints;
//! values for email headers are checked for line breaks. Tools that act on
//! the world (sending email or chat messages, creating events, invoking
//! functions, starting executions) report
//! `requires_approval` (of `langchain_core::Tool`) by default,
//! and their default clients do not retry, so a request is not repeated.

#[cfg(feature = "tools")]
pub(crate) mod common;

#[cfg(feature = "aws-lambda")]
pub mod aws_lambda;
#[cfg(feature = "aws-sfn")]
pub mod aws_sfn;
#[cfg(feature = "brave-search")]
pub mod brave_search;
#[cfg(feature = "calculator")]
pub mod calculator;
#[cfg(feature = "discord")]
pub mod discord;
#[cfg(feature = "duckduckgo")]
pub mod duckduckgo;
#[cfg(feature = "gmail")]
pub mod gmail;
#[cfg(feature = "google-calendar")]
pub mod google_calendar;
#[cfg(feature = "google-finance")]
pub mod google_finance;
#[cfg(feature = "google-jobs")]
pub mod google_jobs;
#[cfg(feature = "google-lens")]
pub mod google_lens;
#[cfg(feature = "google-places")]
pub mod google_places;
#[cfg(feature = "google-scholar")]
pub mod google_scholar;
#[cfg(feature = "google-search")]
pub mod google_search;
#[cfg(feature = "google-trends")]
pub mod google_trends;
#[cfg(feature = "python-repl")]
pub mod python_repl;
#[cfg(feature = "requests")]
pub mod requests;
#[cfg(feature = "searchapi")]
pub mod searchapi;
#[cfg(feature = "searxng")]
pub mod searxng;
#[cfg(feature = "serpapi")]
pub mod serpapi;
#[cfg(any(
    feature = "google-finance",
    feature = "google-jobs",
    feature = "google-lens",
    feature = "google-scholar",
    feature = "google-trends"
))]
mod serpapi_engine;
#[cfg(feature = "serper")]
pub mod serper;
#[cfg(feature = "sql-database")]
pub mod sql_database;
#[cfg(feature = "stackexchange")]
pub mod stackexchange;
#[cfg(feature = "tavily")]
pub mod tavily;
#[cfg(feature = "tavily")]
pub mod tavily_crawl;
#[cfg(feature = "wikipedia")]
pub mod wikipedia;
#[cfg(feature = "wolframalpha")]
pub mod wolframalpha;

#[cfg(feature = "aws-lambda")]
pub use aws_lambda::AwsLambdaInvoke;
#[cfg(feature = "aws-sfn")]
pub use aws_sfn::{
    StepFunctionsClient, StepFunctionsDescribeExecution, StepFunctionsSendTaskSuccess,
    StepFunctionsStartExecution,
};
#[cfg(feature = "brave-search")]
pub use brave_search::BraveSearch;
#[cfg(feature = "calculator")]
pub use calculator::Calculator;
#[cfg(feature = "discord")]
pub use discord::{
    DiscordChannelSearch, DiscordClient, DiscordGetGuilds, DiscordGetMessages,
    DiscordGetTextChannels, DiscordMentions, DiscordSendMessage,
};
#[cfg(feature = "duckduckgo")]
pub use duckduckgo::DuckDuckGoSearch;
#[cfg(feature = "gmail")]
pub use gmail::{
    GmailClient, GmailCreateDraft, GmailGetMessage, GmailGetThread, GmailSearch, GmailSendMessage,
};
#[cfg(feature = "google-calendar")]
pub use google_calendar::{GoogleCalendarClient, GoogleCalendarCreate, GoogleCalendarView};
#[cfg(feature = "google-finance")]
pub use google_finance::{GoogleFinanceAPIWrapper, GoogleFinanceQueryRun};
#[cfg(feature = "google-jobs")]
pub use google_jobs::{GoogleJobsAPIWrapper, GoogleJobsQueryRun};
#[cfg(feature = "google-lens")]
pub use google_lens::{GoogleLensAPIWrapper, GoogleLensQueryRun};
#[cfg(feature = "google-places")]
pub use google_places::{GooglePlacesAPIWrapper, GooglePlacesTool};
#[cfg(feature = "google-scholar")]
pub use google_scholar::{GoogleScholarAPIWrapper, GoogleScholarQueryRun};
#[cfg(feature = "google-search")]
pub use google_search::{GoogleSearchAPIWrapper, GoogleSearchResults, GoogleSearchRun};
#[cfg(feature = "google-trends")]
pub use google_trends::{GoogleTrendsAPIWrapper, GoogleTrendsQueryRun};
#[cfg(feature = "requests")]
pub use requests::{
    GenericRequestsWrapper, RequestsDeleteTool, RequestsGetTool, RequestsPatchTool,
    RequestsPostTool, RequestsPutTool, RequestsToolkit, ResponseContentType,
};
#[cfg(feature = "searchapi")]
pub use searchapi::{SearchApiAPIWrapper, SearchApiResults, SearchApiRun};
#[cfg(feature = "searxng")]
pub use searxng::SearxngSearch;
#[cfg(feature = "serpapi")]
pub use serpapi::SerpApi;
#[cfg(feature = "serper")]
pub use serper::Serper;
#[cfg(feature = "sql-database")]
pub use sql_database::{
    InfoSQLDatabaseTool, ListSQLDatabaseTool, QuerySQLCheckerTool, QuerySQLDatabaseTool,
    SQLDatabaseToolkit,
};
#[cfg(feature = "stackexchange")]
pub use stackexchange::StackExchangeTool;
#[cfg(feature = "tavily")]
pub use tavily::{TavilyExtract, TavilySearch};
#[cfg(feature = "tavily")]
pub use tavily_crawl::{TavilyCategory, TavilyCrawl, TavilyMap};
#[cfg(feature = "wikipedia")]
pub use wikipedia::WikipediaQueryRun;
#[cfg(feature = "wolframalpha")]
pub use wolframalpha::WolframAlphaTool;
