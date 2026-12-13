//! Document loaders that do IO: web pages, sitemaps, crawls, GitHub
//! repositories, cloud object stores, SaaS APIs (Confluence, Jira, Notion,
//! Airtable, Firecrawl, YouTube) and audio transcription (AssemblyAI,
//! OpenAI), laid out like `@langchain/community/document_loaders/web`. Each
//! module is behind the feature named in the table of the crate
//! documentation, and every loader implements `langchain_core::BaseLoader`,
//! with a `lazy_load` that streams documents (and pages of listings) instead
//! of holding them all.
//!
//! Files from Git hosts and object stores are parsed by their extension with
//! the loaders of `langchain-document-loaders` (text, Markdown, CSV, JSON,
//! HTML, and PDF, DOCX, PPTX, EPUB and subtitles with the `loader-*`
//! features), on Tokio's blocking pool and under its `Limits`.
//!
//! Web pages are fetched by `WebFetcher`, which refuses to reach private
//! networks (see its documentation). The cloud, SaaS and audio loaders talk
//! only to their configured API endpoint through `langchain-http` (TLS, no
//! redirects, deadlines, size limits, secrets removed from errors); their
//! keys are `SecretString`s that their `Debug` output leaves out. Ids that go
//! into URL paths are checked or percent-encoded, so they cannot reach other
//! endpoints.
//!
//! Every loader bounds what it returns (`with_max_documents`, plus page,
//! file or object counts) and how many requests run at once
//! (`with_concurrency`). Loaders that wait for a job (Firecrawl crawls,
//! AssemblyAI transcripts) poll with growing intervals, under a deadline and
//! a number of checks. After the first error a lazy stream ends.

#[cfg(feature = "document-loaders")]
mod common;
#[cfg(any(feature = "sitemap", feature = "s3", feature = "azure-blob"))]
mod xml;

#[cfg(feature = "airtable")]
pub mod airtable;
#[cfg(feature = "assemblyai")]
pub mod assemblyai;
#[cfg(feature = "async-html")]
pub mod async_html;
#[cfg(any(feature = "confluence", feature = "jira"))]
mod atlassian;
#[cfg(feature = "azure-blob")]
pub mod azure_blob;
#[cfg(feature = "browser-cdp")]
pub mod browser;
#[cfg(feature = "browserbase")]
pub mod browserbase;
#[cfg(feature = "browserless")]
pub mod browserless;
#[cfg(feature = "chromium")]
pub mod chromium;
#[cfg(feature = "confluence")]
pub mod confluence;
#[cfg(feature = "docling")]
pub mod docling;
#[cfg(feature = "unstructured-excel")]
mod excel_pandas;
#[cfg(feature = "web")]
pub mod fetcher;
#[cfg(feature = "figma")]
pub mod figma;
#[cfg(feature = "firecrawl")]
pub mod firecrawl;
#[cfg(feature = "gcs")]
pub mod gcs;
#[cfg(feature = "gitbook")]
pub mod gitbook;
#[cfg(feature = "github")]
pub mod github;
#[cfg(feature = "google-drive")]
pub mod google_drive;
#[cfg(feature = "unstructured-email")]
pub(crate) mod html_libxml;
#[cfg(feature = "jira")]
pub mod jira;
#[cfg(any(feature = "unstructured-excel", feature = "unstructured-email"))]
pub mod langdetect;
#[cfg(feature = "notion-api")]
pub mod notion_api;
#[cfg(feature = "openai-whisper")]
pub mod openai_whisper;
#[cfg(feature = "outlook-message")]
pub mod outlook_message;
#[cfg(feature = "outlook-message")]
mod outlook_rtf;
#[cfg(feature = "playwright")]
pub mod playwright;
#[cfg(feature = "recursive-url")]
pub mod recursive_url;
#[cfg(feature = "s3")]
pub mod s3;
#[cfg(feature = "selenium")]
pub mod selenium;
#[cfg(feature = "sitemap")]
pub mod sitemap;
#[cfg(feature = "unstructured")]
pub mod unstructured;
#[cfg(feature = "unstructured-email")]
mod unstructured_auto;
#[cfg(any(feature = "unstructured-excel", feature = "unstructured-email"))]
pub mod unstructured_elements;
#[cfg(feature = "unstructured-email")]
pub mod unstructured_email;
#[cfg(feature = "unstructured-excel")]
pub mod unstructured_excel;
#[cfg(feature = "unstructured-email")]
pub mod unstructured_html;
#[cfg(any(feature = "unstructured-excel", feature = "unstructured-email"))]
mod unstructured_lang_tables;
#[cfg(any(feature = "unstructured-excel", feature = "unstructured-email"))]
pub mod unstructured_nlp;
#[cfg(feature = "web")]
pub mod web_base;
#[cfg(feature = "youtube")]
pub mod youtube;

#[cfg(feature = "airtable")]
pub use airtable::AirtableLoader;
#[cfg(feature = "assemblyai")]
pub use assemblyai::{
    AudioSource, AudioSubtitleLoader, AudioTranscriptLoader, AudioTranscriptParagraphsLoader,
    AudioTranscriptSentencesLoader, SubtitleFormat,
};
#[cfg(feature = "async-html")]
pub use async_html::AsyncHtmlLoader;
#[cfg(any(feature = "confluence", feature = "jira"))]
pub use atlassian::AtlassianAuth;
#[cfg(feature = "azure-blob")]
pub use azure_blob::{
    AzureBlobAuth, AzureBlobContainer, AzureBlobStorageContainerLoader, AzureBlobStorageFileLoader,
};
#[cfg(feature = "browser-cdp")]
pub use browser::{Browser, BrowserProxy, Page, PageResponse};
#[cfg(feature = "browserbase")]
pub use browserbase::BrowserbaseLoader;
#[cfg(feature = "browserless")]
pub use browserless::BrowserlessLoader;
#[cfg(feature = "chromium")]
pub use chromium::AsyncChromiumLoader;
#[cfg(feature = "confluence")]
pub use confluence::ConfluencePagesLoader;
#[cfg(feature = "docling")]
pub use docling::{DoclingLoader, ExportType as DoclingExportType};
#[cfg(feature = "web")]
pub use fetcher::{FetchedPage, WebFetcher, WebFetcherBuilder, is_public_ip};
#[cfg(feature = "figma")]
pub use figma::FigmaFileLoader;
#[cfg(feature = "firecrawl")]
pub use firecrawl::{FireCrawlLoader, FireCrawlMode};
#[cfg(feature = "gcs")]
pub use gcs::{GcsBucket, GcsDirectoryLoader, GcsLoader};
#[cfg(feature = "gitbook")]
pub use gitbook::GitbookLoader;
#[cfg(feature = "github")]
pub use github::GithubRepoLoader;
#[cfg(feature = "jira")]
pub use jira::JiraProjectLoader;
#[cfg(feature = "document-loaders")]
pub use langchain_document_loaders::Limits;
#[cfg(feature = "notion-api")]
pub use notion_api::{NotionApiLoader, NotionTarget};
#[cfg(feature = "openai-whisper")]
pub use openai_whisper::OpenAIWhisperAudio;
#[cfg(feature = "outlook-message")]
pub use outlook_message::OutlookMessageLoader;
#[cfg(feature = "playwright")]
pub use playwright::{PlaywrightEvaluator, PlaywrightUrlLoader, UnstructuredHtmlEvaluator};
#[cfg(feature = "recursive-url")]
pub use recursive_url::RecursiveUrlLoader;
#[cfg(feature = "s3")]
pub use s3::{S3Addressing, S3Bucket, S3DirectoryLoader, S3Loader};
#[cfg(feature = "selenium")]
pub use selenium::{SeleniumBrowser, SeleniumUrlLoader};
#[cfg(feature = "sitemap")]
pub use sitemap::SitemapLoader;
#[cfg(feature = "unstructured")]
pub use unstructured::UnstructuredLoader;
#[cfg(feature = "web")]
pub use web_base::WebBaseLoader;
#[cfg(feature = "youtube")]
pub use youtube::YoutubeLoader;
