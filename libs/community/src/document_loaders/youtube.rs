//! The transcript of a YouTube video, like `YoutubeLoader` of LangChain JS.
//!
//! **This uses an unofficial endpoint that can change without notice.**
//! YouTube has no public API for captions of videos one does not own, so the
//! loader asks the internal "innertube" API that YouTube's own apps use
//! (`POST /youtubei/v1/player`) for the video's caption tracks, then fetches
//! the chosen track from the `timedtext` address it lists. LangChain JS goes
//! through `youtubei.js` for the same reason. When YouTube changes the API,
//! the client it expects can be set with
//! [`with_innertube_client`](YoutubeLoader::with_innertube_client).

use std::fmt;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use quick_xml::Reader;
use quick_xml::events::Event;
use serde::Deserialize;
use serde_json::json;
use url::Url;

use super::common::{DEFAULT_MAX_DOCUMENTS, finish};

const PROVIDER: &str = "youtube";
const ENDPOINT: &str = "https://www.youtube.com";
/// The client YouTube's Android app identifies as; its player replies carry
/// caption tracks without further tokens.
const CLIENT_NAME: &str = "ANDROID";
const CLIENT_VERSION: &str = "20.10.38";
/// Longest transcript kept, in bytes of text.
const MAX_TRANSCRIPT_BYTES: usize = 16 * 1024 * 1024;

/// Loads the transcript of one YouTube video as one document.
///
/// The video is given by its 11-character id or by a usual URL
/// (`youtube.com/watch?v=…`, `youtu.be/…`, `/embed/…`, `/shorts/…`,
/// `/live/…`, `m.` and `music.` hosts). The transcript is the first caption
/// track matching [`with_language`](Self::with_language) (a list of
/// language codes in order of preference, `en` by default), preferring
/// captions written by people over automatic ones; a video without such a
/// track is an error that lists the languages it has.
///
/// Metadata: `source` (`https://www.youtube.com/watch?v={id}`), `video_id`,
/// `language` and `generated` (whether the captions are automatic), plus
/// `title`, `author`, `channel_id`, `view_count`, `length_seconds` and
/// `description` when [`with_video_info`](Self::with_video_info) is set.
///
/// See the [module documentation](self): the endpoint is unofficial.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::YoutubeLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = YoutubeLoader::new("https://youtu.be/dQw4w9WgXcQ")?
///     .with_language(["de", "en"])
///     .with_video_info(true);
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct YoutubeLoader {
    http: HttpClient,
    base_url: String,
    video_id: String,
    languages: Vec<String>,
    video_info: bool,
    client_name: String,
    client_version: String,
    max_documents: usize,
}

impl fmt::Debug for YoutubeLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("YoutubeLoader")
            .field("video_id", &self.video_id)
            .field("languages", &self.languages)
            .field("video_info", &self.video_info)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlayerResponse {
    playability_status: Option<Playability>,
    captions: Option<Captions>,
    video_details: Option<VideoDetails>,
}

#[derive(Deserialize)]
struct Playability {
    status: Option<String>,
    reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Captions {
    player_captions_tracklist_renderer: Option<TrackList>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrackList {
    #[serde(default)]
    caption_tracks: Vec<CaptionTrack>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CaptionTrack {
    base_url: String,
    language_code: String,
    kind: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VideoDetails {
    title: Option<String>,
    author: Option<String>,
    channel_id: Option<String>,
    view_count: Option<String>,
    length_seconds: Option<String>,
    short_description: Option<String>,
}

#[derive(Deserialize)]
struct Json3 {
    #[serde(default)]
    events: Vec<Json3Event>,
}

#[derive(Deserialize)]
struct Json3Event {
    #[serde(default)]
    segs: Vec<Json3Segment>,
}

#[derive(Deserialize)]
struct Json3Segment {
    #[serde(default)]
    utf8: String,
}

/// Whether `id` looks like a YouTube video id: 11 letters, digits, `-` or `_`.
fn is_video_id(id: &str) -> bool {
    id.len() == 11 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// The video id in `video`: an id, or a YouTube URL (with or without
/// scheme).
pub(crate) fn video_id(video: &str) -> Result<String> {
    let video = video.trim();
    if is_video_id(video) {
        return Ok(video.to_owned());
    }
    let invalid = || Error::InvalidInput("not a YouTube video id or URL".into());
    let with_scheme =
        if video.contains("://") { video.to_owned() } else { format!("https://{video}") };
    let url = Url::parse(&with_scheme).map_err(|_| invalid())?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(invalid());
    }
    let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host);
    let mut segments = url.path_segments().map(Iterator::collect::<Vec<_>>).unwrap_or_default();
    segments.retain(|s| !s.is_empty());
    let candidate = match host {
        "youtu.be" => segments.first().map(|s| (*s).to_owned()),
        "youtube.com" | "m.youtube.com" | "music.youtube.com" | "youtube-nocookie.com" => {
            match segments.as_slice() {
                ["watch"] => url.query_pairs().find(|(k, _)| k == "v").map(|(_, v)| v.into_owned()),
                ["embed" | "shorts" | "live" | "v" | "e", id, ..] => Some((*id).to_owned()),
                _ => None,
            }
        }
        _ => None,
    };
    candidate.filter(|id| is_video_id(id)).ok_or_else(invalid)
}

impl YoutubeLoader {
    /// Loads the transcript of `video` (an id or URL) from `www.youtube.com`.
    /// An id or URL that is not a YouTube video is an error.
    pub fn new(video: &str) -> Result<Self> {
        Self::with_config(video, HttpConfig::new(ENDPOINT))
    }

    /// Uses another endpoint or limits; `config.base_url` is the YouTube
    /// host, such as `https://www.youtube.com`. Caption tracks are only
    /// fetched from that host.
    pub fn with_config(video: &str, config: HttpConfig) -> Result<Self> {
        let video_id = video_id(video)?;
        let base_url = config.base_url.trim_end_matches('/').to_owned();
        let http = HttpClient::new(PROVIDER, config)?.with_header("accept-language", "en-US,en")?;
        Ok(Self {
            http,
            base_url,
            video_id,
            languages: vec!["en".to_owned()],
            video_info: false,
            client_name: CLIENT_NAME.to_owned(),
            client_version: CLIENT_VERSION.to_owned(),
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// The video id.
    pub fn video_id(&self) -> &str {
        &self.video_id
    }

    /// Language codes in order of preference (`["en"]` by default). A code
    /// matches tracks of that language and its regional variants (`en`
    /// matches `en-GB`).
    #[must_use]
    pub fn with_language<I, S>(mut self, languages: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.languages = languages.into_iter().map(Into::into).collect();
        self
    }

    /// Whether to add the title, author and other details of the video to
    /// the metadata (`false` by default).
    #[must_use]
    pub fn with_video_info(mut self, video_info: bool) -> Self {
        self.video_info = video_info;
        self
    }

    /// The innertube client the loader identifies as (`ANDROID`,
    /// `20.10.38` by default), for when YouTube stops serving captions to it.
    #[must_use]
    pub fn with_innertube_client(
        mut self,
        name: impl Into<String>,
        version: impl Into<String>,
    ) -> Self {
        self.client_name = name.into();
        self.client_version = version.into();
        self
    }

    /// Returns at most `max` documents (10 000 by default; a video yields
    /// one).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    fn pick<'a>(&self, tracks: &'a [CaptionTrack]) -> Option<&'a CaptionTrack> {
        let matches = |track: &CaptionTrack, language: &str| {
            let code = track.language_code.to_ascii_lowercase();
            let language = language.to_ascii_lowercase();
            code == language || code.starts_with(&format!("{language}-"))
        };
        self.languages.iter().find_map(|language| {
            let mut candidates = tracks.iter().filter(|t| matches(t, language));
            let manual = candidates.clone().find(|t| t.kind.as_deref() != Some("asr"));
            manual.or_else(|| candidates.next())
        })
    }

    /// The path of a caption track on the configured host, in the `json3`
    /// format. Tracks on other hosts are refused.
    fn track_path(&self, track: &CaptionTrack) -> Result<String> {
        let path = if track.base_url.starts_with('/') && !track.base_url.starts_with("//") {
            track.base_url.clone()
        } else if let Some(rest) = track.base_url.strip_prefix(&self.base_url)
            && rest.starts_with('/')
        {
            rest.to_owned()
        } else {
            return Err(Error::Parse("YouTube listed a caption track on another host".into()));
        };
        let base =
            Url::parse("https://youtube.invalid").map_err(|e| Error::Parse(e.to_string()))?;
        let mut url = base
            .join(&path)
            .map_err(|_| Error::Parse("YouTube listed an invalid caption track".into()))?;
        let pairs: Vec<(String, String)> = url
            .query_pairs()
            .filter(|(k, _)| k != "fmt")
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        url.query_pairs_mut().clear().extend_pairs(pairs).append_pair("fmt", "json3");
        Ok(format!("{}?{}", url.path(), url.query().unwrap_or_default()))
    }

    async fn load_transcript(&self) -> Result<Document> {
        let body = json!({
            "context": {"client": {
                "clientName": self.client_name,
                "clientVersion": self.client_version,
                "hl": "en",
            }},
            "videoId": self.video_id,
        });
        let player: PlayerResponse = self.http.post_json("/youtubei/v1/player", &body).await?;
        if let Some(status) = &player.playability_status
            && status.status.as_deref().is_some_and(|s| s != "OK")
        {
            let reason = status.reason.as_deref().unwrap_or("no reason given");
            return Err(Error::InvalidInput(format!(
                "the YouTube video {} is not playable ({}: {reason})",
                self.video_id,
                status.status.as_deref().unwrap_or_default()
            )));
        }
        let tracks = player
            .captions
            .and_then(|c| c.player_captions_tracklist_renderer)
            .map(|list| list.caption_tracks)
            .unwrap_or_default();
        if tracks.is_empty() {
            return Err(Error::InvalidInput(format!(
                "the YouTube video {} has no transcript",
                self.video_id
            )));
        }
        let Some(track) = self.pick(&tracks) else {
            let mut available: Vec<_> = tracks.iter().map(|t| t.language_code.as_str()).collect();
            available.dedup();
            return Err(Error::InvalidInput(format!(
                "the YouTube video {} has no transcript in {:?}; it has {available:?}",
                self.video_id, self.languages
            )));
        };
        let data = self.http.get_bytes(&self.track_path(track)?).await?;
        let text = transcript_text(&data)?;
        let mut document = Document::new(text)
            .with_metadata("source", format!("https://www.youtube.com/watch?v={}", self.video_id))
            .with_metadata("video_id", self.video_id.clone())
            .with_metadata("language", track.language_code.clone())
            .with_metadata("generated", track.kind.as_deref() == Some("asr"));
        if self.video_info
            && let Some(details) = player.video_details
        {
            let number = |v: Option<String>| v.and_then(|v| v.parse::<u64>().ok());
            for (name, value) in [
                ("title", details.title),
                ("author", details.author),
                ("channel_id", details.channel_id),
                ("description", details.short_description),
            ] {
                if let Some(value) = value {
                    document = document.with_metadata(name, value);
                }
            }
            for (name, value) in [
                ("view_count", number(details.view_count)),
                ("length_seconds", number(details.length_seconds)),
            ] {
                if let Some(value) = value {
                    document = document.with_metadata(name, value);
                }
            }
        }
        Ok(document)
    }
}

/// The text of a caption track in the `json3` format, or in one of the XML
/// formats (`<transcript><text>` or `srv3`'s `<timedtext><body><p>`), one
/// caption per line.
pub(crate) fn transcript_text(data: &[u8]) -> Result<String> {
    let start = data.iter().position(|b| !b.is_ascii_whitespace()).unwrap_or(data.len());
    let lines = if data.get(start) == Some(&b'<') { xml_lines(data)? } else { json3_lines(data)? };
    let mut text = String::new();
    for line in lines {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if line.is_empty() {
            continue;
        }
        if text.len() + line.len() + 1 > MAX_TRANSCRIPT_BYTES {
            return Err(Error::LimitExceeded("the transcript is too long".into()));
        }
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&line);
    }
    Ok(text)
}

fn json3_lines(data: &[u8]) -> Result<Vec<String>> {
    let track: Json3 = serde_json::from_slice(data)
        .map_err(|error| Error::Parse(format!("unexpected YouTube caption track: {error}")))?;
    Ok(track
        .events
        .into_iter()
        .map(|event| event.segs.into_iter().map(|s| s.utf8).collect::<String>())
        .collect())
}

/// Captions of the XML formats. The reader does not process DTDs, so
/// entities other than the predefined ones and character references are
/// left as they are. Captions are often escaped twice (`&amp;#39;`), so
/// each line is decoded once more at its end.
fn xml_lines(data: &[u8]) -> Result<Vec<String>> {
    let error =
        |e: &dyn fmt::Display| Error::Parse(format!("unexpected YouTube caption track: {e}"));
    let data = data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data);
    let text = std::str::from_utf8(data).map_err(|e| error(&e))?;
    let mut reader = Reader::from_str(text);
    let mut lines = Vec::new();
    let mut current: Option<String> = None;
    loop {
        match reader.read_event().map_err(|e| error(&e))? {
            Event::Start(tag) if matches!(tag.local_name().into_inner(), "text" | "p") => {
                current = Some(String::new());
            }
            Event::End(tag) if matches!(tag.local_name().into_inner(), "text" | "p") => {
                lines.extend(current.take().map(|line| decode_entities(&line)));
            }
            Event::Text(text) => {
                if let Some(line) = current.as_mut() {
                    line.push_str(&text.xml10_content());
                }
            }
            Event::CData(text) => {
                if let Some(line) = current.as_mut() {
                    line.push_str(&text.xml10_content());
                }
            }
            Event::GeneralRef(reference) => {
                if let Some(line) = current.as_mut() {
                    match reference.resolve_char_ref() {
                        Ok(Some(c)) => line.push(c),
                        _ => match quick_xml::escape::resolve_predefined_entity(&reference) {
                            Some(entity) => line.push_str(entity),
                            None => {
                                line.push('&');
                                line.push_str(&reference);
                                line.push(';');
                            }
                        },
                    }
                }
            }
            Event::Empty(tag) if tag.local_name().into_inner() == "br" => {
                if let Some(line) = current.as_mut() {
                    line.push(' ');
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(lines)
}

/// Decodes the predefined XML entities and character references in `text`,
/// leaving anything else (a lone `&`, unknown entities) as it is.
fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let entity = rest[1..].find(';').filter(|&end| end <= 10).map(|end| &rest[1..=end]);
        let decoded = entity.and_then(|name| match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => {
                let number = name.strip_prefix('#')?;
                let code = match number.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                    None => number.parse().ok()?,
                };
                char::from_u32(code)
            }
        });
        match (entity, decoded) {
            (Some(name), Some(c)) => {
                out.push(c);
                rest = &rest[name.len() + 2..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

#[async_trait]
impl BaseLoader for YoutubeLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        finish(stream::once(self.load_transcript()).boxed(), self.max_documents)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn finds_video_ids() {
        for (input, id) in [
            ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
            ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=1s", "dQw4w9WgXcQ"),
            ("youtube.com/watch?feature=x&v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
            ("https://youtu.be/dQw4w9WgXcQ?si=abc", "dQw4w9WgXcQ"),
            ("https://m.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
            ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
            ("https://music.youtube.com/watch?v=a-b_c-d_e-f", "a-b_c-d_e-f"),
            ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ] {
            assert_eq!(video_id(input).unwrap(), id, "{input}");
        }
        for bad in [
            "",
            "short",
            "../../etc/pa",
            "dQw4w9WgXc/",
            "https://evil.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=../../x/y/z",
            "https://www.youtube.com/channel/dQw4w9WgXcQ",
            "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        ] {
            assert!(video_id(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reads_every_track_format() {
        let json3 = br#"{"events":[{"tStartMs":0,"segs":[{"utf8":"Hello"},{"utf8":" world"}]},
            {"tStartMs":10},{"segs":[{"utf8":"\n"}]},{"segs":[{"utf8":"again"}]}]}"#;
        assert_eq!(transcript_text(json3).unwrap(), "Hello world again");
        let xml = br#"<?xml version="1.0" encoding="utf-8" ?><transcript>
            <text start="0" dur="1">It&amp;#39;s &amp;amp; fine</text>
            <text start="1" dur="1">line two</text></transcript>"#;
        assert_eq!(transcript_text(xml).unwrap(), "It's & fine line two");
        let srv3 = br#"<timedtext format="3"><body><p t="0" d="1"><s>One</s><s> two</s></p>
            <p t="1" d="1">three<br/>four</p></body></timedtext>"#;
        assert_eq!(transcript_text(srv3).unwrap(), "One two three four");
        let doctype =
            br#"<!DOCTYPE t [<!ENTITY x "boom">]><transcript><text>a &x; b</text></transcript>"#;
        let text = transcript_text(doctype).unwrap();
        assert!(!text.contains("boom"), "{text}");
        assert!(transcript_text(b"{not json").is_err());
    }
}
