//! Mermaid drawings as PNG images, LangChain's `draw_mermaid_png`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use langchain_core::{Error, Result};
use serde_json::Value;

use super::mermaid::{CurveStyle, NodeStyles};

/// How a Mermaid drawing is rendered, Python's `MermaidDrawMethod`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MermaidDrawMethod {
    /// Python's Pyppeteer method, a headless browser. Rust has no Pyppeteer:
    /// rendering fails with Python's message for a missing Pyppeteer.
    Pyppeteer,
    /// The Mermaid.INK API, Python's default.
    #[default]
    Api,
}

impl MermaidDrawMethod {
    /// Python's `MermaidDrawMethod.value`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pyppeteer => "pyppeteer",
            Self::Api => "api",
        }
    }
}

/// Arguments of [`DrawableGraph::draw_mermaid_png`](super::DrawableGraph::draw_mermaid_png),
/// with Python's defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct MermaidPngOptions {
    /// The curve of the edges.
    pub curve_style: CurveStyle,
    /// The node styles; `None` for [`NodeStyles::default`].
    pub node_colors: Option<NodeStyles>,
    /// Edge labels are broken after this many words.
    pub wrap_label_n_words: usize,
    /// Where to save the image as well, if anywhere.
    pub output_file_path: Option<PathBuf>,
    /// How to render.
    pub draw_method: MermaidDrawMethod,
    /// The background: a CSS color name or `#rgb`/`#rrggbb`; `None` sends
    /// Python's `None`.
    pub background_color: Option<String>,
    /// Padding around the image (Pyppeteer only).
    pub padding: u32,
    /// Retries after a server error or a failed request (API only).
    pub max_retries: u32,
    /// Seconds before the first retry, doubled for each further one, with
    /// jitter (API only).
    pub retry_delay: f64,
    /// Mermaid frontmatter config, see
    /// [`MermaidOptions::frontmatter_config`](super::MermaidOptions::frontmatter_config).
    pub frontmatter_config: Option<Value>,
    /// The server of the API; `None` for `https://mermaid.ink`.
    pub base_url: Option<String>,
    /// Proxies by scheme (`http`, `https`, or `all`), as Python's
    /// `proxies` of `requests`.
    pub proxies: Option<BTreeMap<String, String>>,
}

impl Default for MermaidPngOptions {
    fn default() -> Self {
        Self {
            curve_style: CurveStyle::Linear,
            node_colors: None,
            wrap_label_n_words: 9,
            output_file_path: None,
            draw_method: MermaidDrawMethod::Api,
            background_color: Some("white".into()),
            padding: 10,
            max_retries: 1,
            retry_delay: 1.0,
            frontmatter_config: None,
            base_url: None,
            proxies: None,
        }
    }
}

/// Python's `draw_mermaid_png`.
pub(crate) async fn draw_mermaid_png(syntax: &str, options: &MermaidPngOptions) -> Result<Vec<u8>> {
    match options.draw_method {
        MermaidDrawMethod::Pyppeteer => Err(Error::Config(
            "Install Pyppeteer to use the Pyppeteer method: `pip install pyppeteer`.".into(),
        )),
        MermaidDrawMethod::Api => render_using_api(syntax, options).await,
    }
}

/// The URL Python's `_render_mermaid_using_api` requests.
pub fn mermaid_ink_url(
    syntax: &str,
    background_color: Option<&str>,
    base_url: Option<&str>,
) -> String {
    let base_url = base_url.unwrap_or("https://mermaid.ink");
    let encoded = base64(syntax.as_bytes());
    let background = match background_color {
        Some(color) if is_hex_color(color) => color.to_owned(),
        Some(color) => format!("!{color}"),
        None => "None".to_owned(),
    };
    format!("{base_url}/img/{encoded}?type=png&bgColor={}", quote(&background))
}

const ERROR_SUFFIX: &str = "To resolve this issue:\n1. Check your internet connection and try \
                            again\n2. Try with higher retry settings: \
                            `draw_mermaid_png(..., max_retries=5, retry_delay=2.0)`\n3. Use the \
                            Pyppeteer rendering method which will render your graph locally in a \
                            browser: `draw_mermaid_png(..., \
                            draw_method=MermaidDrawMethod.PYPPETEER)`";

/// Python's `_render_mermaid_using_api`.
async fn render_using_api(syntax: &str, options: &MermaidPngOptions) -> Result<Vec<u8>> {
    let base_url = options.base_url.as_deref().unwrap_or("https://mermaid.ink");
    let url = mermaid_ink_url(syntax, options.background_color.as_deref(), Some(base_url));
    let mut builder = reqwest::Client::builder().timeout(Duration::from_secs(10));
    for (scheme, proxy) in options.proxies.iter().flatten() {
        let proxy = match scheme.as_str() {
            "http" => reqwest::Proxy::http(proxy),
            "https" => reqwest::Proxy::https(proxy),
            _ => reqwest::Proxy::all(proxy),
        }
        .map_err(|e| Error::Value(format!("invalid proxy `{proxy}`: {e}")))?;
        builder = builder.proxy(proxy);
    }
    let client = builder.build().map_err(|e| Error::Config(e.to_string()))?;
    let max_retries = options.max_retries;
    for attempt in 0..=max_retries {
        match client.get(&url).send().await {
            Ok(response) => {
                let status = response.status().as_u16();
                if status == 200 {
                    match response.bytes().await {
                        Ok(bytes) => {
                            let bytes = bytes.to_vec();
                            if let Some(path) = &options.output_file_path {
                                std::fs::write(path, &bytes).map_err(|error| {
                                    Error::InvalidInput(format!(
                                        "cannot write {}: {error}",
                                        path.display()
                                    ))
                                })?;
                            }
                            return Ok(bytes);
                        }
                        Err(error) if attempt < max_retries => {
                            let _ = error;
                            backoff(options.retry_delay, attempt).await;
                            continue;
                        }
                        Err(_) => return Err(after_retries(base_url, max_retries)),
                    }
                }
                if status >= 500 && attempt < max_retries {
                    backoff(options.retry_delay, attempt).await;
                    continue;
                }
                return Err(Error::Value(format!(
                    "Failed to reach {base_url} API while trying to render your graph. Status \
                     code: {status}.\n\n{ERROR_SUFFIX}"
                )));
            }
            Err(_) if attempt < max_retries => backoff(options.retry_delay, attempt).await,
            Err(_) => return Err(after_retries(base_url, max_retries)),
        }
    }
    Err(after_retries(base_url, max_retries))
}

fn after_retries(base_url: &str, max_retries: u32) -> Error {
    Error::Value(format!(
        "Failed to reach {base_url} API while trying to render your graph after {max_retries} \
         retries. {ERROR_SUFFIX}"
    ))
}

/// Exponential backoff with jitter, as Python sleeps between attempts.
async fn backoff(retry_delay: f64, attempt: u32) {
    let factor = 2f64.powi(i32::try_from(attempt).unwrap_or(i32::MAX));
    let seconds = retry_delay * factor * (0.5 + 0.5 * fastrand::f64());
    if seconds.is_finite() && seconds > 0.0 {
        tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
    }
}

/// Python's `re.match(r"^#(?:[0-9a-fA-F]{3}){1,2}$", color)`; `$` also
/// matches before a final newline.
fn is_hex_color(color: &str) -> bool {
    let color = color.strip_suffix('\n').unwrap_or(color);
    color
        .strip_prefix('#')
        .is_some_and(|hex| matches!(hex.len(), 3 | 6) && hex.chars().all(|c| c.is_ascii_hexdigit()))
}

/// Python's `urllib.parse.quote(text, safe="")`.
fn quote(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Python's `base64.b64encode(...).decode("ascii")`.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], chunk.get(1).copied().unwrap_or(0), chunk.get(2).copied().unwrap_or(0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        let symbols = [(n >> 18) & 63, (n >> 12) & 63, (n >> 6) & 63, n & 63];
        for (index, symbol) in symbols.into_iter().enumerate() {
            if index <= chunk.len() {
                out.push(char::from(ALPHABET[symbol as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_like_python() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64("graph TD;\n\tä".as_bytes()), "Z3JhcGggVEQ7CgnDpA==");
        assert_eq!(quote("!white"), "%21white");
        assert_eq!(quote("#fff"), "%23fff");
        assert!(is_hex_color("#ffF") && is_hex_color("#a0b1c2") && is_hex_color("#fff\n"));
        assert!(!is_hex_color("#ffff") && !is_hex_color("white"));
        assert_eq!(
            mermaid_ink_url("graph TD;", Some("white"), None),
            "https://mermaid.ink/img/Z3JhcGggVEQ7?type=png&bgColor=%21white"
        );
        assert_eq!(
            mermaid_ink_url("graph TD;", None, Some("http://x")),
            "http://x/img/Z3JhcGggVEQ7?type=png&bgColor=None"
        );
    }
}
