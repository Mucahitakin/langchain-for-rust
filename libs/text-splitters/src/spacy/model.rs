//! Loading a trained English pipeline (`spacy.util.load_model`,
//! `Language.from_config`, `Language.from_disk`) and running its `tok2vec`,
//! `tagger`, `parser`, `senter` and `sentencizer` components.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use langchain_core::Result;
use rmpv::Value as MsgPack;
use serde_json::Value;

use super::arch;
use super::config;
use super::lexeme::{Attr, TokenView, Vocab};
use super::msgpack::{self, as_str, config_error, read_npy_f32};
use super::parser::{ArcEager, Parser};
use super::thinc::{Context, Graph, Mat, Vectors};
use super::tokenizer::{SpecialToken, Token, Tokenizer, TokenizerData};

/// `spacy.attrs.ORTH` and `NORM`, the keys of serialized special cases.
const ORTH: u64 = 65;
const NORM: u64 = 67;

/// Components that neither set `Token.tag` from their own model nor
/// sentence boundaries. They are not ported, so they are not run.
const IGNORED_FACTORIES: &[&str] = &[
    "attribute_ruler",
    "lemmatizer",
    "trainable_lemmatizer",
    "morphologizer",
    "ner",
    "entity_ruler",
    "entity_linker",
    "span_ruler",
    "span_finder",
    "spancat",
    "spancat_singlelabel",
    "textcat",
    "textcat_multilabel",
    "doc_cleaner",
];

#[derive(Debug)]
enum Pipe {
    Tok2Vec { graph: Graph, model: usize },
    Tagger { graph: Graph, model: usize, labels: Vec<String>, overwrite: bool },
    Senter { graph: Graph, model: usize, overwrite: bool },
    Parser(Box<Parser>),
    Sentencizer { punct_chars: Vec<String>, overwrite: bool },
}

/// A loaded pipeline directory, without its tokenizer.
#[derive(Debug)]
pub(super) struct Model {
    vocab: Vocab,
    vectors: Option<Vectors>,
    pipes: Vec<Pipe>,
}

/// What the components set on a doc.
#[derive(Debug, Default)]
pub(super) struct Annotations {
    pub(super) tags: Option<Vec<String>>,
    pub(super) sent_starts: Option<Vec<bool>>,
    pub(super) heads: Option<Vec<usize>>,
    pub(super) deps: Option<Vec<String>>,
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| config_error(format!("cannot read {}: {e}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|e| config_error(format!("invalid JSON in {}: {e}", path.display())))
}

/// `load_meta`: `E053` / `E054`.
fn load_meta(dir: &Path) -> Result<Value> {
    let path = dir.join("meta.json");
    if !path.is_file() {
        return Err(config_error(format!(
            "[E053] Could not read meta.json from {}",
            dir.display()
        )));
    }
    let meta = read_json(&path)?;
    for setting in ["lang", "name", "version"] {
        if meta.get(setting).and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err(config_error(format!(
                "[E054] No valid '{setting}' setting found in model meta.json."
            )));
        }
    }
    Ok(meta)
}

/// The `{lang}_{name}-{version}` folder of an installed package.
pub(super) fn package_data(package: &Path) -> Result<Option<PathBuf>> {
    if !package.join("meta.json").is_file() {
        return Ok(None);
    }
    let meta = load_meta(package)?;
    let field = |key: &str| meta.get(key).and_then(Value::as_str).unwrap_or_default();
    let data = format!("{}_{}-{}", field("lang"), field("name"), field("version"));
    Ok(Some(package.join(data)))
}

/// The directory of the model `name`: an installed package (its
/// `{lang}_{name}-{version}` folder), else a path to a data directory.
pub(super) fn find(name: &str) -> Result<Option<PathBuf>> {
    let is_module =
        !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'));
    if is_module {
        for dir in package_dirs() {
            if let Some(data) = package_data(&dir.join(name))? {
                return Ok(Some(data));
            }
        }
    }
    let path = Path::new(name);
    Ok((!name.is_empty() && path.exists()).then(|| path.to_path_buf()))
}

/// Where installed model packages are looked up, in order: the folders of
/// `LANGCHAIN_SPACY_MODELS` (a path list), then what Python would have on
/// `sys.path`: `PYTHONPATH`, the site-packages of the active virtual or
/// conda environment and of the `python` on `PATH`, the user
/// site-packages; and last the folder models are installed to when
/// `LANGCHAIN_SPACY_MODELS` is not set.
fn package_dirs() -> Vec<PathBuf> {
    let list = |name: &str| -> Vec<PathBuf> {
        std::env::var_os(name)
            .map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect())
            .unwrap_or_default()
    };
    let mut dirs = list("LANGCHAIN_SPACY_MODELS");
    dirs.extend(list("PYTHONPATH"));
    for name in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(prefix) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            dirs.extend(site_packages(Path::new(&prefix)));
        }
    }
    for dir in list("PATH") {
        if ["python.exe", "python3", "python"].iter().any(|exe| dir.join(exe).is_file()) {
            dirs.extend(site_packages(&dir));
            if let Some(prefix) = dir.parent() {
                dirs.extend(site_packages(prefix));
            }
        }
    }
    if cfg!(windows) {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            for version in subdirs(&Path::new(&appdata).join("Python"), "Python3") {
                dirs.push(version.join("site-packages"));
            }
        }
    } else if let Some(home) = std::env::var_os("HOME") {
        dirs.extend(site_packages(&Path::new(&home).join(".local")));
    }
    dirs.extend(default_models_dir());
    dirs
}

/// The site-packages folders of a Python prefix.
fn site_packages(prefix: &Path) -> Vec<PathBuf> {
    if cfg!(windows) {
        return vec![prefix.join("Lib").join("site-packages")];
    }
    ["lib", "lib64"]
        .iter()
        .flat_map(|lib| subdirs(&prefix.join(lib), "python3"))
        .flat_map(|dir| [dir.join("site-packages"), dir.join("dist-packages")])
        .collect()
}

/// The folders in `dir` whose name starts with `prefix`, last name first.
fn subdirs(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(prefix))
        .map(|e| e.path())
        .collect();
    out.sort();
    out.reverse();
    out
}

fn default_models_dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map(PathBuf::from).or_else(
            || std::env::var_os("HOME").map(|h| Path::new(&h).join(".local").join("share")),
        )
    };
    base.map(|b| b.join("langchain-rust").join("spacy-models"))
}

/// The folder to install model packages into: the first entry of
/// `LANGCHAIN_SPACY_MODELS`, else the per-user data folder
/// (`langchain-rust/spacy-models` under `%LOCALAPPDATA%`,
/// `$XDG_DATA_HOME` or `~/.local/share`). Both are searched by
/// [`SpacyPipeline::load`](super::SpacyPipeline::load).
pub fn spacy_models_dir() -> Option<PathBuf> {
    std::env::var_os("LANGCHAIN_SPACY_MODELS")
        .and_then(|v| std::env::split_paths(&v).find(|p| !p.as_os_str().is_empty()))
        .or_else(default_models_dir)
}

/// `load_model_from_path(dir, exclude=exclude)`.
pub(super) fn load(dir: &Path, exclude: &[&str]) -> Result<(Tokenizer, Model)> {
    if !dir.exists() {
        return Err(config_error(format!("[E052] Can't find model directory: {}", dir.display())));
    }
    load_meta(dir)?;
    let config_path = dir.join("config.cfg");
    let config_text = std::fs::read_to_string(&config_path).map_err(|_| {
        config_error(format!("[E053] Could not read config file from {}", config_path.display()))
    })?;
    let config = config::parse(&config_text)?;
    let nlp = |key: &str| config.get("nlp").and_then(|nlp| nlp.get(key));
    let lang = nlp("lang").and_then(Value::as_str).unwrap_or_default();
    if lang != "en" {
        return Err(config_error(format!("unsupported spaCy pipeline language {lang:?}")));
    }
    if let Some(name) = nlp("tokenizer").and_then(|t| t.get("@tokenizers"))
        && name.as_str() != Some("spacy.Tokenizer.v1")
    {
        return Err(config_error(format!("unsupported spaCy tokenizer {name}")));
    }
    let names = |key: &str| -> Vec<&str> {
        nlp(key)
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default()
    };
    let disabled = names("disabled");
    let mut pipes = Vec::new();
    for name in names("pipeline") {
        let component = config.get("components").and_then(|c| c.get(name)).ok_or_else(|| {
            config_error(format!("config: no [components.{name}] block for '{name}'"))
        })?;
        if exclude.contains(&name) || disabled.contains(&name) {
            continue;
        }
        pipes.extend(load_pipe(&dir.join(name), name, component)?);
    }
    let vocab_dir = dir.join("vocab");
    let needs_vectors = pipes.iter().any(|pipe| match pipe {
        Pipe::Tok2Vec { graph, .. } | Pipe::Tagger { graph, .. } | Pipe::Senter { graph, .. } => {
            graph.uses_static_vectors()
        }
        Pipe::Parser(parser) => parser.graph.uses_static_vectors(),
        Pipe::Sentencizer { .. } => false,
    });
    let model = Model {
        vocab: load_vocab(&vocab_dir)?,
        vectors: if needs_vectors { Some(load_vectors(&vocab_dir)?) } else { None },
        pipes,
    };
    let tokenizer = Tokenizer::from_data(load_tokenizer(&dir.join("tokenizer"))?)?;
    Ok((tokenizer, model))
}

/// A component's model bytes, loaded into `graph`.
fn load_weights(graph: &mut Graph, model: usize, dir: &Path) -> Result<()> {
    let path = dir.join("model");
    let data = std::fs::read(&path)
        .map_err(|e| config_error(format!("cannot read {}: {e}", path.display())))?;
    graph.load(model, &data)
}

fn load_pipe(dir: &Path, name: &str, component: &Value) -> Result<Option<Pipe>> {
    let factory = component
        .get("factory")
        .and_then(Value::as_str)
        .ok_or_else(|| config_error(format!("config: component '{name}' has no \"factory\"")))?;
    if IGNORED_FACTORIES.contains(&factory) {
        tracing::debug!("spaCy component '{name}' ({factory}) is not run");
        return Ok(None);
    }
    let model_config = || {
        component
            .get("model")
            .ok_or_else(|| config_error(format!("config: component '{name}' without a model")))
    };
    // `deserialize_config`: no file is an empty config.
    let cfg = || -> Result<Value> {
        let path = dir.join("cfg");
        if path.exists() { read_json(&path) } else { Ok(Value::Null) }
    };
    let overwrite = |cfg: &Value| {
        cfg.get("overwrite")
            .or_else(|| component.get("overwrite"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    let strings = |cfg: &Value, key: &str| -> Option<Vec<String>> {
        let items = cfg.get(key)?.as_array()?;
        Some(items.iter().filter_map(Value::as_str).map(str::to_owned).collect())
    };
    let mut graph = Graph::default();
    Ok(Some(match factory {
        "tok2vec" => {
            let model = arch::tok2vec(&mut graph, model_config()?)?;
            load_weights(&mut graph, model, dir)?;
            Pipe::Tok2Vec { graph, model }
        }
        "tagger" => {
            let model = arch::tagger(&mut graph, model_config()?)?;
            let cfg = cfg()?;
            load_weights(&mut graph, model, dir)?;
            let labels = strings(&cfg, "labels").unwrap_or_default();
            Pipe::Tagger { graph, model, labels, overwrite: overwrite(&cfg) }
        }
        "senter" => {
            let model = arch::tagger(&mut graph, model_config()?)?;
            let cfg = cfg()?;
            load_weights(&mut graph, model, dir)?;
            Pipe::Senter { graph, model, overwrite: overwrite(&cfg) }
        }
        "parser" => {
            let (model, has_upper) = arch::parser(&mut graph, model_config()?)?;
            let cfg = read_json(&dir.join("cfg"))?;
            if cfg.get("beam_width").and_then(Value::as_u64).unwrap_or(1) != 1 {
                return Err(config_error("the parser's beam search is not supported"));
            }
            if cfg.get("learn_tokens").and_then(Value::as_bool) == Some(true) {
                return Err(config_error("the parser's learn_tokens is not supported"));
            }
            let moves = msgpack::read(&dir.join("moves"))?;
            let labels = msgpack::get(&moves, "moves")
                .and_then(as_str)
                .and_then(|json| serde_json::from_str(json).ok())
                .ok_or_else(|| config_error("the parser's moves file has no \"moves\" JSON"))?;
            let moves = ArcEager::from_labels(&labels)?;
            load_weights(&mut graph, model, dir)?;
            Pipe::Parser(Box::new(Parser { graph, model, has_upper, moves }))
        }
        "sentencizer" => {
            let cfg = read_json(&dir.with_extension("json"))?;
            let punct_chars = strings(&cfg, "punct_chars").unwrap_or_else(|| {
                super::SENTENCIZER_DEFAULT_PUNCT_CHARS.iter().map(|s| (*s).to_owned()).collect()
            });
            Pipe::Sentencizer { punct_chars, overwrite: overwrite(&cfg) }
        }
        other => {
            return Err(config_error(format!(
                "unsupported spaCy component '{name}' (factory \"{other}\")"
            )));
        }
    }))
}

/// `Vocab.from_disk`, as far as the lexeme attributes need it: the
/// `lexeme_norm` table of `lookups.bin`.
fn load_vocab(dir: &Path) -> Result<Vocab> {
    let path = dir.join("lookups.bin");
    if !path.exists() {
        return Ok(Vocab::default());
    }
    let tables = msgpack::read(&path)?;
    let lexeme_norm = msgpack::get(&tables, "lexeme_norm")
        .and_then(MsgPack::as_map)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|(key, norm)| Some((key.as_u64()?, as_str(norm)?.to_owned())))
                .collect()
        })
        .unwrap_or_default();
    Ok(Vocab { lexeme_norm })
}

/// `Vectors.from_disk` for `mode = "default"`.
fn load_vectors(dir: &Path) -> Result<Vectors> {
    let cfg_path = dir.join("vectors.cfg");
    if cfg_path.exists() {
        let cfg = read_json(&cfg_path)?;
        let mode = cfg.get("mode").and_then(Value::as_str).unwrap_or("default");
        if mode != "default" {
            return Err(config_error(format!("unsupported vectors mode {mode:?}")));
        }
    }
    let array = read_npy_f32(&dir.join("vectors"))?;
    let [rows, cols] = array.shape[..] else {
        return Err(config_error("the vectors table must have two dimensions"));
    };
    let key2row: HashMap<u64, usize> = msgpack::read(&dir.join("key2row"))?
        .as_map()
        .ok_or_else(|| config_error("the vectors' key2row must be a map"))?
        .iter()
        .filter_map(|(key, row)| Some((key.as_u64()?, usize::try_from(row.as_u64()?).ok()?)))
        .collect();
    Ok(Vectors { data: Mat { rows, cols, data: array.data }, key2row, attr: Attr::Orth })
}

/// `Tokenizer.from_disk`.
fn load_tokenizer(path: &Path) -> Result<TokenizerData> {
    let msg = msgpack::read(path)?;
    let pattern = |key: &str| msgpack::get(&msg, key).and_then(as_str).map(str::to_owned);
    let mut data = TokenizerData {
        prefix_search: pattern("prefix_search"),
        suffix_search: pattern("suffix_search"),
        infix_finditer: pattern("infix_finditer"),
        token_match: pattern("token_match"),
        url_match: pattern("url_match"),
        faster_heuristics: msgpack::get(&msg, "faster_heuristics")
            .and_then(MsgPack::as_bool)
            .unwrap_or(true),
        ..TokenizerData::default()
    };
    let bad = || config_error("invalid special cases in the tokenizer file");
    for (chunk, tokens) in
        msgpack::get(&msg, "exceptions").and_then(MsgPack::as_map).into_iter().flatten()
    {
        let chunk = as_str(chunk).ok_or_else(bad)?;
        let mut substrings = Vec::new();
        for token in tokens.as_array().ok_or_else(bad)? {
            let attr = |id: u64, name: &str| {
                token.as_map()?.iter().find_map(|(key, value)| {
                    let is_key = key.as_u64() == Some(id) || as_str(key) == Some(name);
                    if is_key { as_str(value) } else { None }
                })
            };
            substrings.push(SpecialToken {
                orth: attr(ORTH, "ORTH").ok_or_else(bad)?.to_owned(),
                norm: attr(NORM, "NORM").map(str::to_owned),
            });
        }
        if substrings.iter().map(|t| t.orth.as_str()).collect::<String>() != chunk {
            return Err(bad());
        }
        data.exceptions.insert(chunk.to_owned(), substrings);
    }
    Ok(data)
}

/// `scores.argmax(axis=1)`.
fn argmax(scores: &Mat) -> Vec<usize> {
    (0..scores.rows)
        .map(|i| {
            let row = scores.row(i);
            (1..row.len()).fold(0, |best, j| if row[j] > row[best] { j } else { best })
        })
        .collect()
}

impl Model {
    /// `Language.__call__` after the tokenizer.
    pub(super) fn run(&self, tokens: &[Token]) -> Result<Annotations> {
        let views: Vec<TokenView<'_>> = tokens
            .iter()
            .map(|t| TokenView { text: &t.text, norm: t.norm.as_deref(), spacy: t.spacy })
            .collect();
        let mut out = Annotations::default();
        let mut tensor: Option<Mat> = None;
        let mut sent_starts = vec![0i8; tokens.len()];
        for pipe in &self.pipes {
            if tokens.is_empty() {
                // Nothing to predict, but `Token.tag_` and the heads exist.
                match pipe {
                    Pipe::Tagger { .. } => out.tags = Some(Vec::new()),
                    Pipe::Parser(_) => {
                        (out.heads, out.deps) = (Some(Vec::new()), Some(Vec::new()));
                    }
                    _ => {}
                }
                continue;
            }
            let ctx = Context {
                vocab: &self.vocab,
                tokens: &views,
                tensor: tensor.as_ref(),
                vectors: self.vectors.as_ref(),
            };
            match pipe {
                Pipe::Tok2Vec { graph, model } => tensor = Some(graph.predict(*model, &ctx)?),
                Pipe::Tagger { graph, model, labels, overwrite } => {
                    let guesses = argmax(&graph.predict(*model, &ctx)?)
                        .into_iter()
                        .map(|tag| {
                            labels.get(tag).cloned().ok_or_else(|| {
                                config_error("the tagger predicted a tag it has no label for")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if out.tags.is_none() || *overwrite {
                        out.tags = Some(guesses);
                    }
                }
                Pipe::Senter { graph, model, overwrite } => {
                    let guesses = argmax(&graph.predict(*model, &ctx)?);
                    let guesses = guesses.into_iter().map(|tag| tag == 1);
                    set_sent_starts(&mut sent_starts, guesses, *overwrite);
                }
                Pipe::Parser(parser) => {
                    let parse = parser.parse(&ctx, &sent_starts)?;
                    set_sent_starts(&mut sent_starts, parse.sent_starts.into_iter(), true);
                    out.heads = Some(parse.heads);
                    out.deps = Some(parse.deps);
                }
                Pipe::Sentencizer { punct_chars, overwrite } => {
                    let guesses = super::predict(tokens, punct_chars).into_iter();
                    set_sent_starts(&mut sent_starts, guesses, *overwrite);
                }
            }
        }
        // `has_annotation("SENT_START")`
        if sent_starts.iter().skip(1).any(|&s| s != 0) {
            out.sent_starts = Some(sent_starts.into_iter().map(|s| s == 1).collect());
        }
        Ok(out)
    }
}

fn set_sent_starts(doc: &mut [i8], guesses: impl Iterator<Item = bool>, overwrite: bool) {
    for (value, guess) in doc.iter_mut().zip(guesses) {
        if *value == 0 || overwrite {
            *value = if guess { 1 } else { -1 };
        }
    }
}
