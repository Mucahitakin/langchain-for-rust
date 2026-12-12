//! The model architectures of spaCy's trained CNN pipelines
//! (`spacy/ml/models/{tok2vec,tagger,parser}.py`), built from a
//! component's `model` block in `config.cfg`.

use langchain_core::Result;
use serde_json::Value;

use super::lexeme::Attr;
use super::msgpack::config_error;
use super::thinc::{Graph, Kind};

fn architecture(config: &Value) -> Result<&str> {
    config
        .get("@architectures")
        .and_then(Value::as_str)
        .ok_or_else(|| config_error("config: model block without @architectures"))
}

fn unsupported(name: &str) -> langchain_core::Error {
    config_error(format!("unsupported spaCy model architecture {name:?}"))
}

fn uint(config: &Value, key: &str) -> Result<usize> {
    config
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| config_error(format!("config: {key:?} must be a non-negative integer")))
}

fn flag(config: &Value, key: &str) -> bool {
    config.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn block<'a>(config: &'a Value, key: &str) -> Result<&'a Value> {
    config.get(key).ok_or_else(|| config_error(format!("config: model block without {key:?}")))
}

/// A `tok2vec` block: `spacy.Tok2Vec.v2`, `spacy.HashEmbedCNN.v2` or
/// `spacy.Tok2VecListener.v1`.
pub(super) fn tok2vec(graph: &mut Graph, config: &Value) -> Result<usize> {
    match architecture(config)? {
        "spacy.Tok2VecListener.v1" => {
            let width = uint(config, "width")?;
            Ok(graph.add("tok2vec-listener", Kind::Listener { width }, vec![]))
        }
        "spacy.Tok2Vec.v2" => {
            let embed = embed(graph, block(config, "embed")?)?;
            let encode = encode(graph, block(config, "encode")?)?;
            Ok(graph.chain(vec![embed, encode]))
        }
        // `build_hash_embed_cnn_tok2vec`
        "spacy.HashEmbedCNN.v2" => {
            let size = uint(config, "embed_size")?;
            let (attrs, rows) = if flag(config, "subword_features") {
                (
                    vec![Attr::Norm, Attr::Prefix, Attr::Suffix, Attr::Shape],
                    vec![size, size / 2, size / 2, size / 2],
                )
            } else {
                (vec![Attr::Norm], vec![size])
            };
            let embed = multi_hash_embed(graph, attrs, &rows, flag(config, "pretrained_vectors"))?;
            let encode = maxout_window_encoder(graph, config)?;
            Ok(graph.chain(vec![embed, encode]))
        }
        other => Err(unsupported(other)),
    }
}

fn embed(graph: &mut Graph, config: &Value) -> Result<usize> {
    match architecture(config)? {
        "spacy.MultiHashEmbed.v2" => {
            let list = |key: &str| {
                block(config, key)?
                    .as_array()
                    .ok_or_else(|| config_error(format!("config: {key:?} must be a list")))
            };
            let attrs = list("attrs")?
                .iter()
                .map(|a| Attr::parse(a.as_str().unwrap_or_default()))
                .collect::<Result<Vec<_>>>()?;
            let rows = list("rows")?
                .iter()
                .map(|r| r.as_u64().and_then(|r| usize::try_from(r).ok()))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| config_error("config: \"rows\" must be a list of integers"))?;
            multi_hash_embed(graph, attrs, &rows, flag(config, "include_static_vectors"))
        }
        other => Err(unsupported(other)),
    }
}

/// `MultiHashEmbed`.
fn multi_hash_embed(
    graph: &mut Graph,
    attrs: Vec<Attr>,
    rows: &[usize],
    include_static_vectors: bool,
) -> Result<usize> {
    if rows.len() != attrs.len() {
        return Err(config_error(format!("Mismatched lengths: {} vs {}", rows.len(), attrs.len())));
    }
    let mut embeddings = Vec::with_capacity(attrs.len());
    // `seed = 7`, incremented before each table.
    for (seed, column) in (8..).zip(0..attrs.len()) {
        // `HashEmbed(width, rows, column=column, seed=seed)`
        let getitem = graph.add("ints-getitem", Kind::IntsGetitem { column }, vec![]);
        let table = graph.add("hashembed", Kind::HashEmbed { seed }, vec![]);
        embeddings.push(graph.chain(vec![getitem, table]));
    }
    let maxout = graph.maxout();
    let max_out = graph.with_array(maxout, 0);
    let extract = graph.add("extract_features", Kind::ExtractFeatures { columns: attrs }, vec![]);
    let ragged = graph.add("list2ragged", Kind::List2Ragged, vec![]);
    let concat = graph.concatenate(embeddings);
    let concat = graph.with_array(concat, 0);
    let to_list = graph.add("ragged2list", Kind::Ragged2List, vec![]);
    if include_static_vectors {
        let features = graph.chain(vec![extract, ragged, concat]);
        let vectors = graph.add("static_vectors", Kind::StaticVectors, vec![]);
        let both = graph.concatenate(vec![features, vectors]);
        Ok(graph.chain(vec![both, max_out, to_list]))
    } else {
        Ok(graph.chain(vec![extract, ragged, concat, max_out, to_list]))
    }
}

fn encode(graph: &mut Graph, config: &Value) -> Result<usize> {
    match architecture(config)? {
        "spacy.MaxoutWindowEncoder.v2" => maxout_window_encoder(graph, config),
        other => Err(unsupported(other)),
    }
}

/// `MaxoutWindowEncoder`.
fn maxout_window_encoder(graph: &mut Graph, config: &Value) -> Result<usize> {
    let (window, depth) = (uint(config, "window_size")?, uint(config, "depth")?);
    let expand = graph.add("expand_window", Kind::ExpandWindow { window }, vec![]);
    let maxout = graph.maxout();
    let cnn = graph.chain(vec![expand, maxout]);
    let layer = graph.residual(cnn);
    let model = graph.clone_layer(layer, depth);
    Ok(graph.with_array(model, window * depth))
}

/// `spacy.Tagger.v2`.
pub(super) fn tagger(graph: &mut Graph, config: &Value) -> Result<usize> {
    match architecture(config)? {
        "spacy.Tagger.v2" => {
            let tok2vec = tok2vec(graph, block(config, "tok2vec")?)?;
            let normalize = flag(config, "normalize");
            let softmax = graph.add("softmax", Kind::Softmax { normalize }, vec![]);
            let output = graph.with_array(softmax, 0);
            Ok(graph.chain(vec![tok2vec, output]))
        }
        other => Err(unsupported(other)),
    }
}

/// `spacy.TransitionBasedParser.v2` with `state_type = "parser"`: the model
/// and whether it has an upper layer.
pub(super) fn parser(graph: &mut Graph, config: &Value) -> Result<(usize, bool)> {
    match architecture(config)? {
        "spacy.TransitionBasedParser.v2" => {
            if config.get("state_type").and_then(Value::as_str) != Some("parser") {
                return Err(config_error(
                    "config: the parser model must have state_type \"parser\"",
                ));
            }
            let tok2vec = tok2vec(graph, block(config, "tok2vec")?)?;
            let to_array = graph.add("list2array", Kind::List2Array, vec![]);
            let linear = graph.add("linear", Kind::Linear, vec![]);
            let tok2vec = graph.chain(vec![tok2vec, to_array, linear]);
            let lower = graph.add("precomputable_affine", Kind::PrecomputableAffine, vec![]);
            let has_upper = flag(config, "use_upper");
            let upper = if has_upper {
                graph.add("linear", Kind::Linear, vec![])
            } else {
                graph.add("noop", Kind::Noop, vec![])
            };
            let model = graph.add("parser_model", Kind::ParserModel, vec![tok2vec, lower, upper]);
            Ok((model, has_upper))
        }
        other => Err(unsupported(other)),
    }
}
