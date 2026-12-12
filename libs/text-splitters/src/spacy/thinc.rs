//! Inference for the thinc layers of spaCy's CNN pipelines: the layer tree
//! (`thinc.model.Model`), its msgpack weights (`Model.from_dict`) and the
//! forward passes, in `f32` as `NumpyOps` computes them.
//!
//! Sums follow numpy (`pairwise_sum` per row, divisions through `float64`)
//! and thinc's kernels (`gather_add`, `seq2col`, `maxout`), so they are
//! bit-for-bit the same. Two steps can differ from Python in the last
//! bits: matrix products (BLIS uses its own accumulation order, which also
//! depends on the CPU; here products are added in index order) and
//! `powf`/`exp`, which numpy may take from its own SIMD routines.

use std::collections::{HashMap, HashSet};

use langchain_core::Result;
use rmpv::Value;

use super::hash::murmur3_x86_128_u64;
use super::lexeme::{Attr, TokenView, Vocab, token_attr};
use super::msgpack::{NdArray, as_str, config_error, decode, get, ndarray_f32};

/// `Floats2d` in C order.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Mat {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) data: Vec<f32>,
}

impl Mat {
    pub(super) fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub(super) fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
}

/// `Ints2d` of `uint64`.
#[derive(Debug, Clone)]
pub(super) struct IMat {
    rows: usize,
    cols: usize,
    data: Vec<u64>,
}

/// The vectors table (`spacy.vectors.Vectors`, `mode="default"`).
#[derive(Debug)]
pub(super) struct Vectors {
    pub(super) data: Mat,
    pub(super) key2row: HashMap<u64, usize>,
    pub(super) attr: Attr,
}

/// What a model call reads: one `Doc`, its vocab and the upstream
/// `tok2vec` output (`Doc.tensor`).
pub(super) struct Context<'a> {
    pub(super) vocab: &'a Vocab,
    pub(super) tokens: &'a [TokenView<'a>],
    pub(super) tensor: Option<&'a Mat>,
    pub(super) vectors: Option<&'a Vectors>,
}

/// The values passed between layers, for a batch of one `Doc`. `List` and
/// `Ragged` hold the one sequence.
enum Val {
    Docs,
    Ints(IMat),
    List(Mat),
    Ragged(Mat),
    Array(Mat),
}

#[derive(Debug, Clone)]
pub(super) enum Kind {
    Chain,
    Concatenate,
    WithArray { pad: usize },
    Residual,
    ExtractFeatures { columns: Vec<Attr> },
    List2Ragged,
    Ragged2List,
    List2Array,
    IntsGetitem { column: usize },
    HashEmbed { seed: u32 },
    Maxout,
    LayerNorm,
    Dropout,
    ExpandWindow { window: usize },
    Linear,
    Softmax { normalize: bool },
    Listener { width: usize },
    StaticVectors,
    Noop,
    PrecomputableAffine,
    ParserModel,
}

#[derive(Debug, Clone)]
struct Node {
    name: String,
    kind: Kind,
    layers: Vec<usize>,
    params: HashMap<String, NdArray>,
}

/// A model: an arena of layers, built bottom-up by the architecture
/// functions and filled by [`Graph::load`].
#[derive(Debug, Clone, Default)]
pub(super) struct Graph {
    nodes: Vec<Node>,
    unseen_classes: Vec<usize>,
}

impl Graph {
    /// `Model(name, ..., layers=layers)`.
    pub(super) fn add(&mut self, name: impl Into<String>, kind: Kind, layers: Vec<usize>) -> usize {
        self.nodes.push(Node { name: name.into(), kind, layers, params: HashMap::new() });
        self.nodes.len() - 1
    }

    fn joined(&self, layers: &[usize], separator: &str) -> String {
        layers.iter().map(|&l| self.nodes[l].name.as_str()).collect::<Vec<_>>().join(separator)
    }

    /// `chain(*layers)`.
    pub(super) fn chain(&mut self, layers: Vec<usize>) -> usize {
        let name = self.joined(&layers, ">>");
        self.add(name, Kind::Chain, layers)
    }

    /// `concatenate(*layers)`.
    pub(super) fn concatenate(&mut self, layers: Vec<usize>) -> usize {
        if let [only] = layers[..] {
            return only;
        }
        let name = self.joined(&layers, "|");
        self.add(name, Kind::Concatenate, layers)
    }

    /// `with_array(layer, pad=pad)`.
    pub(super) fn with_array(&mut self, layer: usize, pad: usize) -> usize {
        let name = format!("with_array({})", self.nodes[layer].name);
        self.add(name, Kind::WithArray { pad }, vec![layer])
    }

    /// `residual(layer)`.
    pub(super) fn residual(&mut self, layer: usize) -> usize {
        let name = format!("residual({})", self.nodes[layer].name);
        self.add(name, Kind::Residual, vec![layer])
    }

    /// `Maxout(nO, nI, nP, normalize=True, dropout=0.0)`.
    pub(super) fn maxout(&mut self) -> usize {
        let maxout = self.add("maxout", Kind::Maxout, vec![]);
        let norm = self.add("layernorm", Kind::LayerNorm, vec![]);
        let normalized = self.chain(vec![maxout, norm]);
        let dropout = self.add("dropout", Kind::Dropout, vec![]);
        self.chain(vec![normalized, dropout])
    }

    /// `Model.copy()`: the layer and everything below it, as new nodes.
    fn copy(&mut self, layer: usize) -> usize {
        let mut node = self.nodes[layer].clone();
        node.layers = node.layers.clone().into_iter().map(|l| self.copy(l)).collect();
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// `clone(orig, n)`.
    pub(super) fn clone_layer(&mut self, orig: usize, n: usize) -> usize {
        match n {
            0 => self.add("noop", Kind::Noop, vec![]),
            1 => orig,
            _ => {
                let mut layers = vec![orig];
                for _ in 1..n {
                    layers.push(self.copy(orig));
                }
                self.chain(layers)
            }
        }
    }

    pub(super) fn layers(&self, id: usize) -> &[usize] {
        &self.nodes[id].layers
    }

    /// Whether a layer reads the vocab's vectors table.
    pub(super) fn uses_static_vectors(&self) -> bool {
        self.nodes.iter().any(|node| matches!(node.kind, Kind::StaticVectors))
    }

    /// The parser model's `unseen_classes` attribute.
    pub(super) fn unseen_classes(&self) -> &[usize] {
        &self.unseen_classes
    }

    /// `Model.walk()`: breadth-first.
    fn walk(&self, root: usize) -> Vec<usize> {
        let mut queue = vec![root];
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut i = 0;
        while i < queue.len() {
            let id = queue[i];
            i += 1;
            if seen.insert(id) {
                out.push(id);
                queue.extend(&self.nodes[id].layers);
            }
        }
        out
    }

    /// `Model.from_bytes(data)` for the model under `root`.
    ///
    /// Python only compares the number of nodes; here their names must
    /// match as well, since a different layer could not be run correctly.
    pub(super) fn load(&mut self, root: usize, data: &[u8]) -> Result<()> {
        let msg = decode(data)?;
        let list = |key: &str| {
            get(&msg, key)
                .and_then(Value::as_array)
                .ok_or_else(|| config_error(format!("model file has no {key:?} list")))
        };
        let (infos, attrs, params) = (list("nodes")?, list("attrs")?, list("params")?);
        let nodes = self.walk(root);
        if infos.len() != nodes.len() || attrs.len() != nodes.len() || params.len() != nodes.len() {
            return Err(config_error("Cannot deserialize model: mismatched structure"));
        }
        for (i, &id) in nodes.iter().enumerate() {
            let name = get(&infos[i], "name").and_then(as_str).unwrap_or_default();
            if name != self.nodes[id].name {
                return Err(config_error(format!(
                    "Cannot deserialize model: mismatched structure (layer {i} is {name:?}, \
                     expected {:?})",
                    self.nodes[id].name
                )));
            }
            self.load_attrs(id, &attrs[i])?;
            if let Some(entries) = params[i].as_map() {
                for (key, value) in entries {
                    if value.is_nil() {
                        continue;
                    }
                    let key = as_str(key).ok_or_else(|| config_error("bad parameter name"))?;
                    let array = ndarray_f32(value)?;
                    self.nodes[id].params.insert(key.to_owned(), array);
                }
            }
        }
        Ok(())
    }

    /// The serialized attributes that inference reads (`deserialize_attr`).
    fn load_attrs(&mut self, id: usize, attrs: &Value) -> Result<()> {
        let attr = |name: &str| -> Result<Option<Value>> {
            match get(attrs, name) {
                Some(Value::Binary(bytes)) => decode(bytes).map(Some),
                _ => Ok(None),
            }
        };
        let uint = |name: &str| -> Result<Option<usize>> {
            Ok(attr(name)?.and_then(|v| v.as_u64()).and_then(|v| usize::try_from(v).ok()))
        };
        match &mut self.nodes[id].kind {
            Kind::HashEmbed { seed } => {
                if let Some(v) = uint("seed")?.and_then(|v| u32::try_from(v).ok()) {
                    *seed = v;
                }
            }
            Kind::WithArray { pad } => {
                if let Some(v) = uint("pad")? {
                    *pad = v;
                }
            }
            Kind::ExpandWindow { window } => {
                if let Some(v) = uint("window_size")? {
                    *window = v;
                }
            }
            Kind::Softmax { normalize } => {
                if let Some(v) = attr("softmax_normalize")?.and_then(|v| v.as_bool()) {
                    *normalize = v;
                }
            }
            Kind::ParserModel => {
                if let Some(Value::Array(classes)) = attr("unseen_classes")? {
                    self.unseen_classes = classes
                        .iter()
                        .filter_map(|c| c.as_u64().and_then(|c| usize::try_from(c).ok()))
                        .collect();
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// `node.get_param(name)`, checked to have `ndim` dimensions.
    pub(super) fn param(&self, id: usize, name: &str, ndim: usize) -> Result<&NdArray> {
        let node = &self.nodes[id];
        let array = node.params.get(name).ok_or_else(|| {
            config_error(format!("Cannot get param '{name}' for model '{}'", node.name))
        })?;
        if array.shape.len() != ndim {
            return Err(config_error(format!(
                "param '{name}' of model '{}' has shape {:?}, expected {ndim} dimensions",
                node.name, array.shape
            )));
        }
        Ok(array)
    }

    fn shape_error(&self, id: usize) -> langchain_core::Error {
        config_error(format!("the weights of layer '{}' do not fit its input", self.nodes[id].name))
    }

    /// Runs the model under `root` on a doc; its output is the one matrix.
    pub(super) fn predict(&self, root: usize, ctx: &Context<'_>) -> Result<Mat> {
        match self.forward(root, &Val::Docs, ctx)? {
            Val::List(m) | Val::Ragged(m) | Val::Array(m) => Ok(m),
            Val::Docs | Val::Ints(_) => Err(self.type_error(root)),
        }
    }

    fn type_error(&self, id: usize) -> langchain_core::Error {
        config_error(format!("layer '{}' got an unexpected input type", self.nodes[id].name))
    }

    fn forward(&self, id: usize, x: &Val, ctx: &Context<'_>) -> Result<Val> {
        let node = &self.nodes[id];
        let floats = || match x {
            Val::Array(m) => Ok(m),
            _ => Err(self.type_error(id)),
        };
        Ok(match &node.kind {
            Kind::Chain => {
                let (first, rest) = node.layers.split_first().ok_or_else(|| self.type_error(id))?;
                let mut y = self.forward(*first, x, ctx)?;
                for &layer in rest {
                    y = self.forward(layer, &y, ctx)?;
                }
                y
            }
            Kind::Concatenate => {
                let mut ragged = false;
                let mut parts = Vec::with_capacity(node.layers.len());
                for &layer in &node.layers {
                    match self.forward(layer, x, ctx)? {
                        Val::Array(m) => parts.push(m),
                        Val::Ragged(m) => {
                            ragged = true;
                            parts.push(m);
                        }
                        _ => return Err(self.type_error(id)),
                    }
                }
                let out = hstack(&parts).ok_or_else(|| self.shape_error(id))?;
                if ragged { Val::Ragged(out) } else { Val::Array(out) }
            }
            Kind::WithArray { pad } => {
                let layer = *node.layers.first().ok_or_else(|| self.type_error(id))?;
                match x {
                    // A ragged array of ids is passed as its data.
                    Val::Ints(_) => match self.forward(layer, x, ctx)? {
                        Val::Array(m) => Val::Ragged(m),
                        _ => return Err(self.type_error(id)),
                    },
                    Val::Ragged(m) => match self.forward(layer, &Val::Array(m.clone()), ctx)? {
                        Val::Array(m) => Val::Ragged(m),
                        _ => return Err(self.type_error(id)),
                    },
                    // `flatten(Xs, pad)`, the layer, `unflatten(.., pad)`.
                    Val::List(m) => {
                        let mut flat = Mat::zeros(m.rows + 2 * pad, m.cols);
                        flat.data[pad * m.cols..(pad + m.rows) * m.cols].copy_from_slice(&m.data);
                        match self.forward(layer, &Val::Array(flat), ctx)? {
                            Val::Array(y) if y.rows == m.rows + 2 * pad => Val::List(Mat {
                                rows: m.rows,
                                cols: y.cols,
                                data: y.data[pad * y.cols..(pad + m.rows) * y.cols].to_vec(),
                            }),
                            _ => return Err(self.type_error(id)),
                        }
                    }
                    _ => return Err(self.type_error(id)),
                }
            }
            Kind::Residual => {
                let layer = *node.layers.first().ok_or_else(|| self.type_error(id))?;
                let input = floats()?;
                let Val::Array(mut y) = self.forward(layer, x, ctx)? else {
                    return Err(self.type_error(id));
                };
                if (y.rows, y.cols) != (input.rows, input.cols) {
                    return Err(self.shape_error(id));
                }
                for (y, x) in y.data.iter_mut().zip(&input.data) {
                    *y += x;
                }
                Val::Array(y)
            }
            Kind::ExtractFeatures { columns } => {
                let mut data = Vec::with_capacity(ctx.tokens.len() * columns.len());
                for &token in ctx.tokens {
                    data.extend(columns.iter().map(|&attr| token_attr(ctx.vocab, token, attr)));
                }
                Val::Ints(IMat { rows: ctx.tokens.len(), cols: columns.len(), data })
            }
            Kind::List2Ragged => match x {
                Val::Ints(m) => Val::Ints(m.clone()),
                Val::List(m) => Val::Ragged(m.clone()),
                _ => return Err(self.type_error(id)),
            },
            Kind::Ragged2List => match x {
                Val::Ragged(m) => Val::List(m.clone()),
                _ => return Err(self.type_error(id)),
            },
            Kind::List2Array => match x {
                Val::List(m) => Val::Array(m.clone()),
                _ => return Err(self.type_error(id)),
            },
            Kind::IntsGetitem { column } => match x {
                Val::Ints(m) if *column < m.cols => Val::Ints(IMat {
                    rows: m.rows,
                    cols: 1,
                    data: m.data.iter().skip(*column).step_by(m.cols).copied().collect(),
                }),
                _ => return Err(self.type_error(id)),
            },
            Kind::HashEmbed { seed } => match x {
                Val::Ints(m) if m.cols == 1 => Val::Array(
                    hash_embed(self.param(id, "E", 2)?, &m.data, *seed)
                        .ok_or_else(|| self.shape_error(id))?,
                ),
                _ => return Err(self.type_error(id)),
            },
            Kind::Maxout => {
                let (w, b) = (self.param(id, "W", 3)?, self.param(id, "b", 2)?);
                let (n_o, n_p) = (w.shape[0], w.shape[1]);
                let y = affine(floats()?, &w.data, &b.data, n_o * n_p)
                    .ok_or_else(|| self.shape_error(id))?;
                Val::Array(maxout(&y, n_o, n_p))
            }
            Kind::LayerNorm => {
                let (g, b) = (self.param(id, "G", 1)?, self.param(id, "b", 1)?);
                let x = floats()?;
                if g.data.len() != x.cols || b.data.len() != x.cols {
                    return Err(self.shape_error(id));
                }
                Val::Array(layer_norm(x, &g.data, &b.data))
            }
            Kind::Dropout => Val::Array(floats()?.clone()),
            Kind::ExpandWindow { window } => Val::Array(seq2col(floats()?, *window)),
            Kind::Linear => Val::Array(self.linear(id, floats()?)?),
            Kind::Softmax { normalize } => {
                let mut y = self.linear(id, floats()?)?;
                if *normalize {
                    softmax(&mut y);
                }
                Val::Array(y)
            }
            Kind::Listener { width } => Val::List(match ctx.tensor {
                Some(m) if !m.data.is_empty() => m.clone(),
                _ => Mat::zeros(ctx.tokens.len(), *width),
            }),
            Kind::StaticVectors => {
                let w = self.param(id, "W", 2)?;
                let vectors = ctx.vectors.ok_or_else(|| {
                    config_error("the model uses static vectors, but its vocab has none")
                })?;
                let mut v = Mat::zeros(ctx.tokens.len(), vectors.data.cols);
                for (i, &token) in ctx.tokens.iter().enumerate() {
                    let key = token_attr(ctx.vocab, token, vectors.attr);
                    if let Some(&row) = vectors.key2row.get(&key) {
                        if row >= vectors.data.rows {
                            return Err(self.shape_error(id));
                        }
                        v.row_mut(i).copy_from_slice(vectors.data.row(row));
                    }
                }
                // Rows of unknown words stay zero (`vectors_data[rows < 0] = 0`).
                Val::Ragged(gemm(&v, &w.data, w.shape[0]).ok_or_else(|| self.shape_error(id))?)
            }
            Kind::Noop | Kind::PrecomputableAffine | Kind::ParserModel => {
                return Err(self.type_error(id));
            }
        })
    }

    /// `Linear`: `X @ W.T + b`.
    pub(super) fn linear(&self, id: usize, x: &Mat) -> Result<Mat> {
        let (w, b) = (self.param(id, "W", 2)?, self.param(id, "b", 1)?);
        affine(x, &w.data, &b.data, w.shape[0]).ok_or_else(|| self.shape_error(id))
    }
}

/// `gemm(x, w, trans2=True)`: `x @ w.T` for a `w` of `m` rows; `None` when
/// the widths differ.
pub(super) fn gemm(x: &Mat, w: &[f32], m: usize) -> Option<Mat> {
    let k = x.cols;
    if w.len() != m * k {
        return None;
    }
    // Column by column, so that the inner loop is a vectorizable `axpy`;
    // each output is still the sum in index order.
    let mut w_t = vec![0.0f32; w.len()];
    for j in 0..m {
        for i in 0..k {
            w_t[i * m + j] = w[j * k + i];
        }
    }
    let mut out = Mat::zeros(x.rows, m);
    if m == 0 || k == 0 {
        return Some(out);
    }
    for i in 0..x.rows {
        let y = out.row_mut(i);
        for (&a, column) in x.row(i).iter().zip(w_t.chunks_exact(m)) {
            for (y, w) in y.iter_mut().zip(column) {
                *y += a * w;
            }
        }
    }
    Some(out)
}

fn affine(x: &Mat, w: &[f32], b: &[f32], m: usize) -> Option<Mat> {
    let mut y = gemm(x, w, m)?;
    if b.len() != m {
        return None;
    }
    for i in 0..y.rows {
        for (y, b) in y.row_mut(i).iter_mut().zip(b) {
            *y += b;
        }
    }
    Some(y)
}

/// `numpy.hstack` of matrices with the same number of rows.
fn hstack(parts: &[Mat]) -> Option<Mat> {
    let rows = parts.first()?.rows;
    if parts.iter().any(|p| p.rows != rows) {
        return None;
    }
    let cols = parts.iter().map(|p| p.cols).sum();
    let mut data = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for part in parts {
            data.extend_from_slice(part.row(i));
        }
    }
    Some(Mat { rows, cols, data })
}

/// `HashEmbed`: the rows `hash(ids, seed) % nV`, added up (`gather_add`).
fn hash_embed(table: &NdArray, ids: &[u64], seed: u32) -> Option<Mat> {
    let (n_v, n_o) = (table.shape[0], table.shape[1]);
    if n_v == 0 {
        return None;
    }
    let mut out = Mat::zeros(ids.len(), n_o);
    for (i, &id) in ids.iter().enumerate() {
        let y = out.row_mut(i);
        for key in murmur3_x86_128_u64(id, seed) {
            let row = key as usize % n_v;
            for (y, e) in y.iter_mut().zip(&table.data[row * n_o..(row + 1) * n_o]) {
                *y += e;
            }
        }
    }
    Some(out)
}

/// `cpu_maxout` without the indices.
fn maxout(x: &Mat, n_o: usize, n_p: usize) -> Mat {
    let data = x
        .data
        .chunks_exact(n_p.max(1))
        .map(|pieces| pieces.iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    Mat { rows: x.rows, cols: n_o, data }
}

/// `seq2col(seq, nW)`: each row with its `nW` neighbours on both sides.
fn seq2col(x: &Mat, window: usize) -> Mat {
    let cols = x.cols * (window * 2 + 1);
    let mut out = Mat::zeros(x.rows, cols);
    for i in 0..x.rows {
        let y = out.row_mut(i);
        for (slot, piece) in y.chunks_exact_mut(x.cols.max(1)).enumerate() {
            if let Some(source) = (i + slot).checked_sub(window).filter(|&s| s < x.rows) {
                piece.copy_from_slice(x.row(source));
            }
        }
    }
    out
}

/// numpy's `FLOAT_pairwise_sum`.
fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |sum, v| sum + v);
    }
    if n <= 128 {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&a[..8]);
        let (blocks, rest) = a[8..].as_chunks::<8>();
        for block in blocks {
            for (r, v) in r.iter_mut().zip(block) {
                *r += v;
            }
        }
        let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return rest.iter().fold(sum, |sum, v| sum + v);
    }
    let half = n / 2 - (n / 2) % 8;
    pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
}

/// `sum / n` as `numpy.mean` divides: `float32` by `intp`, in `float64`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn divide(sum: f32, n: usize) -> f32 {
    (f64::from(sum) / n as f64) as f32
}

/// `layernorm.forward`.
fn layer_norm(x: &Mat, g: &[f32], b: &[f32]) -> Mat {
    let mut out = Mat::zeros(x.rows, x.cols);
    let mut squares = vec![0.0f32; x.cols];
    for i in 0..x.rows {
        let row = x.row(i);
        let mu = divide(pairwise_sum(row), x.cols);
        for (s, v) in squares.iter_mut().zip(row) {
            let d = v - mu;
            *s = d * d;
        }
        let var = divide(pairwise_sum(&squares), x.cols) + 1e-08;
        let scale = var.powf(-0.5);
        for (((y, v), g), b) in out.row_mut(i).iter_mut().zip(row).zip(g).zip(b) {
            *y = (v - mu) * scale * g + b;
        }
    }
    out
}

/// `Ops.softmax` over the last axis.
fn softmax(y: &mut Mat) {
    for i in 0..y.rows {
        let row = y.row_mut(i);
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in row.iter_mut() {
            *v = (*v - max).exp();
        }
        let sum = pairwise_sum(row);
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_splits_like_numpy() {
        // 0.1f32 summed 1000 times: numpy's float32 sum is 100.0 exactly
        // to within one ulp, a plain loop drifts to 99.999.
        let sum = pairwise_sum(&[0.1f32; 1000]);
        assert!((sum - 100.0).abs() < 2e-5, "{sum}");
    }

    #[test]
    fn window_pads_with_zeros() {
        let x = Mat { rows: 2, cols: 1, data: vec![1.0, 2.0] };
        assert_eq!(seq2col(&x, 1).data, [0.0, 1.0, 2.0, 1.0, 2.0, 0.0]);
    }
}
