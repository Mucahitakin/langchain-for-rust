//! The greedy transition-based dependency parser (`DependencyParser` with
//! `beam_width = 1`): the `ArcEager` transition system over `StateC`
//! (`spacy/pipeline/_parser_internals`), the step model
//! (`spacy/ml/parser_model.pyx`), `nonproj.deprojectivize` and
//! `set_children_from_heads`, which sets the sentence starts.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};

use langchain_core::Result;
use serde_json::Value;

use super::lexeme::{TokenView, py_isspace};
use super::msgpack::config_error;
use super::thinc::{Context, Graph, Mat, gemm};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Move {
    Shift,
    Reduce,
    Left,
    Right,
    Break,
}

impl Move {
    fn from_id(id: i64) -> Result<Self> {
        Ok(match id {
            0 => Self::Shift,
            1 => Self::Reduce,
            2 => Self::Left,
            3 => Self::Right,
            4 => Self::Break,
            _ => {
                return Err(config_error(format!(
                    "[E019] Can't create transition with unknown action ID: {id}. Action IDs are \
                     enumerated in spacy/syntax/arc_eager.pyx."
                )));
            }
        })
    }
}

#[derive(Debug, Clone)]
struct Transition {
    action: Move,
    label: String,
}

/// The actions of the model's classes (`TransitionSystem.initialize_actions`).
#[derive(Debug)]
pub(super) struct ArcEager {
    moves: Vec<Transition>,
}

impl ArcEager {
    /// From the `moves` JSON: `{"action": {"label": frequency}}`.
    pub(super) fn from_labels(labels: &Value) -> Result<Self> {
        let bad = || config_error("the parser's moves are not {action: {label: frequency}}");
        let mut actions: Vec<(&String, &Value)> =
            labels.as_object().ok_or_else(bad)?.iter().collect();
        // `sorted(labels_by_action.items())`: the JSON keys are strings.
        actions.sort_by_key(|(action, _)| *action);
        let mut system = Self { moves: Vec::new() };
        let mut added: Vec<(i64, &str)> = Vec::new();
        let mut added_actions: HashMap<&str, Vec<Move>> = HashMap::new();
        for (action, freqs) in actions {
            let action = Move::from_id(action.parse().map_err(|_| bad())?)?;
            let mut sorted: Vec<(i64, &str)> = freqs
                .as_object()
                .ok_or_else(bad)?
                .iter()
                .map(|(label, freq)| freq.as_i64().map(|f| (f, label.as_str())))
                .collect::<Option<_>>()
                .ok_or_else(bad)?;
            sorted.sort_by_key(|&pair| Reverse(pair));
            for (freq, label) in sorted {
                if freq < 0 {
                    added.push((freq, label));
                    added_actions.entry(label).or_default().push(action);
                } else {
                    system.add_action(action, label);
                }
            }
        }
        added.sort_by_key(|&pair| Reverse(pair));
        for (_, label) in added {
            for &action in added_actions.get(label).into_iter().flatten() {
                system.add_action(action, label);
            }
        }
        Ok(system)
    }

    fn add_action(&mut self, action: Move, label: &str) {
        if !self.moves.iter().any(|m| m.action == action && m.label == label) {
            self.moves.push(Transition { action, label: label.to_owned() });
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Arc {
    head: usize,
    child: usize,
    label: usize,
}

/// `StateC`, for one doc (`offset = 0`).
struct State<'a> {
    heads: Vec<Option<usize>>,
    stack: Vec<usize>,
    rebuffer: Vec<usize>,
    left_arcs: HashMap<usize, Vec<Arc>>,
    right_arcs: HashMap<usize, Vec<Arc>>,
    unshiftable: Vec<bool>,
    sent_starts: BTreeSet<usize>,
    /// `TokenC.sent_start` of the doc before parsing.
    preset: &'a [i8],
    b_i: usize,
}

impl<'a> State<'a> {
    fn new(preset: &'a [i8]) -> Self {
        Self {
            heads: vec![None; preset.len()],
            stack: Vec::new(),
            rebuffer: Vec::new(),
            left_arcs: HashMap::new(),
            right_arcs: HashMap::new(),
            unshiftable: vec![false; preset.len()],
            sent_starts: BTreeSet::new(),
            preset,
            b_i: 0,
        }
    }

    fn s(&self, i: usize) -> Option<usize> {
        self.stack.len().checked_sub(i + 1).map(|at| self.stack[at])
    }

    fn b(&self, i: usize) -> Option<usize> {
        if let Some(at) = self.rebuffer.len().checked_sub(i + 1) {
            return Some(self.rebuffer[at]);
        }
        Some(self.b_i + (i - self.rebuffer.len())).filter(|&b| b < self.preset.len())
    }

    fn buffer_length(&self) -> usize {
        self.preset.len() - self.b_i + self.rebuffer.len()
    }

    fn is_final(&self) -> bool {
        self.stack.is_empty() && self.buffer_length() == 0
    }

    fn is_sent_start(&self, word: Option<usize>) -> bool {
        word.is_some_and(|w| self.preset[w] == 1 || self.sent_starts.contains(&w))
    }

    fn cannot_sent_start(&self, word: Option<usize>) -> bool {
        word.is_some_and(|w| self.preset[w] == -1)
    }

    /// `nth_child`: the `idx`-th (from 1) most recently added child.
    fn nth_child(
        arcs: &HashMap<usize, Vec<Arc>>,
        head: Option<usize>,
        idx: usize,
    ) -> Option<usize> {
        arcs.get(&head?)?.iter().rev().nth(idx - 1).map(|arc| arc.child)
    }

    fn l(&self, head: Option<usize>, idx: usize) -> Option<usize> {
        Self::nth_child(&self.left_arcs, head, idx)
    }

    fn r(&self, head: Option<usize>, idx: usize) -> Option<usize> {
        Self::nth_child(&self.right_arcs, head, idx)
    }

    /// `set_context_tokens` for the parser's 8 or 13 feature tokens (the
    /// 13-token order, with its overwritten slot, is Python's).
    fn context_tokens(&self, n: usize) -> Vec<Option<usize>> {
        let (b0, b1) = (self.b(0), self.b(1));
        let (s0, s1, s2) = (self.s(0), self.s(1), self.s(2));
        if n == 8 {
            vec![b0, b1, s0, s1, s2, self.l(b0, 1), self.l(s0, 1), self.r(s0, 1)]
        } else {
            vec![
                b0,
                b1,
                s0,
                s1,
                s2,
                self.l(s0, 1),
                self.r(s0, 1),
                self.l(b0, 1),
                self.r(s0, 2),
                self.l(s1, 1),
                self.l(s1, 2),
                self.r(s1, 1),
                self.r(s1, 2),
            ]
        }
    }

    fn push(&mut self) {
        let b0 = self.rebuffer.pop().unwrap_or_else(|| {
            self.b_i += 1;
            self.b_i - 1
        });
        self.stack.push(b0);
    }

    fn unshift(&mut self) {
        if let Some(s0) = self.stack.pop() {
            self.unshiftable[s0] = true;
            self.rebuffer.push(s0);
        }
    }

    fn force_final(&mut self) {
        self.stack.clear();
        self.b_i = self.preset.len();
    }

    fn add_arc(&mut self, head: usize, child: usize, label: usize) {
        if let Some(old) = self.heads[child] {
            // `map_del_arc`. The arc is always the head's most recent one
            // (the head is right below the child on the stack), which is
            // the only one Python really removes.
            let arcs = if old > child { &mut self.left_arcs } else { &mut self.right_arcs };
            if let Some(arcs) = arcs.get_mut(&old)
                && arcs.last().is_some_and(|arc| arc.child == child)
            {
                arcs.pop();
            }
        }
        let arcs = if head > child { &mut self.left_arcs } else { &mut self.right_arcs };
        arcs.entry(head).or_default().push(Arc { head, child, label });
        self.heads[child] = Some(head);
    }

    /// `ArcEager.set_valid`: whether `transition` can be taken.
    fn is_valid(&self, transition: &Transition) -> bool {
        let depth = self.stack.len();
        let buffer = self.buffer_length();
        match transition.action {
            Move::Shift => {
                depth == 0
                    || (buffer >= 2
                        && !self.is_sent_start(self.b(0))
                        && !self.b(0).is_some_and(|b| self.unshiftable[b]))
            }
            Move::Reduce => {
                depth != 0 && (buffer == 0 || !(depth == 1 && self.cannot_sent_start(self.b(0))))
            }
            Move::Left | Move::Right => {
                depth != 0
                    && buffer != 0
                    && !self.is_sent_start(self.b(0))
                    && (transition.label != "subtok" || self.s(0).map(|s| s + 1) == self.b(0))
            }
            Move::Break => {
                buffer >= 2
                    && self.b(1) == self.b(0).map(|b| b + 1)
                    && !self.is_sent_start(self.b(1))
                    && !self.cannot_sent_start(self.b(1))
            }
        }
    }

    fn apply(&mut self, action: Move, label: usize) {
        match action {
            // Python pushes one position past the end when SHIFT is chosen
            // with nothing buffered and nothing stacked, but that state is
            // final, so it is never asked.
            Move::Shift => self.push(),
            Move::Reduce => {
                let has_head = self.s(0).is_some_and(|s| self.heads[s].is_some());
                if has_head || self.stack.len() == 1 {
                    self.stack.pop();
                } else {
                    self.unshift();
                }
            }
            Move::Left => {
                if let (Some(b0), Some(s0)) = (self.b(0), self.s(0)) {
                    self.add_arc(b0, s0, label);
                    self.unshiftable[b0] = false;
                    self.stack.pop();
                }
            }
            Move::Right => {
                if let (Some(b0), Some(s0)) = (self.b(0), self.s(0)) {
                    self.add_arc(s0, b0, label);
                    self.push();
                }
            }
            Move::Break => {
                if let Some(b1) = self.b(1) {
                    self.sent_starts.insert(b1);
                }
            }
        }
    }
}

/// The parser component: its model, actions and settings.
#[derive(Debug)]
pub(super) struct Parser {
    pub(super) graph: Graph,
    pub(super) model: usize,
    pub(super) has_upper: bool,
    pub(super) moves: ArcEager,
}

/// The parse of one doc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Parse {
    /// The head of each token (itself for the roots).
    pub(super) heads: Vec<usize>,
    /// The dependency label of each token.
    pub(super) deps: Vec<String>,
    pub(super) sent_starts: Vec<bool>,
}

impl Parser {
    /// `DependencyParser.__call__`: `greedy_parse`, `set_annotations` and
    /// `deprojectivize`. `preset` is the doc's `sent_start` values.
    pub(super) fn parse(&self, ctx: &Context<'_>, preset: &[i8]) -> Result<Parse> {
        let n = ctx.tokens.len();
        let (tok2vec, lower, upper) = match self.graph.layers(self.model) {
            &[a, b, c] => (a, b, c),
            _ => return Err(config_error("the parser model must have three layers")),
        };
        let tokvecs = self.graph.predict(tok2vec, ctx)?;
        let step = StepModel::new(self, &tokvecs, lower, upper)?;
        if step.classes != self.moves.moves.len() {
            return Err(config_error(format!(
                "the parser model scores {} classes but has {} actions",
                step.classes,
                self.moves.moves.len()
            )));
        }
        let mut state = State::new(preset);
        while !state.is_final() {
            let scores = step.predict(&state)?;
            // `arg_max_if_valid`
            let mut best: Option<usize> = None;
            for (i, transition) in self.moves.moves.iter().enumerate() {
                if state.is_valid(transition) && best.is_none_or(|b| scores[i] > scores[b]) {
                    best = Some(i);
                }
            }
            match best {
                Some(guess) => state.apply(self.moves.moves[guess].action, guess),
                None => state.force_final(),
            }
        }
        // `ArcEager.set_annotations`
        let mut heads: Vec<usize> = (0..n).collect();
        let mut deps = vec![String::new(); n];
        for arcs in [&state.left_arcs, &state.right_arcs] {
            for arc in arcs.values().flatten() {
                heads[arc.child] = arc.head;
                deps[arc.child].clone_from(&self.moves.moves[arc.label].label);
            }
        }
        for i in 0..n {
            if heads[i] == i {
                "ROOT".clone_into(&mut deps[i]);
            }
        }
        let edges = set_children_from_heads(&heads);
        deprojectivize(ctx.tokens, &mut heads, &mut deps, &edges);
        let edges = set_children_from_heads(&heads);
        let mut sent_starts = vec![false; n];
        for i in 0..n {
            if heads[i] == i {
                sent_starts[edges[i].0] = true;
            }
        }
        Ok(Parse { heads, deps, sent_starts })
    }
}

/// `ParserStepModel` with its `precompute_hiddens`, and `predict_states`.
struct StepModel<'a> {
    /// The `(token, feature)` activations, `nF * nO * nP` per token.
    cached: Mat,
    padding: &'a [f32],
    bias: &'a [f32],
    features: usize,
    hidden: usize,
    pieces: usize,
    upper: Option<(&'a Graph, usize)>,
    classes: usize,
    unseen: &'a [usize],
}

impl<'a> StepModel<'a> {
    fn new(parser: &'a Parser, tokvecs: &Mat, lower: usize, upper: usize) -> Result<Self> {
        let graph = &parser.graph;
        let w = graph.param(lower, "W", 4)?;
        let (b, pad) = (graph.param(lower, "b", 2)?, graph.param(lower, "pad", 4)?);
        let (features, hidden, pieces) = (w.shape[0], w.shape[1], w.shape[2]);
        let per_token = features * hidden * pieces;
        let mismatch = || config_error("the parser's lower layer does not fit its input");
        if !matches!(features, 8 | 13)
            || pieces == 0
            || b.data.len() != hidden * pieces
            || pad.data.len() != per_token
        {
            return Err(mismatch());
        }
        let cached = gemm(tokvecs, &w.data, per_token).ok_or_else(mismatch)?;
        let (upper, classes) = if parser.has_upper {
            (Some((graph, upper)), graph.param(upper, "W", 2)?.shape[0])
        } else {
            (None, hidden)
        };
        Ok(Self {
            cached,
            padding: &pad.data,
            bias: &b.data,
            features,
            hidden,
            pieces,
            upper,
            classes,
            unseen: graph.unseen_classes(),
        })
    }

    /// `predict_states` for one state.
    fn predict(&self, state: &State<'_>) -> Result<Vec<f32>> {
        let width = self.hidden * self.pieces;
        let mut unmaxed = vec![0.0f32; width];
        for (f, token) in state.context_tokens(self.features).into_iter().enumerate() {
            let source = token.map_or(self.padding, |t| self.cached.row(t));
            for (u, v) in unmaxed.iter_mut().zip(&source[f * width..(f + 1) * width]) {
                *u += v;
            }
        }
        for (u, b) in unmaxed.iter_mut().zip(self.bias) {
            *u += b;
        }
        let hiddens: Vec<f32> = unmaxed
            .chunks_exact(self.pieces)
            .map(|pieces| pieces.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        let mut scores = match self.upper {
            Some((graph, upper)) => {
                graph.linear(upper, &Mat { rows: 1, cols: self.hidden, data: hiddens })?.data
            }
            None => hiddens,
        };
        if !self.unseen.is_empty() {
            let min = scores.iter().copied().fold(f32::INFINITY, f32::min);
            for &class in self.unseen {
                if let Some(score) = scores.get_mut(class) {
                    *score = min;
                }
            }
        }
        Ok(scores)
    }
}

/// `set_children_from_heads`: the left and right edge of each token.
fn set_children_from_heads(heads: &[usize]) -> Vec<(usize, usize)> {
    let mut edges: Vec<(usize, usize)> = (0..heads.len()).map(|i| (i, i)).collect();
    // At most 12 rounds, stopping once every head is in its own sentence.
    for _ in 0..12 {
        for i in (0..heads.len()).chain((0..heads.len()).rev()) {
            let (left, right) = edges[i];
            let head = &mut edges[heads[i]];
            head.0 = head.0.min(left);
            head.1 = head.1.max(right);
        }
        if heads_within_sents(heads, &edges) {
            break;
        }
    }
    edges
}

/// The final check of `_set_lr_kids_and_edges`.
fn heads_within_sents(heads: &[usize], edges: &[(usize, usize)]) -> bool {
    let starts: BTreeSet<usize> =
        heads.iter().enumerate().filter(|&(i, &h)| h == i).map(|(i, _)| edges[i].0).collect();
    let mut start = 0;
    for i in 0..heads.len() {
        if (i > 0 && starts.contains(&i)) || i + 1 == heads.len() {
            if heads[start..i].iter().any(|&h| h < start || h > i) {
                return false;
            }
            start = i;
        }
    }
    true
}

/// `nonproj.deprojectivize`: reattaches arcs with `X||Y` labels.
fn deprojectivize(
    tokens: &[TokenView<'_>],
    heads: &mut [usize],
    deps: &mut [String],
    edges: &[(usize, usize)],
) {
    for i in 0..heads.len() {
        if let Some((new_label, head_label)) =
            deps[i].split_once("||").map(|(a, b)| (a.to_owned(), b.to_owned()))
        {
            heads[i] = find_new_head(tokens, heads, deps, edges, i, &head_label);
            deps[i] = new_label;
        }
    }
}

/// `_find_new_head`: breadth-first from the head, the first descendant with
/// the label. (Each token is visited once; Python would loop forever on a
/// cyclic parse.)
fn find_new_head(
    tokens: &[TokenView<'_>],
    heads: &[usize],
    deps: &[String],
    edges: &[(usize, usize)],
    token: usize,
    head_label: &str,
) -> usize {
    let mut queue = vec![heads[token]];
    let mut seen = vec![false; heads.len()];
    while !queue.is_empty() {
        let mut next = Vec::new();
        for parent in queue {
            let (left, right) = edges[parent];
            // `Token.children`: the lefts then the rights.
            for child in (left..=right).filter(|&c| c != parent && heads[c] == parent) {
                let text = tokens[child].text;
                if (!text.is_empty() && text.chars().all(py_isspace)) || child == token {
                    continue;
                }
                if deps[child] == head_label {
                    return child;
                }
                if !std::mem::replace(&mut seen[child], true) {
                    next.push(child);
                }
            }
        }
        queue = next;
    }
    heads[token]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn actions_are_ordered_by_frequency_then_label() {
        let labels = serde_json::json!({
            "2": {"nsubj": 5, "amod": 9, "det": 9, "new": -1}, "0": {"": 100}, "1": {"": 100},
            "3": {"dobj": 2}, "4": {"ROOT": 7},
        });
        let moves = ArcEager::from_labels(&labels).unwrap().moves;
        let names: Vec<_> = moves.iter().map(|m| (m.action, m.label.as_str())).collect();
        assert_eq!(
            names,
            [
                (Move::Shift, ""),
                (Move::Reduce, ""),
                (Move::Left, "det"),
                (Move::Left, "amod"),
                (Move::Left, "nsubj"),
                (Move::Right, "dobj"),
                (Move::Break, "ROOT"),
                (Move::Left, "new"),
            ]
        );
    }

    #[test]
    fn edges_give_the_sentence_starts() {
        // "the cat sat | it ran": heads 1 2 2 4 4
        let edges = set_children_from_heads(&[1, 2, 2, 4, 4]);
        assert_eq!(edges[2], (0, 2));
        assert_eq!(edges[4], (3, 4));
    }

    #[test]
    fn decorated_arcs_find_their_head() {
        let view = |text| TokenView { text, norm: None, spacy: true };
        let tokens = [view("a"), view("b"), view("c")];
        // c is attached to a with "x||dobj"; b is a's dobj.
        let mut heads = [0, 0, 0];
        let mut deps = ["ROOT".to_owned(), "dobj".to_owned(), "x||dobj".to_owned()];
        let edges = set_children_from_heads(&heads);
        deprojectivize(&tokens, &mut heads, &mut deps, &edges);
        assert_eq!(heads, [0, 0, 1]);
        assert_eq!(deps[2], "x");
    }
}
