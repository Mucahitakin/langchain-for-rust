//! A port of the parts of grandalf 0.8 (`grandalf.graphs`,
//! `grandalf.layouts.SugiyamaLayout`, `grandalf.routing.route_with_lines`)
//! that LangChain's `draw_ascii` uses, step by step, so that the layout and
//! its floating point results are the same.
//!
//! Vertices and edges live in arenas and are referred to by index; Python's
//! identity comparisons become index comparisons. grandalf's `Poset`s keep
//! insertion order, but `Graph.__init__` gathers the edges of a component
//! into a plain `set` of `Edge` objects, whose hash is CPython's
//! `id(obj) >> 4`. That set's order, from which the component's `sE` is
//! built, depends on where the edges were allocated, so it changes with
//! what the process allocated before, even from one Python run to the next.
//! It cannot be reproduced, so the edges are taken in the order they were
//! given instead.

use std::collections::HashMap;

use langchain_core::{Error, Result};

/// The view of a vertex: its size and, after the layout, the position of
/// its center.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct View {
    pub w: i64,
    pub h: i64,
    pub xy: (f64, f64),
}

#[derive(Debug, Clone)]
struct Vertex {
    /// Python's `Vertex.e`: the edges of the vertex, in attach order.
    e: Vec<usize>,
    view: View,
    dummy: bool,
    /// For a dummy vertex, the edge whose control vertices it is part of.
    ctrl: Option<usize>,
    rank: Option<i64>,
    pos: usize,
    bar: f64,
    x: [f64; 4],
    root: usize,
    align: usize,
    sink: usize,
    shift: f64,
    big_x: Option<f64>,
    /// Python's cached `nvs` of `Layer._neighbors`: upper, then lower.
    nvs: Option<(Vec<usize>, Vec<usize>)>,
    // Tarjan.
    ind: usize,
    lowlink: usize,
    mark: bool,
}

impl Vertex {
    fn new(view: View, dummy: bool) -> Self {
        Self {
            e: Vec::new(),
            view,
            dummy,
            ctrl: None,
            rank: None,
            pos: 0,
            bar: 0.0,
            x: [0.0; 4],
            root: 0,
            align: 0,
            sink: 0,
            shift: f64::INFINITY,
            big_x: None,
            nvs: None,
            ind: 0,
            lowlink: 0,
            mark: false,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LayoutEdge {
    /// Python's `Edge.v`: tail and head, swapped while inverted.
    pub v: (usize, usize),
    /// Python's `Edge.deg`: 0 for an edge from a vertex to itself.
    deg: u8,
    feedback: bool,
    /// The points the edge is drawn through.
    pub pts: Vec<(f64, f64)>,
}

#[derive(Debug, Clone)]
struct Layer {
    vertices: Vec<usize>,
    /// Python's `Layer.__x`.
    step: f64,
    upper: Option<usize>,
    lower: Option<usize>,
}

/// A connected component laid out by the Sugiyama algorithm.
pub(crate) struct Sugiyama {
    vertices: Vec<Vertex>,
    pub edges: Vec<LayoutEdge>,
    /// Python's `graph_core.sV`: the real vertices of the component.
    pub s_v: Vec<usize>,
    /// Python's `graph_core.sE`.
    pub s_e: Vec<usize>,
    degenerated: Vec<usize>,
    dirh: i64,
    dirv: i64,
    xspace: f64,
    yspace: f64,
    dw: i64,
    dh: i64,
    layers: Vec<Layer>,
    ctrls: HashMap<usize, HashMap<i64, usize>>,
    dag: bool,
    alt_e: Vec<usize>,
    conflicts: Vec<(usize, usize)>,
    tstack: Vec<usize>,
    ncur: usize,
}

fn error(message: impl Into<String>) -> Error {
    Error::Value(message.into())
}

impl Sugiyama {
    /// Python's `Graph(V, E).C[0]`, laid out with `SugiyamaLayout`: the
    /// component Python draws, with vertex sizes `sizes` and edges `edges`
    /// given as vertex indices. Returns the layout, ready for
    /// [`init_all`](Self::init_all).
    pub fn first_component(sizes: &[(i64, i64)], edges: &[(usize, usize)]) -> Result<Self> {
        let mut vertices: Vec<Vertex> =
            sizes.iter().map(|&(w, h)| Vertex::new(View { w, h, xy: (0.0, 0.0) }, false)).collect();
        let mut layout_edges: Vec<LayoutEdge> = edges
            .iter()
            .map(|&(x, y)| LayoutEdge {
                v: (x, y),
                deg: u8::from(x != y),
                feedback: false,
                pts: Vec::new(),
            })
            .collect();
        // Python's `Graph.__init__`: every vertex starts as its own
        // component, edges merge them.
        let mut component: Vec<usize> = (0..vertices.len()).collect();
        let mut members: Vec<Vec<usize>> = (0..vertices.len()).map(|v| vec![v]).collect();
        let mut cv: Vec<usize> = (0..vertices.len()).collect();
        for (index, edge) in layout_edges.iter().enumerate() {
            let (x, y) = edge.v;
            attach(&mut vertices, index, edge.v);
            let (cx, cy) = (component[x], component[y]);
            if cx != cy {
                let moved = std::mem::take(&mut members[cy]);
                for z in &moved {
                    if !members[cx].contains(z) {
                        members[cx].push(*z);
                    }
                    component[*z] = cx;
                }
                cv.retain(|c| *c != cy);
            }
        }
        let first = *cv.first().ok_or_else(|| error("list index out of range"))?;
        let s_v = members[first].clone();
        let mut s_e = Vec::new();
        let mut degenerated = Vec::new();
        if s_v.len() == 1 {
            // Python's `graph_core` of a single vertex detaches its edges.
            let v = s_v[0];
            for e in vertices[v].e.clone() {
                detach(&mut vertices, &layout_edges[e], e);
            }
        } else {
            for (index, edge) in layout_edges.iter().enumerate() {
                if s_v.contains(&edge.v.0) {
                    if edge.deg == 0 {
                        degenerated.push(index);
                    }
                    s_e.push(index);
                }
            }
        }
        for edge in &mut layout_edges {
            edge.feedback = false;
        }
        let mut sizes: Vec<i64> = s_v.iter().map(|v| vertices[*v].view.w).collect();
        let mut heights: Vec<i64> = s_v.iter().map(|v| vertices[*v].view.h).collect();
        sizes.sort_unstable();
        heights.sort_unstable();
        let dw = sizes.get(sizes.len() / 2).copied().unwrap_or_default();
        let dh = heights.get(heights.len() / 2).copied().unwrap_or_default();
        Ok(Self {
            vertices,
            edges: layout_edges,
            s_v,
            s_e,
            degenerated,
            dirh: 1,
            dirv: -1,
            xspace: 20.0,
            yspace: 20.0,
            dw,
            dh,
            layers: Vec::new(),
            ctrls: HashMap::new(),
            dag: false,
            alt_e: Vec::new(),
            conflicts: Vec::new(),
            tstack: Vec::new(),
            ncur: 1,
        })
    }

    /// The view of a vertex.
    pub fn view(&self, v: usize) -> View {
        self.vertices[v].view
    }

    /// Sets the spaces between vertices and layers.
    pub fn set_spaces(&mut self, xspace: f64, yspace: f64) {
        self.xspace = xspace;
        self.yspace = yspace;
    }

    fn e_in(&self, v: usize) -> Vec<usize> {
        self.vertices[v].e.iter().copied().filter(|e| self.edges[*e].v.1 == v).collect()
    }

    fn e_out(&self, v: usize) -> Vec<usize> {
        self.vertices[v].e.iter().copied().filter(|e| self.edges[*e].v.0 == v).collect()
    }

    /// Python's `Vertex.N(f_io)` of a real vertex.
    fn real_n(&self, v: usize, f_io: i64) -> Vec<usize> {
        let mut out = Vec::new();
        if f_io <= 0 {
            out.extend(self.e_in(v).into_iter().map(|e| self.edges[e].v.0));
        }
        if f_io >= 0 {
            out.extend(self.e_out(v).into_iter().map(|e| self.edges[e].v.1));
        }
        out
    }

    /// Python's `N(dir)` of a vertex, real or dummy.
    fn n(&self, v: usize, dir: i64) -> Vec<usize> {
        let vertex = &self.vertices[v];
        match (vertex.dummy, vertex.ctrl) {
            (true, Some(edge)) => vertex
                .rank
                .and_then(|rank| self.ctrls.get(&edge).and_then(|ctrl| ctrl.get(&(rank + dir))))
                .map(|v| vec![*v])
                .unwrap_or_default(),
            _ => self.real_n(v, dir),
        }
    }

    /// The vertices without inward edges, Python's
    /// `filter(lambda x: len(x.e_in()) == 0, graph.sV)`.
    pub fn roots(&self) -> Vec<usize> {
        self.s_v.iter().copied().filter(|v| self.e_in(*v).is_empty()).collect()
    }

    /// Python's `get_scs_with_feedback`: Tarjan's algorithm, marking
    /// feedback edges.
    fn get_scs_with_feedback(&mut self, roots: &[usize]) {
        self.tstack.clear();
        self.ncur = 1;
        for v in self.s_v.clone() {
            self.vertices[v].ind = 0;
        }
        for v in roots.iter().copied() {
            if self.vertices[v].ind == 0 {
                self.visit(v);
            }
        }
        for v in self.s_v.clone() {
            if self.vertices[v].ind == 0 {
                self.visit(v);
            }
        }
    }

    fn visit(&mut self, v: usize) {
        self.vertices[v].ind = self.ncur;
        self.vertices[v].lowlink = self.ncur;
        self.ncur += 1;
        self.tstack.push(v);
        self.vertices[v].mark = true;
        for e in self.e_out(v) {
            let w = self.edges[e].v.1;
            if self.vertices[w].ind == 0 {
                self.visit(w);
                self.vertices[v].lowlink = self.vertices[v].lowlink.min(self.vertices[w].lowlink);
            } else if self.vertices[w].mark {
                self.edges[e].feedback = true;
            }
            if self.tstack.contains(&w) {
                self.vertices[v].lowlink = self.vertices[v].lowlink.min(self.vertices[w].ind);
            }
        }
        if self.vertices[v].lowlink == self.vertices[v].ind {
            while let Some(top) = self.tstack.pop() {
                if top == v {
                    break;
                }
            }
        }
        self.vertices[v].mark = false;
    }

    /// Python's `init_all(roots=roots, optimize=True)`.
    pub fn init_all(&mut self, roots: &[usize]) -> Result<()> {
        self.get_scs_with_feedback(roots);
        self.alt_e = self.s_e.iter().copied().filter(|e| self.edges[*e].feedback).collect();
        self.rank_all(roots)?;
        for e in self.s_e.clone() {
            self.setdummies(e)?;
        }
        for index in 0..self.layers.len() {
            self.setup_layer(index);
        }
        Ok(())
    }

    fn edge_inverter(&mut self) {
        for e in self.alt_e.clone() {
            let (x, y) = self.edges[e].v;
            self.edges[e].v = (y, x);
        }
        self.dag = !self.dag;
        if self.dag {
            for e in self.degenerated.clone() {
                detach(&mut self.vertices, &self.edges[e], e);
                self.s_e.retain(|other| *other != e);
            }
        } else {
            for e in self.degenerated.clone() {
                if !self.s_e.contains(&e) {
                    attach(&mut self.vertices, e, self.edges[e].v);
                    self.s_e.push(e);
                }
            }
        }
    }

    /// Python's `dirvh` setter.
    fn set_dirvh(&mut self, dirvh: usize) {
        (self.dirh, self.dirv) = match dirvh {
            0 => (1, -1),
            1 => (-1, -1),
            2 => (1, 1),
            _ => (-1, 1),
        };
    }

    fn dirvh(&self) -> usize {
        match (self.dirh, self.dirv) {
            (1, -1) => 0,
            (-1, -1) => 1,
            (1, 1) => 2,
            _ => 3,
        }
    }

    /// Python's `dirv` setter.
    fn set_dirv(&mut self, dirv: i64) {
        let dirvh = (dirv + 1) + (1 - self.dirh).div_euclid(2);
        self.set_dirvh(usize::try_from(dirvh).unwrap_or(0));
    }

    fn rank_all(&mut self, roots: &[usize]) -> Result<()> {
        self.edge_inverter();
        let extra: Vec<usize> = self
            .s_v
            .iter()
            .copied()
            .filter(|x| self.e_in(*x).is_empty() && !roots.contains(x))
            .collect();
        let mut unranked = roots.to_vec();
        unranked.extend(extra);
        self.rank_init(unranked)?;
        self.rank_optimize();
        self.edge_inverter();
        Ok(())
    }

    fn rank_init(&mut self, mut unranked: Vec<usize>) -> Result<()> {
        let mut scan: std::collections::HashSet<usize> = std::collections::HashSet::new();
        while !unranked.is_empty() {
            let mut next = Vec::new();
            for v in unranked {
                self.setrank(v)?;
                for e in self.e_out(v) {
                    scan.insert(e);
                }
                for x in self.n(v, 1) {
                    if self.e_in(x).iter().all(|e| scan.contains(e)) && !next.contains(&x) {
                        next.push(x);
                    }
                }
            }
            unranked = next;
        }
        Ok(())
    }

    fn rank_optimize(&mut self) {
        for index in (0..self.layers.len()).rev() {
            let mut i = 0;
            while i < self.layers[index].vertices.len() {
                let v = self.layers[index].vertices[i];
                let rank_v = self.vertices[v].rank.unwrap_or_default();
                for x in self.n(v, -1) {
                    let movable = self
                        .n(x, 1)
                        .iter()
                        .all(|y| self.vertices[*y].rank.unwrap_or_default() >= rank_v);
                    if movable {
                        let old = self.vertices[x].rank.unwrap_or_default();
                        if let Some(layer) =
                            usize::try_from(old).ok().and_then(|r| self.layers.get_mut(r))
                            && let Some(at) = layer.vertices.iter().position(|y| *y == x)
                        {
                            layer.vertices.remove(at);
                        }
                        self.vertices[x].rank = Some(rank_v - 1);
                        if let Some(layer) =
                            usize::try_from(rank_v - 1).ok().and_then(|r| self.layers.get_mut(r))
                        {
                            layer.vertices.push(x);
                        }
                    }
                }
                i += 1;
            }
        }
    }

    fn setrank(&mut self, v: usize) -> Result<()> {
        let mut r = -1;
        for x in self.n(v, -1) {
            let rank = self.vertices[x].rank.ok_or_else(|| {
                error("'>' not supported between instances of 'NoneType' and 'int'")
            })?;
            r = r.max(rank);
        }
        let r = r + 1;
        self.vertices[v].rank = Some(r);
        let index = usize::try_from(r).unwrap_or(0);
        match self.layers.get_mut(index) {
            Some(layer) => layer.vertices.push(v),
            None => {
                self.layers.push(Layer { vertices: vec![v], step: 1.0, upper: None, lower: None })
            }
        }
        Ok(())
    }

    fn setdummies(&mut self, e: usize) -> Result<()> {
        let (mut v0, mut v1) = self.edges[e].v;
        let mut r0 = self.vertices[v0].rank.unwrap_or_default();
        let mut r1 = self.vertices[v1].rank.unwrap_or_default();
        if r0 > r1 {
            if !self.alt_e.contains(&e) {
                return Err(error("AssertionError"));
            }
            (v0, v1) = (v1, v0);
            (r0, r1) = (r1, r0);
        }
        if r1 - r0 > 1 {
            let mut ctrl = HashMap::new();
            ctrl.insert(r0, v0);
            ctrl.insert(r1, v1);
            self.ctrls.insert(e, ctrl);
            for r in (r0 + 1)..r1 {
                let mut dummy = Vertex::new(View { w: self.dw, h: self.dh, xy: (0.0, 0.0) }, true);
                dummy.rank = Some(r);
                dummy.ctrl = Some(e);
                let dv = self.vertices.len();
                self.vertices.push(dummy);
                if let Some(ctrl) = self.ctrls.get_mut(&e) {
                    ctrl.insert(r, dv);
                }
                let layer = usize::try_from(r)
                    .ok()
                    .and_then(|r| self.layers.get_mut(r))
                    .ok_or_else(|| error("list index out of range"))?;
                layer.vertices.push(dv);
            }
        }
        Ok(())
    }

    fn setup_layer(&mut self, index: usize) {
        // Python's `layout.layers.index(self)` compares layers as lists.
        let r = self
            .layers
            .iter()
            .position(|layer| layer.vertices == self.layers[index].vertices)
            .unwrap_or(index);
        let len = self.layers[index].vertices.len();
        if len > 1 {
            self.layers[index].step = 1.0 / (len as f64 - 1.0);
        }
        let step = self.layers[index].step;
        for (i, v) in self.layers[index].vertices.clone().into_iter().enumerate() {
            self.vertices[v].pos = i;
            self.vertices[v].bar = i as f64 * step;
        }
        if r > 0 {
            self.layers[index].upper = Some(r - 1);
        }
        if r + 1 < self.layers.len() {
            self.layers[index].lower = Some(r + 1);
        }
    }

    /// Python's `if not layer`: no layer, or an empty one.
    fn truthy(&self, layer: Option<usize>) -> Option<usize> {
        layer.filter(|l| !self.layers[*l].vertices.is_empty())
    }

    fn nextlayer(&self, l: usize) -> Option<usize> {
        if self.dirv == -1 { self.layers[l].lower } else { self.layers[l].upper }
    }

    fn prevlayer(&self, l: usize) -> Option<usize> {
        if self.dirv == 1 { self.layers[l].lower } else { self.layers[l].upper }
    }

    /// Python's `Layer._neighbors`.
    fn neighbors(&mut self, v: usize) -> Result<Vec<usize>> {
        if self.vertices[v].nvs.is_none() {
            let up = self.n(v, -1);
            let down = self.n(v, 1);
            let mut nvs = (up, down);
            if !self.vertices[v].dummy {
                let rank = self.vertices[v].rank.unwrap_or_default();
                for d in [-1, 1] {
                    let tr = rank + d;
                    for (i, x) in self.n(v, d).into_iter().enumerate() {
                        if self.vertices[x].rank == Some(tr) {
                            continue;
                        }
                        let e = self.vertices[v]
                            .e
                            .iter()
                            .copied()
                            .find(|e| self.edges[*e].v.0 == x || self.edges[*e].v.1 == x)
                            .ok_or_else(|| error("KeyError"))?;
                        let dum = *self
                            .ctrls
                            .get(&e)
                            .and_then(|ctrl| ctrl.get(&tr))
                            .ok_or_else(|| error(format!("KeyError: {tr}")))?;
                        let list = if d == -1 { &mut nvs.0 } else { &mut nvs.1 };
                        list[i] = dum;
                    }
                }
            }
            self.vertices[v].nvs = Some(nvs);
        }
        let nvs = self.vertices[v].nvs.as_ref().ok_or_else(|| error("KeyError"))?;
        Ok(if self.dirv == -1 { nvs.0.clone() } else { nvs.1.clone() })
    }

    /// Python's `Layer.order`.
    fn order(&mut self, l: usize) -> Result<usize> {
        self.edge_inverter();
        let mut c = self.cc(l)?;
        if c > 0 {
            for v in self.layers[l].vertices.clone() {
                let bar = self.meanvalueattr(l, v)?;
                self.vertices[v].bar = bar;
            }
            let mut vertices = self.layers[l].vertices.clone();
            vertices.sort_by(|a, b| {
                self.vertices[*a]
                    .bar
                    .partial_cmp(&self.vertices[*b].bar)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            self.layers[l].vertices = vertices;
            c = self.ordering_reduce_crossings(l)?;
            let step = self.layers[l].step;
            for (i, v) in self.layers[l].vertices.clone().into_iter().enumerate() {
                self.vertices[v].pos = i;
                self.vertices[v].bar = i as f64 * step;
            }
        }
        self.edge_inverter();
        Ok(c)
    }

    fn meanvalueattr(&mut self, l: usize, v: usize) -> Result<f64> {
        if self.truthy(self.prevlayer(l)).is_none() {
            return Ok(self.vertices[v].bar);
        }
        let bars: Vec<f64> = self.neighbors(v)?.iter().map(|x| self.vertices[*x].bar).collect();
        if bars.is_empty() {
            return Ok(self.vertices[v].bar);
        }
        let sum = bars.iter().fold(0.0, |sum, bar| sum + bar);
        Ok(sum / bars.len() as f64)
    }

    fn medianindex(&mut self, v: usize) -> Result<Vec<usize>> {
        let mut pos: Vec<usize> =
            self.neighbors(v)?.iter().map(|x| self.vertices[*x].pos).collect();
        let lp = pos.len();
        if lp == 0 {
            return Ok(Vec::new());
        }
        pos.sort_unstable();
        if self.dirh == -1 {
            pos.reverse();
        }
        let (i, j) = ((lp - 1) / 2, (lp - 1) % 2);
        Ok(if j == 0 { vec![pos[i]] } else { vec![pos[i], pos[i + j]] })
    }

    /// Python's `Layer._cc`: crossings counted by insertion sort.
    fn cc(&mut self, l: usize) -> Result<usize> {
        let mut p: Vec<usize> = Vec::new();
        for v in self.layers[l].vertices.clone() {
            let mut positions: Vec<usize> =
                self.neighbors(v)?.iter().map(|x| self.vertices[*x].pos).collect();
            positions.sort_unstable();
            p.extend(positions);
        }
        let mut s: Vec<usize> = Vec::new();
        let mut count = 0;
        for (i, value) in p.into_iter().enumerate() {
            let j = s.partition_point(|x| *x <= value);
            if j < i {
                count += i - j;
            }
            s.insert(j, value);
        }
        Ok(count)
    }

    fn ordering_reduce_crossings(&mut self, l: usize) -> Result<usize> {
        let n = self.layers[l].vertices.len();
        let mut total = 0;
        for i in 0..n.saturating_sub(1) {
            let j = i + 1;
            let vi = self.layers[l].vertices[i];
            let vj = self.layers[l].vertices[j];
            let ni: Vec<f64> = self.neighbors(vi)?.iter().map(|v| self.vertices[*v].bar).collect();
            let nj: Vec<f64> = self.neighbors(vj)?.iter().map(|v| self.vertices[*v].bar).collect();
            let (mut xij, mut xji) = (0, 0);
            for bar in nj {
                let x = ni.iter().filter(|nx| **nx > bar).count();
                xij += x;
                xji += ni.len() - x;
            }
            if xji < xij {
                self.layers[l].vertices[i] = vj;
                self.layers[l].vertices[j] = vi;
                total += xji;
            } else {
                total += xij;
            }
        }
        Ok(total)
    }

    /// Python's `draw(N=1.5)` and `draw_edges` with `route_with_lines`.
    pub fn draw(&mut self) -> Result<()> {
        let mut n = 1.5;
        while n > 0.5 {
            self.ordering_step(false)?;
            n -= 1.0;
        }
        if n > 0.0 {
            self.ordering_step(true)?;
        }
        self.setxy()?;
        self.draw_edges()
    }

    fn ordering_step(&mut self, oneway: bool) -> Result<()> {
        self.set_dirv(-1);
        let mut crossings = 0;
        for l in 0..self.layers.len() {
            crossings += self.order(l)?;
        }
        if oneway || crossings == 0 {
            return Ok(());
        }
        self.set_dirv(1);
        let mut l = self.layers.len().checked_sub(1);
        while let Some(layer) = self.truthy(l) {
            self.order(layer)?;
            l = self.nextlayer(layer);
        }
        Ok(())
    }

    fn setxy(&mut self) -> Result<()> {
        self.edge_inverter();
        self.detect_alignment_conflicts()?;
        for l in 0..self.layers.len() {
            for v in self.layers[l].vertices.clone() {
                let vertex = &mut self.vertices[v];
                vertex.root = v;
                vertex.align = v;
                vertex.sink = v;
                vertex.shift = f64::INFINITY;
                vertex.big_x = None;
                vertex.x = [0.0; 4];
            }
        }
        let current = self.dirvh();
        for dirvh in 0..4 {
            self.set_dirvh(dirvh);
            self.coord_vertical_alignment()?;
            self.coord_horizontal_compact();
        }
        self.set_dirvh(current);
        let mut y = 0.0;
        for l in 0..self.layers.len() {
            let vertices = self.layers[l].vertices.clone();
            let dy = vertices
                .iter()
                .map(|v| self.vertices[*v].view.h as f64 / 2.0)
                .reduce(f64::max)
                .ok_or_else(|| error("max() arg is an empty sequence"))?;
            for v in vertices {
                let mut vx = self.vertices[v].x;
                vx.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let avgm = (vx[1] + vx[2]) / 2.0;
                self.vertices[v].view.xy = (avgm, y + dy);
            }
            y += 2.0 * dy + self.yspace;
        }
        self.edge_inverter();
        Ok(())
    }

    fn inner_up(&self, v: usize) -> bool {
        self.n(v, -1).iter().any(|x| self.vertices[*x].dummy)
    }

    fn detect_alignment_conflicts(&mut self) -> Result<()> {
        let current = self.dirvh();
        self.set_dirvh(0);
        self.conflicts.clear();
        for index in 0..self.layers.len() {
            let layer = self.layers[index].vertices.clone();
            let last = layer.len().wrapping_sub(1);
            let Some(prev) = self.truthy(self.prevlayer(index)) else { continue };
            let mut k0 = 0;
            let k1_init = self.layers[prev].vertices.len() - 1;
            let mut l = 0;
            for (l1, &v) in layer.iter().enumerate() {
                if !self.vertices[v].dummy {
                    continue;
                }
                let inner = self.inner_up(v);
                if l1 == last || inner {
                    let mut k1 = k1_init;
                    if inner && let Some(up) = self.n(v, -1).last() {
                        k1 = self.vertices[*up].pos;
                    }
                    for &vl in &layer[l..=l1] {
                        for vk in self.neighbors(vl)? {
                            let k = self.vertices[vk].pos;
                            if k < k0 || k > k1 {
                                self.conflicts.push((vk, vl));
                            }
                        }
                    }
                    l = l1 + 1;
                    k0 = k1;
                }
            }
        }
        self.set_dirvh(current);
        Ok(())
    }

    fn coord_vertical_alignment(&mut self) -> Result<()> {
        let (dirh, dirv) = (self.dirh, self.dirv);
        let order: Vec<usize> = if dirv == -1 {
            (0..self.layers.len()).collect()
        } else {
            (0..self.layers.len()).rev().collect()
        };
        for l in order {
            let Some(prev) = self.truthy(self.prevlayer(l)) else { continue };
            let mut r: Option<i64> = None;
            let mut vertices = self.layers[l].vertices.clone();
            if dirh == -1 {
                vertices.reverse();
            }
            for vk in vertices {
                for m in self.medianindex(vk)? {
                    let um = self.layers[prev].vertices[m];
                    if self.vertices[vk].align == vk {
                        let pair = if dirv == 1 { (vk, um) } else { (um, vk) };
                        let m = i64::try_from(m).unwrap_or(i64::MAX);
                        if !self.conflicts.contains(&pair) && r.is_none_or(|r| dirh * r < dirh * m)
                        {
                            self.vertices[um].align = vk;
                            self.vertices[vk].root = self.vertices[um].root;
                            self.vertices[vk].align = self.vertices[vk].root;
                            r = Some(m);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn coord_horizontal_compact(&mut self) {
        let (dirh, dirv) = (self.dirh, self.dirv);
        let order: Vec<usize> = if dirv == -1 {
            (0..self.layers.len()).collect()
        } else {
            (0..self.layers.len()).rev().collect()
        };
        let in_dirh = |vertices: &[usize]| -> Vec<usize> {
            let mut vertices = vertices.to_vec();
            if dirh == -1 {
                vertices.reverse();
            }
            vertices
        };
        for &l in &order {
            for v in in_dirh(&self.layers[l].vertices) {
                if self.vertices[v].root == v {
                    self.place_block(v);
                }
            }
        }
        if dirh == -1 {
            for &l in &order {
                for v in self.layers[l].vertices.clone() {
                    if let Some(x) = self.vertices[v].big_x
                        && x != 0.0
                    {
                        self.vertices[v].big_x = Some(-x);
                    }
                }
            }
        }
        let dirvh = self.dirvh();
        for &l in &order {
            for v in in_dirh(&self.layers[l].vertices) {
                let root = self.vertices[v].root;
                let mut x = self.vertices[root].big_x.unwrap_or_default();
                let sink = self.vertices[root].sink;
                let shift = self.vertices[sink].shift;
                if shift < f64::INFINITY {
                    x += dirh as f64 * shift;
                }
                self.vertices[v].x[dirvh] = x;
            }
        }
        for l in 0..self.layers.len() {
            for v in self.layers[l].vertices.clone() {
                let vertex = &mut self.vertices[v];
                vertex.root = v;
                vertex.align = v;
                vertex.sink = v;
                vertex.shift = f64::INFINITY;
                vertex.big_x = None;
            }
        }
    }

    fn place_block(&mut self, v: usize) {
        if self.vertices[v].big_x.is_some() {
            return;
        }
        self.vertices[v].big_x = Some(0.0);
        let mut w = v;
        loop {
            let j = self.vertices[w].pos as i64 - self.dirh;
            let r = self.vertices[w].rank.unwrap_or_default();
            let layer = usize::try_from(r).ok().and_then(|r| self.layers.get(r));
            if let Some(layer) = layer
                && j >= 0
                && (j as usize) < layer.vertices.len()
            {
                let wprec = layer.vertices[j as usize];
                let delta = self.xspace
                    + (self.vertices[wprec].view.w + self.vertices[w].view.w) as f64 / 2.0;
                let u = self.vertices[wprec].root;
                self.place_block(u);
                if self.vertices[v].sink == v {
                    self.vertices[v].sink = self.vertices[u].sink;
                }
                let x_u = self.vertices[u].big_x.unwrap_or_default();
                let x_v = self.vertices[v].big_x.unwrap_or_default();
                if self.vertices[v].sink != self.vertices[u].sink {
                    let s = self.vertices[u].sink;
                    let newshift = x_v - (x_u + delta);
                    self.vertices[s].shift = self.vertices[s].shift.min(newshift);
                } else {
                    self.vertices[v].big_x = Some(x_v.max(x_u + delta));
                }
            }
            w = self.vertices[w].align;
            if w == v {
                break;
            }
        }
    }

    fn draw_edges(&mut self) -> Result<()> {
        for e in self.s_e.clone() {
            let (v0, v1) = self.edges[e].v;
            let mut points = Vec::new();
            if let Some(ctrl) = self.ctrls.get(&e) {
                let r0 = self.vertices[v0].rank.unwrap_or_default();
                let r1 = self.vertices[v1].rank.unwrap_or_default();
                let ranks: Vec<i64> =
                    if r0 < r1 { ((r0 + 1)..r1).collect() } else { ((r1 + 1)..r0).rev().collect() };
                for r in ranks {
                    let dummy = ctrl.get(&r).ok_or_else(|| error(format!("KeyError: {r}")))?;
                    points.push(self.vertices[*dummy].view.xy);
                }
            }
            points.insert(0, self.vertices[v0].view.xy);
            points.push(self.vertices[v1].view.xy);
            // `route_with_lines`.
            let len = points.len();
            let tail = intersect_r(self.vertices[v0].view, points[1])?;
            let head = intersect_r(self.vertices[v1].view, points[len - 2])?;
            points[0] = tail;
            points[len - 1] = head;
            self.edges[e].pts = points;
        }
        Ok(())
    }
}

/// Python's `Edge.attach`.
fn attach(vertices: &mut [Vertex], e: usize, (x, y): (usize, usize)) {
    if !vertices[x].e.contains(&e) {
        vertices[x].e.push(e);
    }
    if !vertices[y].e.contains(&e) {
        vertices[y].e.push(e);
    }
}

/// Python's `Edge.detach`.
fn detach(vertices: &mut [Vertex], edge: &LayoutEdge, e: usize) {
    let (x, y) = edge.v;
    vertices[x].e.retain(|other| *other != e);
    if edge.deg == 1 {
        vertices[y].e.retain(|other| *other != e);
    }
}

/// Python's `intersect2lines`.
fn intersect2lines(
    (x1, y1): (f64, f64),
    (x2, y2): (f64, f64),
    (x3, y3): (f64, f64),
    (x4, y4): (f64, f64),
) -> Option<(f64, f64)> {
    let b = (x2 - x1, y2 - y1);
    let d = (x4 - x3, y4 - y3);
    let det = b.0 * d.1 - b.1 * d.0;
    if det == 0.0 {
        return None;
    }
    let c = (x3 - x1, y3 - y1);
    let t = (c.0 * b.1 - c.1 * b.0) / det;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let t = (c.0 * d.1 - c.1 * d.0) / det;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    Some((x1 + t * b.0, y1 + t * b.1))
}

/// Python's `intersectR`: where the line from the center of `view` to
/// `topt` leaves its box.
fn intersect_r(view: View, topt: (f64, f64)) -> Result<(f64, f64)> {
    let (x2, y2) = (topt.0 - view.xy.0, topt.1 - view.xy.1);
    let bbx2 = view.w.div_euclid(2) as f64;
    let bbx1 = -bbx2;
    let bby2 = view.h.div_euclid(2) as f64;
    let bby1 = -bby2;
    let segments = [
        ((bbx1, bby1), (bbx2, bby1)),
        ((bbx2, bby1), (bbx2, bby2)),
        ((bbx1, bby2), (bbx2, bby2)),
        ((bbx1, bby2), (bbx1, bby1)),
    ];
    for (p3, p4) in segments {
        if let Some((x, y)) = intersect2lines((0.0, 0.0), (x2, y2), p3, p4) {
            return Ok((x + view.xy.0, y + view.xy.1));
        }
    }
    Err(error(format!(
        "no intersection found (point inside ?!). view: VertexViewer (xy: ({}, {})) w: {} h: {} \
         topt: ({}, {})",
        view.xy.0, view.xy.1, view.w, view.h, topt.0, topt.1
    )))
}
