//! ASCII drawings, LangChain's `langchain_core.runnables.graph_ascii`.

use langchain_core::{Error, Result};

use super::grandalf::Sugiyama;
use super::graph::Edge;

/// Python's `VertexViewer.HEIGHT`: top and bottom box edges and the text.
const HEIGHT: i64 = 3;

/// Python's `round()` of a float: halves go to the even neighbor.
fn round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Python's `os.linesep`, which joins the lines of the drawing.
const LINESEP: &str = if cfg!(windows) { "\r\n" } else { "\n" };

/// Python's `AsciiCanvas`.
struct Canvas {
    cols: i64,
    lines: i64,
    canvas: Vec<Vec<char>>,
}

impl Canvas {
    fn new(cols: i64, lines: i64) -> Result<Self> {
        if cols <= 1 || lines <= 1 {
            return Err(Error::Value("Canvas dimensions should be > 1".into()));
        }
        let row = vec![' '; usize::try_from(cols).unwrap_or(0)];
        Ok(Self { cols, lines, canvas: vec![row; usize::try_from(lines).unwrap_or(0)] })
    }

    fn draw(&self) -> String {
        self.canvas
            .iter()
            .map(|line| line.iter().collect::<String>())
            .collect::<Vec<_>>()
            .join(LINESEP)
    }

    fn point(&mut self, x: i64, y: i64, c: char) -> Result<()> {
        if x >= self.cols || x < 0 {
            return Err(Error::Value("x should be >= 0 and < number of columns".into()));
        }
        if y >= self.lines || y < 0 {
            return Err(Error::Value("y should be >= 0 and < number of lines".into()));
        }
        self.canvas[y as usize][x as usize] = c;
        Ok(())
    }

    fn line(&mut self, mut x0: i64, mut y0: i64, mut x1: i64, mut y1: i64, c: char) -> Result<()> {
        if x0 > x1 {
            (x0, x1) = (x1, x0);
            (y0, y1) = (y1, y0);
        }
        let dx = x1 - x0;
        let dy = y1 - y0;
        if dx == 0 && dy == 0 {
            self.point(x0, y0, c)?;
        } else if dx.abs() >= dy.abs() {
            for x in x0..=x1 {
                let y =
                    if dx == 0 { y0 } else { y0 + round((x - x0) as f64 * dy as f64 / dx as f64) };
                self.point(x, y, c)?;
            }
        } else if y0 < y1 {
            for y in y0..=y1 {
                let x =
                    if dy == 0 { x0 } else { x0 + round((y - y0) as f64 * dx as f64 / dy as f64) };
                self.point(x, y, c)?;
            }
        } else {
            for y in y1..=y0 {
                let x =
                    if dy == 0 { x0 } else { x1 + round((y - y1) as f64 * dx as f64 / dy as f64) };
                self.point(x, y, c)?;
            }
        }
        Ok(())
    }

    fn text(&mut self, x: i64, y: i64, text: &str) -> Result<()> {
        for (i, c) in text.chars().enumerate() {
            self.point(x + i as i64, y, c)?;
        }
        Ok(())
    }

    fn rect(&mut self, x0: i64, y0: i64, width: i64, height: i64) -> Result<()> {
        if width <= 1 || height <= 1 {
            return Err(Error::Value("Box dimensions should be > 1".into()));
        }
        let width = width - 1;
        let height = height - 1;
        for x in x0..x0 + width {
            self.point(x, y0, '-')?;
            self.point(x, y0 + height, '-')?;
        }
        for y in y0..y0 + height {
            self.point(x0, y, '|')?;
            self.point(x0 + width, y, '|')?;
        }
        self.point(x0, y0, '+')?;
        self.point(x0 + width, y0, '+')?;
        self.point(x0, y0 + height, '+')?;
        self.point(x0 + width, y0 + height, '+')?;
        Ok(())
    }
}

/// Python's `draw_ascii(vertices, edges)`: `vertices` are `(id, name)`
/// pairs in order.
pub(crate) fn draw_ascii(vertices: &[(String, String)], edges: &[Edge]) -> Result<String> {
    let data: Vec<String> = vertices.iter().map(|(_, name)| format!(" {name} ")).collect();
    let index = |id: &str| -> Result<usize> {
        vertices
            .iter()
            .position(|(other, _)| other == id)
            .ok_or_else(|| Error::Value(format!("KeyError: '{id}'")))
    };
    let mut pairs = Vec::with_capacity(edges.len());
    for edge in edges {
        pairs.push((index(&edge.source)?, index(&edge.target)?));
    }
    // Python's `VertexViewer`: the text and two box edges wide.
    let sizes: Vec<(i64, i64)> =
        data.iter().map(|text| (text.chars().count() as i64 + 2, HEIGHT)).collect();
    let minw = sizes
        .iter()
        .map(|(w, _)| *w)
        .min()
        .ok_or_else(|| Error::Value("min() iterable argument is empty".into()))?;
    let mut sug = Sugiyama::first_component(&sizes, &pairs)?;
    let roots = sug.roots();
    sug.init_all(&roots)?;
    sug.set_spaces(minw as f64, HEIGHT as f64);
    sug.draw()?;

    let mut xlist: Vec<f64> = Vec::new();
    let mut ylist: Vec<f64> = Vec::new();
    for &v in &sug.s_v {
        let view = sug.view(v);
        xlist.push(view.xy.0 - view.w as f64 / 2.0);
        xlist.push(view.xy.0 + view.w as f64 / 2.0);
        ylist.push(view.xy.1);
        ylist.push(view.xy.1 + view.h as f64);
    }
    for &e in &sug.s_e {
        for &(x, y) in &sug.edges[e].pts {
            xlist.push(x);
            ylist.push(y);
        }
    }
    let minx = xlist.iter().copied().fold(f64::INFINITY, f64::min);
    let miny = ylist.iter().copied().fold(f64::INFINITY, f64::min);
    let maxx = xlist.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let maxy = ylist.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let cols = (maxx.ceil() - minx.floor()).ceil() as i64 + 1;
    let lines = round(maxy - miny);
    let mut canvas = Canvas::new(cols, lines)?;

    // Edges first, so that boxes are drawn over them.
    for &e in &sug.s_e {
        let edge = &sug.edges[e];
        if edge.pts.len() <= 1 {
            return Err(Error::Value("Not enough points to draw an edge".into()));
        }
        let c = if edges[e].conditional { '.' } else { '*' };
        for window in edge.pts.windows(2) {
            let (start, end) = (window[0], window[1]);
            let start_x = round(start.0 - minx);
            let start_y = round(start.1 - miny);
            let end_x = round(end.0 - minx);
            let end_y = round(end.1 - miny);
            if start_x < 0 || start_y < 0 || end_x < 0 || end_y < 0 {
                return Err(Error::Value(format!(
                    "Invalid edge coordinates: start_x={start_x}, start_y={start_y}, \
                     end_x={end_x}, end_y={end_y}"
                )));
            }
            canvas.line(start_x, start_y, end_x, end_y, c)?;
        }
    }
    for &v in &sug.s_v {
        let view = sug.view(v);
        let x = view.xy.0 - view.w as f64 / 2.0;
        let y = view.xy.1;
        canvas.rect(round(x - minx), round(y - miny), view.w, view.h)?;
        canvas.text(round(x - minx) + 1, round(y - miny) + 1, &data[v])?;
    }
    Ok(canvas.draw())
}
