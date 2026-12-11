//! `tqdm` (4.70) progress bars on stderr: sentence-transformers' "Batches"
//! bar and the download bars of `huggingface_hub`.
//!
//! Ported: `format_meter` (default and custom bar formats, `disp_len` /
//! `disp_trim` with East Asian wide characters as two columns), the status
//! printer (`\r`, padding over a longer previous line), positions of
//! concurrent bars (`\n` / `ESC[A` moves, " ... (more hidden) ..." on the
//! last row, an overflow bar moved into the row a closed bar frees),
//! `mininterval=0.1` with dynamic `miniters`, the exponential moving
//! averages of the rate (`smoothing=0.3`), the `TMonitor` thread (every
//! 10 s it redraws bars idle for `maxinterval` with `miniters > 1`) and
//! `close()` with `leave=True` (the overall average rate, then a newline).
//! On stderr tqdm sizes the bar to the terminal; ten cells when the width
//! is unknown.

use std::io::{IsTerminal as _, Write as _};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

/// `tqdm._instances`.
static INSTANCES: Mutex<Vec<Weak<Mutex<Inner>>>> = Mutex::new(Vec::new());
/// `tqdm._lock`: one bar writes at a time.
static WRITE: Mutex<()> = Mutex::new(());
/// Whether the `TMonitor` thread runs.
static MONITOR: Mutex<bool> = Mutex::new(false);

const MININTERVAL: f64 = 0.1;
const MAXINTERVAL: f64 = 10.0;
const MONITOR_INTERVAL: std::time::Duration = std::time::Duration::from_secs(10);
const SMOOTHING: f64 = 0.3;

/// `constants._is_true`.
fn env_true(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|v| matches!(v.to_uppercase().as_str(), "1" | "ON" | "YES" | "TRUE"))
}

/// `tqdm.std.EMA`.
#[derive(Debug, Clone, Copy, Default)]
struct Ema {
    last: f64,
    calls: i32,
}

impl Ema {
    fn add(&mut self, x: f64) -> f64 {
        self.last = SMOOTHING * x + (1.0 - SMOOTHING) * self.last;
        self.calls += 1;
        self.value()
    }

    fn value(&self) -> f64 {
        if self.calls == 0 {
            self.last
        } else {
            self.last / (1.0 - (1.0 - SMOOTHING).powi(self.calls))
        }
    }
}

/// The bar formats used here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BarFormat {
    /// `{l_bar}{bar}{r_bar}`.
    Default,
    /// huggingface_hub's `XET_TRANSFER_BAR_FORMAT`:
    /// `{desc}: {bar}| {n_fmt:>5}B{postfix:>12}`.
    XetTransfer,
    /// huggingface_hub's `XET_BYTES_BAR_FORMAT`:
    /// `{l_bar}{bar}| {n_fmt:>5}B / {total_fmt:>5}B{postfix:>12}`.
    XetBytes,
}

/// The state of one bar.
struct Inner {
    desc: String,
    total: Option<u64>,
    n: u64,
    initial: u64,
    unit: &'static str,
    unit_scale: bool,
    bar_format: BarFormat,
    postfix: String,
    pos: usize,
    start: Option<Instant>,
    last_print_t: Instant,
    last_print_n: u64,
    miniters: f64,
    ema_dn: Ema,
    ema_dt: Ema,
    ema_miniters: Ema,
    overall_rate: bool,
    last_len: usize,
    disabled: bool,
}

/// One progress bar.
pub(crate) struct Tqdm {
    inner: Arc<Mutex<Inner>>,
}

/// `are_progress_bars_disabled()`: `HF_HUB_DISABLE_PROGRESS_BARS`.
fn hub_env_disabled() -> bool {
    env_true("HF_HUB_DISABLE_PROGRESS_BARS")
}

/// `_create_progress_bar`'s `disable`: `is_tqdm_disabled(log_level)` gives
/// `None` (no bar without a terminal) unless `TQDM_POSITION=-1`.
fn hub_tty_disabled() -> bool {
    hub_env_disabled()
        || (std::env::var("TQDM_POSITION").as_deref() != Ok("-1")
            && !std::io::stderr().is_terminal())
}

fn terminal() -> (Option<usize>, Option<usize>) {
    let size = std::io::stderr()
        .is_terminal()
        .then(|| terminal_size::terminal_size_of(std::io::stderr()))
        .flatten();
    let cols = size
        .map(|(w, _)| usize::from(w.0))
        .or_else(|| std::env::var("COLUMNS").ok().and_then(|c| c.parse().ok()));
    let rows = size
        .map(|(_, h)| usize::from(h.0))
        .or_else(|| std::env::var("LINES").ok().and_then(|c| c.parse().ok()));
    (cols, rows)
}

/// The open bars (`tqdm._instances`), dead entries dropped.
fn instances() -> Vec<Arc<Mutex<Inner>>> {
    let Ok(mut list) = INSTANCES.lock() else { return Vec::new() };
    list.retain(|w| w.strong_count() > 0);
    list.iter().filter_map(Weak::upgrade).collect()
}

/// `TMonitor.run`: every 10 s, bars with `miniters > 1` idle for
/// `maxinterval` get `miniters = 1` and are redrawn. It stops when no bar
/// is left.
fn start_monitor() {
    let Ok(mut running) = MONITOR.lock() else { return };
    if *running {
        return;
    }
    *running = true;
    let spawned = std::thread::Builder::new().name("tqdm-monitor".into()).spawn(|| {
        loop {
            std::thread::sleep(MONITOR_INTERVAL);
            let bars = instances();
            if bars.is_empty() {
                if let Ok(mut running) = MONITOR.lock() {
                    *running = false;
                }
                return;
            }
            for bar in bars {
                if let Ok(mut inner) = bar.lock()
                    && !inner.disabled
                    && inner.miniters > 1.0
                    && inner.last_print_t.elapsed().as_secs_f64() >= MAXINTERVAL
                {
                    inner.miniters = 1.0;
                    let pos = inner.pos;
                    inner.display(None, pos);
                }
            }
        }
    });
    if spawned.is_err() {
        *running = false;
    }
}

impl Tqdm {
    /// `tqdm(total=..., desc=...)`, drawn (`disable=False`).
    pub(crate) fn new(desc: &str, total: u64) -> Self {
        Self::build(desc, Some(total), "it", false, BarFormat::Default, false)
    }

    /// `http_get`'s bar (`unit="B"`, `unit_scale=True`, `disable=None`).
    pub(crate) fn hub_bytes(desc: &str, total: Option<u64>) -> Self {
        Self::build(desc, total, "B", true, BarFormat::Default, hub_tty_disabled())
    }

    /// `hf_thread_map`'s bar ("Fetching N files"): off only with
    /// `HF_HUB_DISABLE_PROGRESS_BARS`.
    pub(crate) fn hub_items(desc: &str, total: u64) -> Self {
        Self::build(desc, Some(total), "it", false, BarFormat::Default, hub_env_disabled())
    }

    /// `snapshot_download`'s aggregated byte bars (`disable=None`).
    pub(crate) fn hub_aggregate(desc: &str, format: BarFormat) -> Self {
        Self::build(desc, Some(0), "B", true, format, hub_tty_disabled())
    }

    fn build(
        desc: &str,
        total: Option<u64>,
        unit: &'static str,
        unit_scale: bool,
        bar_format: BarFormat,
        disabled: bool,
    ) -> Self {
        let inner = Arc::new(Mutex::new(Inner {
            desc: desc.to_owned(),
            total,
            n: 0,
            initial: 0,
            unit,
            unit_scale,
            bar_format,
            postfix: String::new(),
            pos: 0,
            start: None,
            last_print_t: Instant::now(),
            last_print_n: 0,
            miniters: 0.0,
            ema_dn: Ema::default(),
            ema_dt: Ema::default(),
            ema_miniters: Ema::default(),
            overall_rate: false,
            last_len: 0,
            disabled,
        }));
        if disabled {
            return Self { inner };
        }
        // `_get_free_pos`: the lowest position no open bar holds.
        let taken: Vec<usize> =
            instances().iter().filter_map(|b| b.lock().ok().map(|i| i.pos)).collect();
        let pos = (0..=taken.len()).find(|p| !taken.contains(p)).unwrap_or(0);
        if let Ok(mut list) = INSTANCES.lock() {
            list.push(Arc::downgrade(&inner));
        }
        start_monitor();
        if let Ok(mut state) = inner.lock() {
            state.pos = pos;
            state.display(None, pos);
            state.last_print_t = Instant::now();
            state.start = Some(state.last_print_t);
        }
        Self { inner }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner) -> R) -> Option<R> {
        self.inner.lock().ok().map(|mut inner| f(&mut inner))
    }

    /// The current total.
    pub(crate) fn total(&self) -> Option<u64> {
        self.with(|i| i.total).flatten()
    }

    /// The current count.
    pub(crate) fn n(&self) -> u64 {
        self.with(|i| i.n).unwrap_or(0)
    }

    /// Sets `bar.total` (no redraw).
    pub(crate) fn set_total(&mut self, total: u64) {
        self.with(|i| i.total = Some(total));
    }

    /// `update(n)`: drawn at most every 0.1 s, with dynamic `miniters`.
    pub(crate) fn update(&mut self, n: u64) {
        self.with(|i| i.update(n));
    }

    /// `set_description(desc)`: `desc + ": "`, redrawn.
    pub(crate) fn set_description(&mut self, desc: &str) {
        self.with(|i| {
            i.desc = if desc.is_empty() { String::new() } else { format!("{desc}: ") };
            i.refresh();
        });
    }

    /// `set_description_str(desc)`, redrawn.
    pub(crate) fn set_description_str(&mut self, desc: &str) {
        self.with(|i| {
            i.desc = desc.to_owned();
            i.refresh();
        });
    }

    /// `refresh()`: `display()` at the bar's position.
    pub(crate) fn refresh(&mut self) {
        self.with(Inner::refresh);
    }

    /// `close()` with `leave=True`: `_decr_instances` (an overflow bar
    /// takes the freed row), then the overall average rate at position 0
    /// and a newline.
    pub(crate) fn close(&mut self) {
        let Some(Some(pos)) = self.with(|i| {
            if i.disabled {
                return None;
            }
            i.disabled = true;
            Some(i.pos)
        }) else {
            return;
        };
        if let Ok(mut list) = INSTANCES.lock() {
            list.retain(|w| {
                w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), Arc::as_ptr(&self.inner))
            });
        }
        let last = terminal().1.unwrap_or(20).saturating_sub(1);
        let overflow = instances()
            .into_iter()
            .filter_map(|b| {
                let p = b.lock().ok()?.pos;
                (p >= last).then_some((p, b))
            })
            .min_by_key(|(p, _)| *p);
        if let Some((_, bar)) = overflow
            && let Ok(mut other) = bar.lock()
        {
            other.clear();
            other.pos = pos;
        }
        self.with(|i| {
            i.overall_rate = true;
            i.display(None, 0);
            let _guard = WRITE.lock();
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(b"\n");
            let _ = err.flush();
        });
    }
}

impl Inner {
    fn update(&mut self, n: u64) {
        if self.disabled {
            return;
        }
        self.n += n;
        if (self.n - self.last_print_n) as f64 >= self.miniters {
            let now = Instant::now();
            let dt = now.duration_since(self.last_print_t).as_secs_f64();
            if dt >= MININTERVAL {
                let dn = (self.n - self.last_print_n) as f64;
                if dt > 0.0 && dn > 0.0 {
                    self.ema_dn.add(dn);
                    self.ema_dt.add(dt);
                }
                self.refresh();
                if dt >= MAXINTERVAL {
                    self.miniters = dn * MININTERVAL / dt;
                } else {
                    let x = dn * if dt > 0.0 { MININTERVAL / dt } else { 1.0 };
                    self.miniters = self.ema_miniters.add(x);
                }
                self.last_print_n = self.n;
                self.last_print_t = now;
            }
        }
    }

    fn refresh(&mut self) {
        if !self.disabled {
            let pos = self.pos;
            self.display(None, pos);
        }
    }

    fn meter(&self, ncols: Option<usize>) -> String {
        let elapsed = self.start.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let rate = (!self.overall_rate && self.ema_dt.value() != 0.0)
            .then(|| self.ema_dn.value() / self.ema_dt.value());
        format_meter(&Meter {
            desc: &self.desc,
            n: self.n,
            total: self.total,
            elapsed,
            initial: self.initial,
            unit: self.unit,
            unit_scale: self.unit_scale,
            ncols,
            rate,
            postfix: &self.postfix,
            bar_format: self.bar_format,
        })
    }

    fn write(out: &str) {
        let _guard = WRITE.lock();
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(out.as_bytes());
        let _ = err.flush();
    }

    /// `sp(text)` between `moveto(pos)` and `moveto(-pos)`.
    fn print_at(&mut self, text: &str, pos: usize, trailing_cr: bool) {
        let len = disp_len(text);
        let mut out = "\n".repeat(pos);
        out.push('\r');
        out.push_str(text);
        out.push_str(&" ".repeat(self.last_len.saturating_sub(len)));
        if trailing_cr {
            out.push('\r');
        }
        out.push_str(&"\x1b[A".repeat(pos));
        self.last_len = len;
        Self::write(&out);
    }

    /// `display(msg, pos)`.
    fn display(&mut self, msg: Option<String>, pos: usize) -> bool {
        let (ncols, nrows) = terminal();
        let nrows = nrows.unwrap_or(20);
        let mut msg = msg;
        if pos + 1 >= nrows {
            if pos >= nrows {
                return false;
            }
            if msg.as_deref().is_none_or(|m| !m.is_empty()) {
                msg = Some(" ... (more hidden) ...".into());
            }
        }
        let text = msg.unwrap_or_else(|| self.meter(ncols));
        self.print_at(&text, pos, false);
        true
    }

    /// `clear()`: the bar's row emptied.
    fn clear(&mut self) {
        if self.disabled {
            return;
        }
        let pos = self.pos;
        if pos < terminal().1.unwrap_or(20) {
            self.print_at("", pos, true);
        }
    }
}

impl Drop for Tqdm {
    fn drop(&mut self) {
        self.close();
    }
}

/// `disp_len`: East Asian wide and fullwidth characters take two columns.
fn disp_len(text: &str) -> usize {
    use unicode_width::UnicodeWidthChar as _;
    text.chars().map(|c| if c.width() == Some(2) { 2 } else { 1 }).sum()
}

/// The inputs of [`format_meter`].
pub(crate) struct Meter<'a> {
    pub(crate) desc: &'a str,
    pub(crate) n: u64,
    pub(crate) total: Option<u64>,
    pub(crate) elapsed: f64,
    pub(crate) initial: u64,
    pub(crate) unit: &'a str,
    pub(crate) unit_scale: bool,
    pub(crate) ncols: Option<usize>,
    pub(crate) rate: Option<f64>,
    pub(crate) postfix: &'a str,
    pub(crate) bar_format: BarFormat,
}

/// `tqdm.format_interval`: `MM:SS`, or `H:MM:SS` from an hour on.
pub(crate) fn format_interval(seconds: f64) -> String {
    let t = seconds.max(0.0) as u64;
    let (h, m, s) = (t / 3600, (t / 60) % 60, t % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m:02}:{s:02}") }
}

/// `tqdm.format_sizeof` (divisor 1000).
pub(crate) fn format_sizeof(num: f64) -> String {
    let mut num = num;
    for unit in ["", "k", "M", "G", "T", "P", "E", "Z"] {
        if num.abs() < 999.5 {
            if num.abs() < 99.95 {
                if num.abs() < 9.995 {
                    return format!("{num:1.2}{unit}");
                }
                return format!("{num:2.1}{unit}");
            }
            return format!("{num:3.0}{unit}");
        }
        num /= 1000.0;
    }
    format!("{num:3.1}Y")
}

/// `Bar.__format__` with the Unicode charset (`BLANK`: spaces).
fn bar(frac: f64, width: usize, blank: bool) -> String {
    const UTF: [char; 9] = [
        ' ', '\u{258f}', '\u{258e}', '\u{258d}', '\u{258c}', '\u{258b}', '\u{258a}', '\u{2589}',
        '\u{2588}',
    ];
    if blank {
        return " ".repeat(width);
    }
    let frac = frac.clamp(0.0, 1.0);
    let nsyms = 8usize;
    let units = (frac * (width * nsyms) as f64) as usize;
    let (full, part) = (units / nsyms, units % nsyms);
    let mut out: String = std::iter::repeat_n(UTF[8], full.min(width)).collect();
    if full < width {
        out.push(UTF.get(part).copied().unwrap_or(' '));
        out.extend(std::iter::repeat_n(' ', width - full - 1));
    }
    out
}

/// `disp_trim(data, ncols)`: characters dropped from the end until the
/// text fits.
fn trim(text: String, ncols: Option<usize>) -> String {
    let Some(n) = ncols else { return text };
    let mut out = text;
    while disp_len(&out) > n {
        out.pop();
    }
    out
}

/// `tqdm.format_meter`.
pub(crate) fn format_meter(m: &Meter<'_>) -> String {
    let n = m.n;
    let total = m.total.filter(|t| (n as f64) < *t as f64 + 0.5);
    let elapsed_str = format_interval(m.elapsed);
    let mut rate = m.rate;
    if rate.is_none() && m.elapsed != 0.0 {
        rate = Some((n as f64 - m.initial as f64) / m.elapsed);
    }
    let rate = rate.filter(|r| *r != 0.0);
    let inv_rate = rate.map(|r| 1.0 / r);
    let scaled = |v: f64| if m.unit_scale { format_sizeof(v) } else { format!("{v:5.2}") };
    let rate_noinv_fmt = format!("{}{}/s", rate.map_or_else(|| "?".into(), scaled), m.unit);
    let rate_inv_fmt = format!("{}s/{}", inv_rate.map_or_else(|| "?".into(), scaled), m.unit);
    let rate_fmt = if inv_rate.is_some_and(|i| i > 1.0) { rate_inv_fmt } else { rate_noinv_fmt };
    let count = |v: u64| if m.unit_scale { format_sizeof(v as f64) } else { v.to_string() };
    let n_fmt = count(n);
    let total_fmt = total.map_or_else(|| "?".into(), count);
    let postfix = if m.postfix.is_empty() { String::new() } else { format!(", {}", m.postfix) };
    let remaining_str = match (rate, total) {
        (Some(r), Some(t)) if t > 0 => format_interval((t as f64 - n as f64) / r),
        (Some(_), _) => format_interval(0.0),
        (None, _) => "?".into(),
    };
    let prefix = m.desc;
    let mut l_bar = if prefix.is_empty() {
        String::new()
    } else if prefix.ends_with(": ") {
        prefix.to_owned()
    } else {
        format!("{prefix}: ")
    };
    let r_bar =
        format!("| {n_fmt}/{total_fmt} [{elapsed_str}<{remaining_str}, {rate_fmt}{postfix}]");
    let render = |l_bar: &str, bar: &str, drop_desc: bool| match m.bar_format {
        BarFormat::Default => format!("{l_bar}{bar}{r_bar}"),
        BarFormat::XetTransfer => {
            let head = if drop_desc { String::new() } else { format!("{prefix}: ") };
            format!("{head}{bar}| {n_fmt:>5}B{postfix:>12}")
        }
        BarFormat::XetBytes => {
            format!("{l_bar}{bar}| {n_fmt:>5}B / {total_fmt:>5}B{postfix:>12}")
        }
    };
    let width = |nobar: &str| m.ncols.map_or(10, |c| c.saturating_sub(disp_len(nobar)).max(1));
    match total {
        Some(t) if t > 0 => {
            let frac = n as f64 / t as f64;
            l_bar.push_str(&format!("{:3.0}%|", frac * 100.0));
            if m.ncols == Some(0) {
                let l = l_bar.strip_suffix('|').unwrap_or(&l_bar);
                return format!("{l}{}", r_bar.get(1..).unwrap_or_default());
            }
            let drop_desc = prefix.is_empty();
            let nobar = render(&l_bar, "", drop_desc);
            let res = render(&l_bar, &bar(frac, width(&nobar), false), drop_desc);
            trim(res, m.ncols)
        }
        _ if m.bar_format != BarFormat::Default => {
            l_bar.push('|');
            let nobar = render(&l_bar, "", false);
            let res = render(&l_bar, &bar(0.0, width(&nobar), true), false);
            trim(res, m.ncols)
        }
        _ => {
            let head = if prefix.is_empty() { String::new() } else { format!("{prefix}: ") };
            trim(format!("{head}{n_fmt}{} [{elapsed_str}, {rate_fmt}{postfix}]", m.unit), m.ncols)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meter(
        desc: &str,
        n: u64,
        total: Option<u64>,
        elapsed: f64,
        unit_scale: bool,
        ncols: Option<usize>,
    ) -> String {
        let unit = if unit_scale { "B" } else { "it" };
        format_meter(&Meter {
            desc,
            n,
            total,
            elapsed,
            initial: 0,
            unit,
            unit_scale,
            ncols,
            rate: None,
            postfix: "",
            bar_format: BarFormat::Default,
        })
    }

    #[test]
    fn meters_match_tqdm() {
        assert_eq!(
            meter("Batches", 0, Some(3), 0.0, false, None),
            "Batches:   0%|          | 0/3 [00:00<?, ?it/s]"
        );
        assert_eq!(meter("Batches", 0, Some(0), 0.0, false, None), "Batches: 0it [00:00, ?it/s]");
        assert_eq!(
            meter("Batches", 1, Some(2), 0.5, false, None),
            "Batches:  50%|\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}     | 1/2 [00:00<00:00,  2.00it/s]"
        );
        assert_eq!(
            meter("Batches", 1, Some(3), 2.0, false, None),
            "Batches:  33%|\u{2588}\u{2588}\u{2588}\u{258e}      | 1/3 [00:02<00:04,  2.00s/it]"
        );
        assert_eq!(
            meter("model.onnx", 45_000_000, Some(90_900_000), 1.0, true, None),
            "model.onnx:  50%|\u{2588}\u{2588}\u{2588}\u{2588}\u{2589}     | 45.0M/90.9M [00:01<00:01, 45.0MB/s]"
        );
        assert_eq!(meter("x", 4, None, 0.0, true, None), "x: 4.00B [00:00, ?B/s]");
        let wide = meter("Batches", 1, Some(2), 0.5, false, Some(60));
        assert_eq!(wide.chars().count(), 60);
        assert_eq!(format_sizeof(999.6), "1.00k");
        assert_eq!(format_sizeof(123.0), "123");
    }

    #[test]
    fn xet_bar_formats_and_ema() {
        let base = |desc, n, total, format| {
            format_meter(&Meter {
                desc,
                n,
                total,
                elapsed: 0.0,
                initial: 0,
                unit: "B",
                unit_scale: true,
                ncols: None,
                rate: None,
                postfix: "",
                bar_format: format,
            })
        };
        assert_eq!(
            base("Downloading bytes", 0, Some(0), BarFormat::XetTransfer),
            "Downloading bytes:           |  0.00B            "
        );
        assert_eq!(
            base("Reconstructing (incomplete total...)", 0, Some(0), BarFormat::XetBytes),
            "Reconstructing (incomplete total...): |          |  0.00B /  0.00B            "
        );
        assert_eq!(
            base("Reconstruction complete: ", 5, Some(10), BarFormat::XetBytes),
            "Reconstruction complete:  50%|\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}     |  5.00B /  10.0B            "
        );
        let mut ema = Ema::default();
        assert!((ema.add(10.0) - 10.0).abs() < 1e-9);
        assert!((ema.add(20.0) - (0.3 * 20.0 + 0.7 * 3.0) / (1.0 - 0.49)).abs() < 1e-9);
    }
}
