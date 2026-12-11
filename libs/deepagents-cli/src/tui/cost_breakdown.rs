//! Python's `tui/modals/_cost_breakdown.py`: the Markdown token and cost
//! table of the `/cost` modal.

use serde_json::{Map, Value};

const SMALL_COST: f64 = 0.0001;

const CATEGORIES: [(&str, &str); 5] = [
    ("**Input**", "input"),
    ("cache creation", "cache_creation"),
    ("cache read", "cache_read"),
    ("**Output**", "output"),
    ("reasoning", "reasoning"),
];

const UNPRICED_CATEGORIES: [(&str, &str); 2] =
    [("**Unpriced input**", "input"), ("**Unpriced output**", "output")];

fn format_usd(value: f64) -> String {
    if value > 0.0 && value < SMALL_COST { "<0.0001".into() } else { format!("{value:.4}") }
}

/// Python's `f"{value:,}"`.
fn grouped(value: i64) -> String {
    let digits = value.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if value < 0 { format!("-{out}") } else { out }
}

struct View<'a> {
    data: &'a Map<String, Value>,
    total: f64,
    has_unpriced: bool,
    split: bool,
}

impl View<'_> {
    fn number(&self, key: &str) -> Option<f64> {
        let value = self.data.get(key).filter(|v| v.is_number())?.as_f64()?;
        (value.is_finite() && value >= 0.0).then_some(value)
    }

    fn count(&self, key: &str) -> Option<i64> {
        let value = self.data.get(key).filter(|v| v.is_i64() || v.is_u64())?.as_i64()?;
        (value >= 0).then_some(value)
    }

    fn complete(&self, key: &str) -> bool {
        self.data.get(key) == Some(&Value::Bool(true))
    }

    fn priced_tokens(&self, category: &str) -> String {
        let Some(mut value) = self.count(&format!("{category}_tokens")) else {
            return "unavailable".into();
        };
        let mut suffix = "";
        if self.split {
            value =
                (value - self.count(&format!("unpriced_{category}_tokens")).unwrap_or(0)).max(0);
        } else if self.has_unpriced {
            suffix = " (incl. unpriced)";
        }
        if !self.complete(&format!("{category}_tokens_complete")) {
            suffix = " (partial)";
        }
        format!("{}{suffix}", grouped(value))
    }

    fn unpriced_tokens(&self, category: &str) -> String {
        let value = self.count(&format!("unpriced_{category}_tokens")).unwrap_or(0);
        let partial = !self.complete(&format!("{category}_tokens_complete"));
        format!("{}{}", grouped(value), if partial { " (partial)" } else { "" })
    }

    fn cost(&self, category: &str) -> String {
        let Some(value) = self.number(&format!("{category}_cost_usd")) else {
            return "unavailable".into();
        };
        let complete = match self.data.get("priced_cost_complete") {
            Some(Value::Object(flags)) if self.split => {
                flags.get(category) == Some(&Value::Bool(true))
            }
            _ => self.complete(&format!("{category}_cost_complete")),
        };
        if complete { format_usd(value) } else { format!("{} (partial)", format_usd(value)) }
    }

    fn percent(&self, category: &str) -> String {
        match self.number(&format!("{category}_cost_usd")) {
            Some(value) if self.total > 0.0 => format!("{:.1}%", value / self.total * 100.0),
            _ => "n/a".into(),
        }
    }
}

fn is_close(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-12 * a.abs().max(b.abs())).max(1e-15)
}

/// Python's `format_cost_breakdown_table`: empty when the breakdown lacks
/// complete history.
#[allow(clippy::cast_possible_truncation)]
pub fn format_cost_breakdown_table(total_usd: f64, breakdown: Option<&Value>) -> String {
    let Some(data) = breakdown.and_then(Value::as_object) else { return String::new() };
    if data.get("version").and_then(Value::as_u64) != Some(1)
        || data.get("version").is_some_and(|v| !(v.is_u64() || v.is_i64()))
        || data.get("historical_complete") != Some(&Value::Bool(true))
    {
        return String::new();
    }
    let has_unpriced = data.get("priced_request_count") != data.get("request_count");
    let view = View {
        data,
        total: total_usd,
        has_unpriced,
        split: has_unpriced && data.get("unpriced_tokens_known") == Some(&Value::Bool(true)),
    };
    let mut rows: Vec<[String; 4]> = CATEGORIES
        .iter()
        .map(|(label, key)| {
            [(*label).to_owned(), view.percent(key), view.priced_tokens(key), view.cost(key)]
        })
        .collect();
    if view.split {
        rows.extend(UNPRICED_CATEGORIES.iter().map(|(label, key)| {
            [(*label).to_owned(), "n/a".into(), view.unpriced_tokens(key), "no price data".into()]
        }));
    }
    let total_tokens = view.number("input_tokens").unwrap_or(0.0) as i64
        + view.number("output_tokens").unwrap_or(0.0) as i64;
    let (total_percent, total_cost) = if view.has_unpriced {
        ("n/a".to_owned(), format!("{} (partial)", format_usd(total_usd)))
    } else {
        ((if total_usd > 0.0 { "100%" } else { "n/a" }).to_owned(), format_usd(total_usd))
    };
    rows.push(["**Total**".into(), total_percent, grouped(total_tokens), total_cost]);

    let mut notes = vec![
        "Input and Output are inclusive; cache and reasoning rows are subsets. % cost is each \
         row's share of the priced cost."
            .to_owned(),
    ];
    if view.split {
        notes.push(
            "Unpriced rows hold usage from requests with no price data; the rows above exclude \
             it."
            .into(),
        );
    }
    let attributed = view.number("input_cost_usd").unwrap_or(0.0)
        + view.number("output_cost_usd").unwrap_or(0.0);
    if !is_close(attributed, total_usd) {
        notes.push(format!(
            "Partial attribution: {} USD is directionless/unattributed.",
            format_usd((total_usd - attributed).max(0.0))
        ));
    }
    if view.has_unpriced {
        let counts = match (view.count("priced_request_count"), view.count("request_count")) {
            (Some(priced), Some(requests)) => format!("{priced} of {requests} requests"),
            _ => "Some requests".into(),
        };
        notes.push(format!(
            "{counts} in this thread, including side questions and thread names, had price \
             data; costs are partial."
        ));
    }
    let mut table = vec![
        "| Category | % cost | Tokens | Cost (USD) |".to_owned(),
        "| :--- | ---: | ---: | ---: |".to_owned(),
    ];
    table.extend(rows.iter().map(|row| format!("| {} |", row.join(" | "))));
    format!("Entire-thread estimated breakdown\n\n{}\n\n{}", table.join("\n"), notes.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn table_needs_complete_history() {
        assert_eq!(format_cost_breakdown_table(1.0, Some(&json!({"version": 1}))), "");
        let breakdown = json!({
            "version": 1, "historical_complete": true, "request_count": 1,
            "priced_request_count": 1, "input_tokens": 1500, "output_tokens": 10,
            "input_cost_usd": 0.5, "output_cost_usd": 0.5, "input_tokens_complete": true,
            "input_cost_complete": true,
        });
        let table = format_cost_breakdown_table(1.0, Some(&breakdown));
        assert!(table.contains("| **Input** | 50.0% | 1,500 | 0.5000 |"));
        assert!(table.contains("| **Total** | 100% | 1,510 | 1.0000 |"));
    }
}
