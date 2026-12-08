//! Google Trends through SerpApi, like `GoogleTrendsAPIWrapper` and
//! `GoogleTrendsQueryRun` of LangChain Python.
//!
//! Two searches are made, as in Python: the interest over time
//! (`engine=google_trends`) and the related queries
//! (`data_type=RELATED_QUERIES`). The reply is a summary: the dates, the
//! minimum, maximum and average value, the percent change, every value, and
//! the rising and top related queries.
//!
//! The key (`SERPAPI_API_KEY` for [`GoogleTrendsAPIWrapper::from_env`])
//! travels as the `api_key` query parameter, as SerpApi requires; it is
//! removed from errors and never appears in `Debug` output.

use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpConfig;

use super::common::{default_config, query_run_tool};
use super::serpapi_engine::{ENDPOINT, SerpApiEngine, item};
use crate::pyjson::{PyJson, py_float};

/// Environment variable read by [`GoogleTrendsAPIWrapper::from_env`].
pub const SERPAPI_API_KEY_VARIABLE: &str = "SERPAPI_API_KEY";
const NO_RESULT: &str = "No good Trend Result was found";

/// Searches Google Trends through SerpApi.
#[derive(Debug, Clone)]
pub struct GoogleTrendsAPIWrapper {
    engine: SerpApiEngine,
}

impl GoogleTrendsAPIWrapper {
    /// A wrapper with this key.
    pub fn new(serp_api_key: &SecretString) -> Result<Self> {
        Self::with_config(serp_api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `SERPAPI_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(SERPAPI_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(serp_api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self { engine: SerpApiEngine::new("google_trends", serp_api_key, config)? })
    }

    /// Summarizes the trend of `query` as Python does.
    pub async fn run(&self, query: &str) -> Result<String> {
        let reply = self.engine.search(&[("q", query)]).await?;
        let timeline = match reply.get("interest_over_time") {
            Some(interest) => item(interest, "timeline_data")?.as_list().unwrap_or_default(),
            None => &[],
        };
        let (Some(first), Some(last)) = (timeline.first(), timeline.last()) else {
            return Ok(NO_RESULT.into());
        };
        let start_date = words(first)?;
        let end_date = words(last)?;
        let part = |words: &[String], i: usize| -> Result<String> {
            words.get(i).cloned().ok_or_else(|| Error::Tool("unexpected trend date".into()))
        };
        let values = timeline
            .iter()
            .map(|point| {
                point
                    .get("values")
                    .and_then(|values| values.at(0))
                    .and_then(|value| value.get("extracted_value"))
                    .filter(|value| value.as_f64().is_some())
                    .cloned()
                    .ok_or_else(|| Error::Tool("a trend point has no value".into()))
            })
            .collect::<Result<Vec<PyJson>>>()?;
        let stats = Stats::of(&values)?;

        let related = self.engine.search(&[("data_type", "RELATED_QUERIES"), ("q", query)]).await?;
        let related = related.get("related_queries");
        let queries = |kind: &str| -> Vec<String> {
            related
                .and_then(|r| r.get(kind))
                .and_then(PyJson::as_list)
                .unwrap_or_default()
                .iter()
                .map(|r| r.get("query").map(PyJson::py_str).unwrap_or_else(|| "None".into()))
                .collect()
        };
        let trend_values: Vec<String> = values.iter().map(PyJson::py_str).collect();
        let doc = format!(
            "Query: {query}\nDate From: {} {}, {}\nDate To: {} {} {}\nMin Value: {}\n\
             Max Value: {}\nAverage Value: {}\nPercent Change: {}%\nTrend values: {}\n\
             Rising Related Queries: {}\nTop Related Queries: {}",
            part(&start_date, 0)?,
            part(&start_date, 1)?,
            start_date.last().cloned().unwrap_or_default(),
            part(&end_date, 0)?,
            part(&end_date, 3)?,
            end_date.last().cloned().unwrap_or_default(),
            stats.min.py_str(),
            stats.max.py_str(),
            py_float(stats.average),
            py_float(stats.percent_change),
            trend_values.join(", "),
            queries("rising").join(", "),
            queries("top").join(", "),
        );
        Ok(self.engine.redact(doc))
    }
}

/// The words of a timeline point's `date`, as Python's `str.split()`.
fn words(point: &PyJson) -> Result<Vec<String>> {
    let date = point
        .get("date")
        .and_then(PyJson::as_str)
        .ok_or_else(|| Error::Tool("a trend point has no date".into()))?;
    Ok(date.split_whitespace().map(str::to_owned).collect())
}

/// The figures of the summary, computed as Python does.
struct Stats {
    min: PyJson,
    max: PyJson,
    average: f64,
    percent_change: f64,
}

impl Stats {
    fn of(values: &[PyJson]) -> Result<Self> {
        let number = |value: &PyJson| value.as_f64().unwrap_or_default();
        let (Some(first), Some(last)) = (values.first(), values.last()) else {
            return Err(Error::Tool("the trend has no values".into()));
        };
        // `min` and `max` keep the first of equal values, and their type.
        let mut min = first;
        let mut max = first;
        for value in values {
            if number(value) < number(min) {
                min = value;
            }
            if number(value) > number(max) {
                max = value;
            }
        }
        let all_ints = values.iter().all(|v| matches!(v, PyJson::Int(_)));
        let sum = if all_ints {
            #[allow(clippy::cast_precision_loss)]
            let sum =
                values.iter().map(|v| if let PyJson::Int(n) = v { *n } else { 0 }).sum::<i128>()
                    as f64;
            sum
        } else {
            values.iter().map(number).sum()
        };
        #[allow(clippy::cast_precision_loss)]
        let average = sum / values.len() as f64;
        let (first, last) = (number(first), number(last));
        let percent_change =
            if first == 0.0 { (last - first) / 1.0 * 1.0 } else { (last - first) / first * 100.0 };
        Ok(Self { min: min.clone(), max: max.clone(), average, percent_change })
    }
}

query_run_tool!(
    /// Summarizes Google Trends, like `GoogleTrendsQueryRun` of LangChain
    /// Python (name `google_trends`).
    GoogleTrendsQueryRun,
    GoogleTrendsAPIWrapper,
    "google_trends",
    "A wrapper around Google Trends Search. Useful for when you need to get information \
     aboutgoogle search trends from Google TrendsInput should be a search query."
);
