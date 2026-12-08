//! Structured query filters as MQL pre-filters, as Python's
//! `langchain_mongodb.retrievers.self_querying.MongoDBStructuredQueryTranslator`
//! writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Error, Result, VectorStore};
use mongodb::bson::{self, Bson};
use serde_json::{Map, Value};

use crate::store::MongoDBAtlasVectorSearch;

/// Translates a structured query filter into an MQL pre-filter for
/// `$vectorSearch`, like Python's `MongoDBStructuredQueryTranslator` of
/// `langchain-mongodb`: `{"attr": {"$op": value}}` for comparisons and
/// `{"$and": [...]}` or `{"$or": [...]}` for operations. A single value
/// given to `in` or `nin` is wrapped in a list, and dates
/// (`{"date": ..., "type": "date"}`) and datetimes
/// (`{"datetime": ..., "type": "datetime"}`), also inside lists, become BSON
/// dates, as Python turns them into `datetime` objects. Naive datetimes are
/// taken as UTC, as `pymongo` stores them.
///
/// Values otherwise map as `pymongo` encodes them: integers as `Int32` when
/// they fit and `Int64` otherwise, other numbers as `Double`.
///
/// The output of the community `MongoDBAtlasTranslator`, which Python's
/// generic self-query retriever picks, is the same except that it leaves
/// date dictionaries as they are.
///
/// Python passes the filter as the `pre_filter` keyword argument;
/// [`MongoDBAtlasVectorSearch::with_structured_filter`] sends it as the
/// `filter` of every `$vectorSearch`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MongoDBStructuredQueryTranslator;

impl MongoDBStructuredQueryTranslator {
    /// The comparators MongoDB pre-filters support, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 8] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::In,
        Comparator::Nin,
    ];

    /// The operators MongoDB pre-filters support, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];
}

fn invalid_date(text: &str) -> Error {
    Error::InvalidInput(format!("Invalid isoformat string: {text:?}"))
}

/// A date or ISO 8601 datetime as Python's `datetime.strptime(...,
/// "%Y-%m-%d")` or `datetime.fromisoformat` reads it, as a BSON date.
fn bson_date(text: &str, date_only: bool) -> Result<Bson> {
    let text = text.trim();
    let (date, rest) =
        if text.len() > 10 && text.is_char_boundary(10) { text.split_at(10) } else { (text, "") };
    if date_only && !rest.is_empty() {
        return Err(Error::InvalidInput(format!(
            "time data {text:?} does not match format '%Y-%m-%d'"
        )));
    }
    let mut time = rest.strip_prefix(['T', ' ']).unwrap_or(rest).to_owned();
    if rest.is_empty() {
        time = "00:00:00".into();
    } else if rest.len() == time.len() {
        return Err(invalid_date(text));
    }
    let time = time.replace('Z', "+00:00");
    let split = time.find(['+', '-']).unwrap_or(time.len());
    let (clock, offset) = time.split_at(split);
    let clock = if clock.len() == 5 { format!("{clock}:00") } else { clock.to_owned() };
    let offset = if offset.is_empty() { "Z" } else { offset };
    bson::DateTime::parse_rfc3339_str(format!("{date}T{clock}{offset}"))
        .map(Bson::DateTime)
        .map_err(|_| invalid_date(text))
}

/// A JSON value as `pymongo` encodes the Python value, with date and
/// datetime dictionaries turned into dates.
fn to_bson(value: &Value, convert_dates: bool) -> Result<Bson> {
    Ok(match value {
        Value::Null => Bson::Null,
        Value::Bool(b) => Bson::Boolean(*b),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => i32::try_from(i).map_or(Bson::Int64(i), Bson::Int32),
            (None, Some(f)) if n.is_f64() => Bson::Double(f),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "MongoDB can only handle up to 8-byte ints, got {n}"
                )));
            }
        },
        Value::String(s) => Bson::String(s.clone()),
        Value::Array(items) => {
            Bson::Array(items.iter().map(|v| to_bson(v, convert_dates)).collect::<Result<_>>()?)
        }
        Value::Object(map) => {
            if convert_dates && let Some(date) = date_value(map) {
                return date;
            }
            let mut document = bson::Document::new();
            for (key, value) in map {
                document.insert(key.clone(), to_bson(value, false)?);
            }
            Bson::Document(document)
        }
    })
}

fn date_value(map: &Map<String, Value>) -> Option<Result<Bson>> {
    match map.get("type").and_then(Value::as_str)? {
        "date" => map.get("date").and_then(Value::as_str).map(|d| bson_date(d, true)),
        "datetime" => map.get("datetime").and_then(Value::as_str).map(|d| bson_date(d, false)),
        _ => None,
    }
}

impl Visitor for MongoDBStructuredQueryTranslator {
    type Output = bson::Document;

    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&Self::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&Self::ALLOWED_OPERATORS)
    }

    fn visit_operation(&self, operation: &Operation) -> Result<bson::Document> {
        let args = operation
            .arguments
            .iter()
            .map(|argument| argument.accept(self).map(Bson::Document))
            .collect::<Result<Vec<_>>>()?;
        self.validate_operator(operation.operator)?;
        let mut document = bson::Document::new();
        document.insert(format!("${}", operation.operator), args);
        Ok(document)
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<bson::Document> {
        let list = matches!(comparison.comparator, Comparator::In | Comparator::Nin);
        let value = match &comparison.value {
            Value::Array(_) => comparison.value.clone(),
            other if list => Value::Array(vec![other.clone()]),
            other => other.clone(),
        };
        self.validate_comparator(comparison.comparator)?;
        let mut condition = bson::Document::new();
        condition.insert(format!("${}", comparison.comparator), to_bson(&value, true)?);
        let mut document = bson::Document::new();
        document.insert(comparison.attribute.clone(), condition);
        Ok(document)
    }
}

impl MongoDBAtlasVectorSearch {
    fn with_translated_filter(self, filter: &FilterDirective) -> Result<Self> {
        Ok(self.with_mql_filter(filter.accept(&MongoDBStructuredQueryTranslator)?))
    }
}

impl SelfQueryVectorStore for MongoDBAtlasVectorSearch {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&MongoDBStructuredQueryTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&MongoDBStructuredQueryTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_translated_filter(filter)?))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;
    use langchain_core::testing::HashEmbeddings;
    use mongodb::bson::doc;
    use serde_json::json;

    use super::*;

    const QUERY: &str = "What is the capital of France?";
    const T: MongoDBStructuredQueryTranslator = MongoDBStructuredQueryTranslator;

    fn compare(comparator: Comparator, attribute: &str, value: Value) -> bson::Document {
        T.visit_comparison(&Comparison::new(comparator, attribute, value)).unwrap()
    }

    #[test]
    fn visit_comparison() {
        assert_eq!(compare(Comparator::Lt, "qty", json!(20)), doc! {"qty": {"$lt": 20}});
        assert_eq!(compare(Comparator::Eq, "qty", json!(10)), doc! {"qty": {"$eq": 10}});
        assert_eq!(compare(Comparator::Ne, "name", json!("foo")), doc! {"name": {"$ne": "foo"}});
        assert_eq!(compare(Comparator::In, "name", json!("foo")), doc! {"name": {"$in": ["foo"]}});
        assert_eq!(
            compare(Comparator::Nin, "name", json!("foo")),
            doc! {"name": {"$nin": ["foo"]}}
        );
    }

    #[test]
    fn converts_dates_like_langchain_mongodb() {
        let at = |text: &str| bson::DateTime::parse_rfc3339_str(text).unwrap();
        assert_eq!(
            compare(Comparator::Gte, "day", json!({"date": "2023-09-13", "type": "date"})),
            doc! {"day": {"$gte": at("2023-09-13T00:00:00Z")}}
        );
        assert_eq!(
            compare(
                Comparator::Lt,
                "at",
                json!({"datetime": "2023-09-13T10:20:30Z", "type": "datetime"})
            ),
            doc! {"at": {"$lt": at("2023-09-13T10:20:30Z")}}
        );
        assert_eq!(
            compare(
                Comparator::Lt,
                "at",
                json!({"datetime": "2023-09-13T10:20:30+02:00", "type": "datetime"})
            ),
            doc! {"at": {"$lt": at("2023-09-13T08:20:30Z")}}
        );
        assert_eq!(
            compare(Comparator::In, "day", json!([{"date": "2023-01-02", "type": "date"}, 3])),
            doc! {"day": {"$in": [at("2023-01-02T00:00:00Z"), 3]}}
        );
        // Other dictionaries, such as GeoJSON, stay as they are.
        assert_eq!(
            compare(Comparator::Eq, "loc", json!({"type": "Point", "coordinates": [1, 2]})),
            doc! {"loc": {"$eq": {"type": "Point", "coordinates": [1, 2]}}}
        );
        let bad = json!({"date": "2023-02-30", "type": "date"});
        assert!(T.visit_comparison(&Comparison::new(Comparator::Eq, "d", bad)).is_err());
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Gte, "qty", 10).into(),
                Comparison::new(Comparator::Lte, "qty", 20).into(),
                Comparison::new(Comparator::Eq, "name", "foo").into(),
            ],
        );
        assert_eq!(
            T.visit_operation(&op).unwrap(),
            doc! {"$and": [{"qty": {"$gte": 10}}, {"qty": {"$lte": 20}}, {"name": {"$eq": "foo"}}]}
        );
        let not = Operation::new(Operator::Not, vec![]);
        assert!(T.visit_operation(&not).is_err());
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(T.visit_structured_query(&none).unwrap(), (QUERY.into(), None));

        let comp = Comparison::new(Comparator::In, "qty", json!([5, 15, 20]));
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(doc! {"qty": {"$in": [5, 15, 20]}}))
        );

        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "name", "foo").into(),
                Operation::new(
                    Operator::Or,
                    vec![
                        Comparison::new(Comparator::Gt, "qty", 6).into(),
                        Comparison::new(Comparator::Nin, "tags", json!(["bar", "foo"])).into(),
                    ],
                )
                .into(),
            ],
        );
        let query = StructuredQuery::new(QUERY, Some(op.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap().1.unwrap(),
            doc! {"$and": [
                {"name": {"$eq": "foo"}},
                {"$or": [{"qty": {"$gt": 6}}, {"tags": {"$nin": ["bar", "foo"]}}]},
            ]}
        );
    }

    #[tokio::test]
    async fn the_filter_goes_into_vector_search() {
        let options = mongodb::options::ClientOptions::builder()
            .hosts(vec![mongodb::options::ServerAddress::Tcp {
                host: "127.0.0.1".into(),
                port: Some(1),
            }])
            .build();
        let client = mongodb::Client::with_options(options).unwrap();
        let collection = client.database("db").collection("docs");
        let store = MongoDBAtlasVectorSearch::new(collection, Arc::new(HashEmbeddings::new(2)));
        let filter: FilterDirective = Comparison::new(Comparator::In, "lang", "en").into();
        let store = store.with_translated_filter(&filter).unwrap();
        let pipeline = store.search_pipeline(&[1.0, 0.0], 2, false);
        let search = pipeline[0].get_document("$vectorSearch").unwrap();
        assert_eq!(search.get_document("filter").unwrap(), &doc! {"lang": {"$in": ["en"]}});
    }
}
