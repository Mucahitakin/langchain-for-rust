//! The parts of docling-core's `DoclingDocument` (schema 1.13.0) the
//! Markdown export reads, loaded from the document's JSON the way pydantic
//! validates it: the item types chosen by `label`, defaults, the
//! `mode="before"` migrations (`transform_to_content_layer`,
//! `_migrate_legacy_inline_separators`), the migration of deprecated
//! picture and table `annotations` into `meta`, the version check and the
//! repair of list items outside a list (`validate_misplaced_list_items`).

use std::collections::{HashMap, HashSet};

use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};

use super::pyfmt;

/// The minor version of the schema this port reads (`CURRENT_VERSION`
/// 1.13.0).
const CURRENT_MINOR: u64 = 13;

/// The minor version from which inline runs carry their own whitespace
/// (`INLINE_WHITESPACE_CONTRACT_VERSION` 1.11.0).
const INLINE_WHITESPACE_MINOR: u64 = 11;

/// Labels of plain `TextItem`s.
const TEXT_LABELS: &[&str] = &[
    "caption",
    "checkbox_selected",
    "checkbox_unselected",
    "footnote",
    "page_footer",
    "page_header",
    "paragraph",
    "reference",
    "text",
    "empty_value",
    "field_key",
    "field_hint",
    "marker",
    "handwritten_text",
];

/// `GroupLabel` values.
const GROUP_LABELS: &[&str] = &[
    "unspecified",
    "list",
    "ordered_list",
    "chapter",
    "section",
    "sheet",
    "slide",
    "form_area",
    "key_value_area",
    "comment_section",
    "inline",
    "picture_area",
];

/// `CodeLanguageLabel` members as (name, value).
const CODE_LANGUAGES: &[(&str, &str)] = &[
    ("ADA", "Ada"),
    ("AWK", "Awk"),
    ("BASH", "Bash"),
    ("BC", "bc"),
    ("C", "C"),
    ("C_SHARP", "C#"),
    ("C_PLUS_PLUS", "C++"),
    ("CMAKE", "CMake"),
    ("COBOL", "COBOL"),
    ("CSS", "CSS"),
    ("CEYLON", "Ceylon"),
    ("CLOJURE", "Clojure"),
    ("CRYSTAL", "Crystal"),
    ("CUDA", "Cuda"),
    ("CYTHON", "Cython"),
    ("D", "D"),
    ("DART", "Dart"),
    ("DC", "dc"),
    ("DOCKERFILE", "Dockerfile"),
    ("DOCLANG", "DocLang"),
    ("ELIXIR", "Elixir"),
    ("ERLANG", "Erlang"),
    ("FORTRAN", "FORTRAN"),
    ("FORTH", "Forth"),
    ("GO", "Go"),
    ("HTML", "HTML"),
    ("HASKELL", "Haskell"),
    ("HAXE", "Haxe"),
    ("JAVA", "Java"),
    ("JAVASCRIPT", "JavaScript"),
    ("JSON", "JSON"),
    ("JULIA", "Julia"),
    ("KOTLIN", "Kotlin"),
    ("LATEX", "Latex"),
    ("LISP", "Lisp"),
    ("LUA", "Lua"),
    ("MATLAB", "Matlab"),
    ("MOONSCRIPT", "MoonScript"),
    ("NIM", "Nim"),
    ("OCAML", "OCaml"),
    ("OBJECTIVEC", "ObjectiveC"),
    ("OCTAVE", "Octave"),
    ("PHP", "PHP"),
    ("PASCAL", "Pascal"),
    ("PERL", "Perl"),
    ("PROLOG", "Prolog"),
    ("PYTHON", "Python"),
    ("RACKET", "Racket"),
    ("RUBY", "Ruby"),
    ("RUST", "Rust"),
    ("SML", "SML"),
    ("SQL", "SQL"),
    ("SCALA", "Scala"),
    ("SCHEME", "Scheme"),
    ("SWIFT", "Swift"),
    ("TIKZ", "Tikz"),
    ("TYPESCRIPT", "TypeScript"),
    ("UNKNOWN", "unknown"),
    ("VISUALBASIC", "VisualBasic"),
    ("XML", "XML"),
    ("YAML", "YAML"),
];

/// `HumanLanguageLabel` values (each member's name is the value in upper
/// case).
const HUMAN_LANGUAGES: &str = "aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs ca ce ch co cr \
cs cu cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi ho hr ht hu hy hz ia \
id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi \
mk ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru rw sa sc sd se \
sg sh si sk sl sm sn so sq sr ss st su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo \
xh yi yo za zh zu";

/// The item lists of a document, in the order pydantic checks unique refs.
const COLLECTIONS: &[&str] = &[
    "groups",
    "texts",
    "pictures",
    "tables",
    "key_value_items",
    "form_items",
    "field_regions",
    "field_items",
    "tracks",
];

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::Parse(format!("invalid DoclingDocument: {msg}"))
}

/// `ContentLayer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layer {
    /// Main content.
    Body,
    /// Page headers, footers and the like.
    Furniture,
    /// Watermarks and the like.
    Background,
    /// Hidden text.
    Invisible,
    /// Notes.
    Notes,
}

/// The kind of a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupKind {
    /// `GroupItem`.
    Plain,
    /// `ListGroup`.
    List,
    /// `InlineGroup`.
    Inline,
}

/// `Script` of `Formatting`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Script {
    /// Baseline.
    Baseline,
    /// Subscript.
    Sub,
    /// Superscript.
    Super,
}

/// `Formatting`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Formatting {
    pub(crate) bold: bool,
    pub(crate) italic: bool,
    pub(crate) underline: bool,
    pub(crate) strikethrough: bool,
    pub(crate) script: Script,
}

/// A hyperlink: `AnyUrl` (its `str()`) or `Path` (its `as_posix()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Hyperlink {
    /// A URL as pydantic-core serializes it.
    Url(String),
    /// A POSIX path.
    Path(String),
}

impl Hyperlink {
    /// `hyperlink_uri`.
    pub(crate) fn uri(&self) -> &str {
        match self {
            Self::Url(s) | Self::Path(s) => s,
        }
    }
}

/// The subclass of a text item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TextSub {
    /// `TextItem`.
    Plain,
    /// `TitleItem`.
    Title,
    /// `SectionHeaderItem`.
    Section {
        /// Heading level (1-100).
        level: i64,
    },
    /// `ListItem`.
    ListItem {
        /// Whether the item is enumerated.
        enumerated: bool,
        /// The original marker.
        marker: String,
    },
    /// `CodeItem`.
    Code {
        /// The `CodeLanguageLabel` value.
        language: String,
    },
    /// `FormulaItem`.
    Formula,
    /// `FieldHeadingItem`.
    FieldHeading,
    /// `FieldValueItem`.
    FieldValue,
}

/// The fields of a `TextItem`.
#[derive(Debug, Clone)]
pub(crate) struct TextData {
    pub(crate) orig: String,
    pub(crate) text: String,
    pub(crate) formatting: Option<Formatting>,
    pub(crate) hyperlink: Option<Hyperlink>,
    pub(crate) sub: TextSub,
}

/// The fields of a `FloatingItem`.
#[derive(Debug, Clone, Default)]
pub(crate) struct Floating {
    pub(crate) captions: Vec<String>,
    pub(crate) footnotes: Vec<String>,
    pub(crate) has_image: bool,
}

/// A `TableCell` or `RichTableCell`.
#[derive(Debug, Clone)]
pub(crate) struct Cell {
    pub(crate) start_row: i64,
    pub(crate) end_row: i64,
    pub(crate) start_col: i64,
    pub(crate) end_col: i64,
    pub(crate) text: String,
    pub(crate) column_header: bool,
    /// The `ref` of a `RichTableCell`.
    pub(crate) rich_ref: Option<String>,
}

/// `TableData`.
#[derive(Debug, Clone, Default)]
pub(crate) struct TableData {
    pub(crate) cells: Vec<Cell>,
    pub(crate) num_rows: i64,
    pub(crate) num_cols: i64,
}

impl TableData {
    /// `TableData.grid`.
    pub(crate) fn grid(&self) -> Vec<Vec<Cell>> {
        let rows = usize::try_from(self.num_rows.max(0)).unwrap_or(0);
        let cols = usize::try_from(self.num_cols.max(0)).unwrap_or(0);
        let mut grid: Vec<Vec<Option<usize>>> = vec![vec![None; cols]; rows];
        let clamp = |v: i64, max: usize| usize::try_from(v.max(0)).unwrap_or(0).min(max);
        for (k, cell) in self.cells.iter().enumerate() {
            for row in
                grid.iter_mut().take(clamp(cell.end_row, rows)).skip(clamp(cell.start_row, rows))
            {
                for slot in
                    row.iter_mut().take(clamp(cell.end_col, cols)).skip(clamp(cell.start_col, cols))
                {
                    *slot = Some(k);
                }
            }
        }
        grid.iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, slot)| match slot {
                        Some(k) => self.cells[*k].clone(),
                        None => Cell {
                            start_row: i64::try_from(i).unwrap_or(i64::MAX),
                            end_row: i64::try_from(i + 1).unwrap_or(i64::MAX),
                            start_col: i64::try_from(j).unwrap_or(i64::MAX),
                            end_col: i64::try_from(j + 1).unwrap_or(i64::MAX),
                            text: String::new(),
                            column_header: false,
                            rich_ref: None,
                        },
                    })
                    .collect()
            })
            .collect()
    }

    /// `TableData._count_column_header_rows`.
    pub(crate) fn count_column_header_rows(&self, grid: &[Vec<Cell>]) -> usize {
        let first_col = self.cells.iter().map(|c| c.start_col).min().unwrap_or(0);
        let row_i = |i: usize| i64::try_from(i).unwrap_or(i64::MAX);
        let leading_col_flagged_below = grid.iter().enumerate().skip(1).any(|(i, row)| {
            row.iter()
                .any(|c| c.column_header && c.start_col == first_col && c.start_row == row_i(i))
        });
        let mut num_headers = 0;
        for (i, row) in grid.iter().enumerate() {
            let starting: Vec<&Cell> = row.iter().filter(|c| c.start_row == row_i(i)).collect();
            let carries_body_text = (i > 0 || leading_col_flagged_below)
                && starting.iter().any(|c| {
                    !c.column_header
                        && !pyfmt::strip(&c.text).is_empty()
                        && c.start_col != first_col
                });
            if !starting.iter().any(|c| c.column_header) || carries_body_text {
                break;
            }
            num_headers += 1;
        }
        num_headers
    }
}

/// A meta field value as the Markdown meta serializer reads it.
#[derive(Debug, Clone)]
pub(crate) enum MetaValue {
    /// `SummaryMetaField`/`DescriptionMetaField`: its `text`.
    Text(String),
    /// `KeywordsMetaField`/`TopicsMetaField`: its `values`.
    Values(Vec<String>),
    /// `PictureClassificationMetaField`: the class of its main prediction.
    Classification(String),
    /// `MoleculeMetaField`: its `smi`.
    Molecule(String),
    /// `TabularChartMetaField`: its `chart_data`.
    TabularChart(TableData),
    /// Any other model: its `str()`.
    Model(String),
    /// A custom (extra) field: its JSON value.
    Extra(Value),
}

/// The meta of an item: its set fields in the order the meta class declares
/// them, then its custom fields.
#[derive(Debug, Clone, Default)]
pub(crate) struct Meta {
    pub(crate) fields: Vec<(String, MetaValue)>,
}

impl Meta {
    fn has(&self, name: &str) -> bool {
        self.fields.iter().any(|(k, _)| k == name)
    }

    /// Sets a declared field, keeping the declared order.
    fn set_declared(&mut self, class: MetaClass, name: &str, value: MetaValue) {
        let order = class.fields();
        let pos_of = |k: &str| order.iter().position(|f| *f == k);
        let my_pos = pos_of(name).unwrap_or(usize::MAX);
        let at = self
            .fields
            .iter()
            .position(|(k, _)| pos_of(k).is_none_or(|p| p > my_pos))
            .unwrap_or(self.fields.len());
        self.fields.insert(at, (name.to_owned(), value));
    }
}

/// The meta model class of an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetaClass {
    /// `BaseMeta`.
    Base,
    /// `FloatingMeta`.
    Floating,
    /// `PictureMeta`.
    Picture,
}

impl MetaClass {
    fn fields(self) -> &'static [&'static str] {
        const PICTURE: &[&str] = &[
            "summary",
            "language",
            "entities",
            "keywords",
            "topics",
            "description",
            "classification",
            "molecule",
            "tabular_chart",
            "code",
        ];
        match self {
            Self::Base => &PICTURE[..5],
            Self::Floating => &PICTURE[..6],
            Self::Picture => PICTURE,
        }
    }
}

/// The kind of a node.
#[derive(Debug, Clone)]
pub(crate) enum Kind {
    /// A group.
    Group(GroupKind),
    /// A text item.
    Text(TextData),
    /// `PictureItem`.
    Picture,
    /// `TableItem`.
    Table(TableData),
    /// `KeyValueItem`.
    KeyValue,
    /// `FormItem`.
    Form,
    /// `FieldRegionItem`.
    FieldRegion,
    /// `FieldItem`.
    FieldItem,
    /// `TrackItem`.
    Track,
}

/// A node of the document tree.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) self_ref: String,
    pub(crate) parent: Option<String>,
    pub(crate) children: Vec<String>,
    pub(crate) layer: Layer,
    pub(crate) meta: Option<Meta>,
    /// The `DocItemLabel` of a `DocItem`; `None` for groups.
    pub(crate) label: Option<String>,
    pub(crate) prov: Vec<Value>,
    /// The fields of a `FloatingItem`.
    pub(crate) floating: Option<Floating>,
    pub(crate) kind: Kind,
}

impl Node {
    /// The text fields of a `TextItem`.
    pub(crate) fn text(&self) -> Option<&TextData> {
        match &self.kind {
            Kind::Text(t) => Some(t),
            _ => None,
        }
    }

    /// Whether the node is a group of `kind`.
    pub(crate) fn is_group(&self, kind: GroupKind) -> bool {
        matches!(self.kind, Kind::Group(k) if k == kind)
    }

    /// Whether the node is a `GroupItem`.
    pub(crate) fn is_any_group(&self) -> bool {
        matches!(self.kind, Kind::Group(_))
    }
}

/// A `DoclingDocument`.
#[derive(Debug, Clone)]
pub(crate) struct Doc {
    pub(crate) nodes: Vec<Node>,
    pub(crate) body: usize,
    furniture: usize,
    collections: HashMap<&'static str, Vec<usize>>,
}

impl Doc {
    /// `RefItem.resolve`.
    pub(crate) fn resolve(&self, cref: &str) -> Result<usize> {
        let parts: Vec<&str> = cref.split('/').collect();
        match parts.as_slice() {
            [_, "body"] => Ok(self.body),
            [_, "furniture"] => Ok(self.furniture),
            [_, path, index] => {
                let index: usize =
                    index.parse().map_err(|_| bad(format!("bad reference {cref}")))?;
                self.collections
                    .get(path)
                    .and_then(|items| items.get(index))
                    .copied()
                    .ok_or_else(|| bad(format!("reference {cref} does not resolve")))
            }
            _ => Err(bad(format!("reference {cref} does not resolve"))),
        }
    }

    /// The nodes of a collection (`doc.tables`, ...).
    pub(crate) fn collection(&self, name: &str) -> &[usize] {
        self.collections.get(name).map_or(&[], Vec::as_slice)
    }

    /// `ListGroup.first_item_is_enumerated`.
    pub(crate) fn first_item_is_enumerated(&self, list: usize) -> Result<bool> {
        let Some(first) = self.nodes[list].children.first() else { return Ok(false) };
        let first = self.resolve(first)?;
        Ok(matches!(
            self.nodes[first].text().map(|t| &t.sub),
            Some(TextSub::ListItem { enumerated: true, .. })
        ))
    }

    /// `doc.iterate_items(root, with_groups, traverse_pictures,
    /// included_content_layers)`, as (node, level) pairs.
    pub(crate) fn iterate_items(
        &self,
        root: Option<usize>,
        with_groups: bool,
        traverse_pictures: bool,
        layers: &[Layer],
    ) -> Result<Vec<(usize, usize)>> {
        let mut out = Vec::new();
        self.iterate_into(
            root.unwrap_or(self.body),
            with_groups,
            traverse_pictures,
            layers,
            0,
            &mut out,
        )?;
        Ok(out)
    }

    fn iterate_into(
        &self,
        root: usize,
        with_groups: bool,
        traverse_pictures: bool,
        layers: &[Layer],
        level: usize,
        out: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        if level > 1000 {
            return Err(bad("maximum recursion depth exceeded"));
        }
        let node = &self.nodes[root];
        if (!node.is_any_group() || with_groups) && layers.contains(&node.layer) {
            out.push((root, level));
        }
        let is_picture = matches!(node.kind, Kind::Picture);
        let captions: &[String] = node.floating.as_ref().map_or(&[], |f| f.captions.as_slice());
        for child in &node.children {
            let child = self.resolve(child)?;
            if is_picture && !traverse_pictures && !captions.contains(&self.nodes[child].self_ref) {
                continue;
            }
            self.iterate_into(child, with_groups, traverse_pictures, layers, level + 1, out)?;
        }
        Ok(())
    }
}

/// All content layers.
pub(crate) const ALL_LAYERS: &[Layer] =
    &[Layer::Body, Layer::Furniture, Layer::Background, Layer::Invisible, Layer::Notes];

// ----------------------------------------------------------------------------
// loading
// ----------------------------------------------------------------------------

/// Major and minor of a schema version string matching `VERSION_PATTERN`.
fn version_parts(version: &str) -> Option<(u64, u64)> {
    let core = version.split(['-', '+']).next()?;
    let nums: Vec<&str> = core.split('.').collect();
    if nums.len() != 3 {
        return None;
    }
    let mut out = Vec::with_capacity(3);
    for n in nums {
        if n.is_empty()
            || !n.bytes().all(|b| b.is_ascii_digit())
            || (n.len() > 1 && n.starts_with('0'))
        {
            return None;
        }
        out.push(n.parse::<u64>().ok()?);
    }
    Some((out[0], out[1]))
}

/// Loads a `DoclingDocument` from its JSON.
pub(crate) fn load(value: &Value) -> Result<Doc> {
    let mut data = value.as_object().cloned().ok_or_else(|| bad("not a JSON object"))?;
    let version = match data.get("version") {
        None => None,
        Some(Value::String(v)) => Some(v.clone()),
        Some(_) => return Err(bad("version must be a string")),
    };
    if let Some(v) = &version {
        match version_parts(v) {
            Some((1, minor)) if minor <= CURRENT_MINOR => {}
            _ => {
                return Err(bad(format!(
                    "Doc version {v} incompatible with SDK schema version 1.13.0"
                )));
            }
        }
        if v == "1.0.0"
            && let Some(Value::Array(texts)) = data.get_mut("texts")
        {
            for t in texts.iter_mut().filter_map(Value::as_object_mut) {
                if matches!(
                    t.get("label").and_then(Value::as_str),
                    Some("page_header" | "page_footer")
                ) {
                    t.insert("content_layer".into(), json!("furniture"));
                }
            }
        }
        if version_parts(v)
            .is_some_and(|(major, minor)| (major, minor) < (1, INLINE_WHITESPACE_MINOR))
        {
            migrate_legacy_inline_separators(&mut data);
        }
    }
    if !data.get("name").is_some_and(Value::is_string) {
        return Err(bad("name is required"));
    }

    let mut nodes = Vec::new();
    let body = match data.get("body") {
        Some(v) => parse_group_node(v, true)?,
        None => default_root("#/body", Layer::Body),
    };
    nodes.push(body);
    let furniture = match data.get("furniture") {
        Some(v) => parse_group_node(v, true)?,
        None => default_root("#/furniture", Layer::Furniture),
    };
    nodes.push(furniture);
    let mut collections: HashMap<&'static str, Vec<usize>> = HashMap::new();
    for name in COLLECTIONS {
        let items = match data.get(*name) {
            None | Some(Value::Null) => continue,
            Some(Value::Array(items)) => items,
            Some(_) => return Err(bad(format!("{name} must be a list"))),
        };
        let mut idxs = Vec::with_capacity(items.len());
        for item in items {
            let node = match *name {
                "groups" => parse_group_node(item, false)?,
                "texts" => parse_text_node(item)?,
                "pictures" => parse_picture_node(item)?,
                "tables" => parse_table_node(item)?,
                "key_value_items" => {
                    parse_doc_node(item, &["key_value_region"], Kind::KeyValue, true)?
                }
                "form_items" => parse_doc_node(item, &["form"], Kind::Form, true)?,
                "field_regions" => {
                    parse_doc_node(item, &["field_region"], Kind::FieldRegion, false)?
                }
                "field_items" => parse_doc_node(item, &["field_item"], Kind::FieldItem, false)?,
                _ => parse_doc_node(item, &["track"], Kind::Track, true)?,
            };
            idxs.push(nodes.len());
            nodes.push(node);
        }
        collections.insert(name, idxs);
    }
    let mut seen = HashSet::new();
    for name in COLLECTIONS {
        for idx in collections.get(name).into_iter().flatten() {
            if !seen.insert(nodes[*idx].self_ref.clone()) {
                return Err(bad(format!("Duplicate ref: {}", nodes[*idx].self_ref)));
            }
        }
    }
    let mut doc = Doc { nodes, body: 0, furniture: 1, collections };
    for idx in doc.collection("field_items").to_vec() {
        let mut keys = 0;
        for child in &doc.nodes[idx].children {
            if doc.nodes[doc.resolve(child)?].label.as_deref() == Some("field_key") {
                keys += 1;
            }
        }
        if keys > 1 {
            return Err(bad(format!(
                "Field item {} has {keys} keys, at most one is allowed",
                doc.nodes[idx].self_ref
            )));
        }
    }
    fix_misplaced_list_items(&mut doc)?;
    Ok(doc)
}

/// `validate_misplaced_list_items`: list items outside a list group get a
/// new list group, successive ones sharing one.
fn fix_misplaced_list_items(doc: &mut Doc) -> Result<()> {
    let mut misplaced: Vec<Vec<usize>> = Vec::new();
    let mut prev: Option<usize> = None;
    for (idx, _) in doc.iterate_items(None, true, true, ALL_LAYERS)? {
        let node = &doc.nodes[idx];
        if matches!(node.text().map(|t| &t.sub), Some(TextSub::ListItem { .. })) {
            let outside = match &node.parent {
                None => true,
                Some(p) => !doc.nodes[doc.resolve(p)?].is_group(GroupKind::List),
            };
            if outside {
                let continuing = match prev {
                    Some(p)
                        if matches!(
                            doc.nodes[p].text().map(|t| &t.sub),
                            Some(TextSub::ListItem { .. })
                        ) =>
                    {
                        match &doc.nodes[p].parent {
                            None => true,
                            Some(pp) => doc.resolve(pp)? == doc.body,
                        }
                    }
                    _ => false,
                };
                match misplaced.last_mut() {
                    Some(last) if continuing => last.push(idx),
                    _ => misplaced.push(vec![idx]),
                }
            }
        }
        prev = Some(idx);
    }
    for items in misplaced.iter().rev() {
        let first = items[0];
        let parent_ref = doc.nodes[first]
            .parent
            .clone()
            .ok_or_else(|| bad("Could not insert a list group: no parent"))?;
        let parent = doc.resolve(&parent_ref)?;
        let first_ref = doc.nodes[first].self_ref.clone();
        let pos = doc.nodes[parent]
            .children
            .iter()
            .position(|c| *c == first_ref)
            .ok_or_else(|| bad(format!("Could not insert at {first_ref}")))?;
        let groups = doc.collections.entry("groups").or_default();
        let group_ref = format!("#/groups/{}", groups.len());
        let group_idx = doc.nodes.len();
        groups.push(group_idx);
        doc.nodes.push(Node {
            self_ref: group_ref.clone(),
            parent: Some(doc.nodes[parent].self_ref.clone()),
            children: Vec::new(),
            layer: Layer::Body,
            meta: None,
            label: None,
            prov: Vec::new(),
            floating: None,
            kind: Kind::Group(GroupKind::List),
        });
        doc.nodes[parent].children.insert(pos, group_ref.clone());
        for li in items {
            let li_ref = doc.nodes[*li].self_ref.clone();
            let old_parent =
                doc.nodes[*li].parent.clone().ok_or_else(|| bad("Can not move the root"))?;
            let old_parent = doc.resolve(&old_parent)?;
            if let Some(p) = doc.nodes[old_parent].children.iter().position(|c| *c == li_ref) {
                doc.nodes[old_parent].children.remove(p);
            }
            doc.nodes[group_idx].children.push(li_ref);
            doc.nodes[*li].parent = Some(group_ref.clone());
        }
    }
    Ok(())
}

/// `_migrate_legacy_inline_separators`, for documents before schema 1.11.
fn migrate_legacy_inline_separators(data: &mut Map<String, Value>) {
    let (Some(Value::Array(texts)), Some(Value::Array(groups))) =
        (data.get("texts"), data.get("groups"))
    else {
        return;
    };
    let mut texts = texts.clone();
    let mut groups = groups.clone();

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Coll {
        Texts,
        Groups,
    }
    fn resolve(child: &Value, texts: &[Value], groups: &[Value]) -> Option<(Coll, usize)> {
        let obj = child.as_object()?;
        let r = obj
            .get("$ref")
            .filter(|v| !pyfmt::json_falsy(v))
            .or_else(|| obj.get("cref"))?
            .as_str()?;
        for (prefix, coll, items) in
            [("#/texts/", Coll::Texts, texts), ("#/groups/", Coll::Groups, groups)]
        {
            if let Some(index) = r.strip_prefix(prefix) {
                let index: usize = index.parse().ok()?;
                return items.get(index).filter(|v| v.is_object()).map(|_| (coll, index));
            }
        }
        None
    }
    fn get<'a>(at: (Coll, usize), texts: &'a [Value], groups: &'a [Value]) -> &'a Value {
        match at.0 {
            Coll::Texts => &texts[at.1],
            Coll::Groups => &groups[at.1],
        }
    }
    fn renders_text(
        at: (Coll, usize),
        texts: &[Value],
        groups: &[Value],
        seen: &mut HashSet<(Coll, usize)>,
    ) -> bool {
        if !seen.insert(at) {
            return false;
        }
        let item = get(at, texts, groups);
        if item.get("text").and_then(Value::as_str).is_some_and(|t| !t.is_empty()) {
            return true;
        }
        let Some(children) = item.get("children").and_then(Value::as_array) else { return false };
        children.iter().any(|c| {
            resolve(c, texts, groups).is_some_and(|sub| renders_text(sub, texts, groups, seen))
        })
    }
    fn carries_separator(run: &Value) -> bool {
        run.get("text").and_then(Value::as_str).is_some_and(|t| !t.is_empty())
            && !matches!(run.get("label").and_then(Value::as_str), Some("code" | "formula"))
    }
    fn text_mut<'a>(
        at: (Coll, usize),
        texts: &'a mut [Value],
        groups: &'a mut [Value],
    ) -> Option<&'a mut Map<String, Value>> {
        match at.0 {
            Coll::Texts => texts[at.1].as_object_mut(),
            Coll::Groups => groups[at.1].as_object_mut(),
        }
    }

    for gi in 0..groups.len() {
        let Some(group) = groups[gi].as_object() else { continue };
        if group.get("label").and_then(Value::as_str) != Some("inline") {
            continue;
        }
        let Some(children) = group.get("children").and_then(Value::as_array).cloned() else {
            continue;
        };
        let group_ref = group.get("self_ref").cloned().unwrap_or(Value::Null);
        let group_layer = group.get("content_layer").cloned().unwrap_or_else(|| json!("body"));
        let runs: Vec<(usize, (Coll, usize))> = children
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let run = resolve(c, &texts, &groups)?;
                renders_text(run, &texts, &groups, &mut HashSet::new()).then_some((i, run))
            })
            .collect();
        let mut standalone: Vec<(usize, Value)> = Vec::new();
        for pair in runs.windows(2) {
            let ((idx, run), (nxt_idx, nxt)) = (pair[0], pair[1]);
            let empty = children[idx + 1..nxt_idx].iter().find_map(|c| {
                let at = resolve(c, &texts, &groups)?;
                let between = get(at, &texts, &groups);
                (between.get("text") == Some(&json!(""))
                    && between.get("label") == Some(&json!("text"))
                    && between.get("children").is_none_or(pyfmt::json_falsy))
                .then_some(at)
            });
            if carries_separator(get(run, &texts, &groups)) {
                if let Some(obj) = text_mut(run, &mut texts, &mut groups) {
                    let t =
                        format!("{} ", obj.get("text").and_then(Value::as_str).unwrap_or_default());
                    obj.insert("text".into(), Value::String(t));
                }
            } else if carries_separator(get(nxt, &texts, &groups)) {
                if let Some(obj) = text_mut(nxt, &mut texts, &mut groups) {
                    let t =
                        format!(" {}", obj.get("text").and_then(Value::as_str).unwrap_or_default());
                    obj.insert("text".into(), Value::String(t));
                }
            } else if let Some(at) = empty {
                if let Some(obj) = text_mut(at, &mut texts, &mut groups) {
                    obj.insert("text".into(), json!(" "));
                }
            } else {
                let prov_of = |v: &Value, last: bool| -> Value {
                    let p = v.get("prov").and_then(Value::as_array).filter(|p| !p.is_empty());
                    p.and_then(|p| if last { p.last() } else { p.first() })
                        .cloned()
                        .unwrap_or(Value::Null)
                };
                let left = prov_of(get(run, &texts, &groups), true);
                let right = prov_of(get(nxt, &texts, &groups), false);
                let same_page = match (left.as_object(), right.as_object()) {
                    (Some(l), Some(r)) => l.get("page_no") == r.get("page_no"),
                    _ => false,
                };
                let prov = match left {
                    Value::Object(mut l) if same_page => {
                        l.insert("charspan".into(), json!([0, 1]));
                        json!([Value::Object(l)])
                    }
                    _ => json!([]),
                };
                standalone.push((nxt_idx, prov));
            }
        }
        for (shift, (insert_at, prov)) in standalone.into_iter().enumerate() {
            let r = format!("#/texts/{}", texts.len());
            texts.push(json!({
                "self_ref": r, "parent": {"$ref": group_ref}, "label": "text", "prov": prov,
                "orig": " ", "text": " ", "children": [], "content_layer": group_layer,
            }));
            if let Some(Value::Array(ch)) = groups[gi].get_mut("children") {
                let at = (insert_at + shift).min(ch.len());
                ch.insert(at, json!({"$ref": r}));
            }
        }
    }
    data.insert("texts".into(), Value::Array(texts));
    data.insert("groups".into(), Value::Array(groups));
}

fn default_root(self_ref: &str, layer: Layer) -> Node {
    Node {
        self_ref: self_ref.into(),
        parent: None,
        children: Vec::new(),
        layer,
        meta: None,
        label: None,
        prov: Vec::new(),
        floating: None,
        kind: Kind::Group(GroupKind::Plain),
    }
}

fn obj(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or_else(|| bad("an item is not an object"))
}

/// A `RefItem` (`{"$ref": ...}` or `{"cref": ...}`).
fn parse_ref(v: &Value) -> Result<String> {
    let o = obj(v)?;
    o.get("$ref")
        .or_else(|| o.get("cref"))
        .and_then(Value::as_str)
        .filter(|s| s.starts_with('#'))
        .map(str::to_owned)
        .ok_or_else(|| bad("bad reference"))
}

fn parse_refs(o: &Map<String, Value>, key: &str) -> Result<Vec<String>> {
    match o.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => items.iter().map(parse_ref).collect(),
        Some(_) => Err(bad(format!("{key} must be a list"))),
    }
}

fn opt_str(o: &Map<String, Value>, key: &str) -> Result<Option<String>> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(bad(format!("{key} must be a string"))),
    }
}

fn req_str(o: &Map<String, Value>, key: &str) -> Result<String> {
    opt_str(o, key)?.ok_or_else(|| bad(format!("{key} is required")))
}

fn opt_bool(o: &Map<String, Value>, key: &str, default: bool) -> Result<bool> {
    match o.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(bad(format!("{key} must be a boolean"))),
    }
}

fn opt_int(o: &Map<String, Value>, key: &str) -> Result<Option<i64>> {
    match o.get(key) {
        None => Ok(None),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(i) => Ok(Some(i)),
            None => match n.as_f64() {
                Some(f) if f.fract() == 0.0 && f.abs() < 9.0e18 => Ok(Some(f as i64)),
                _ => Err(bad(format!("{key} must be an integer"))),
            },
        },
        Some(_) => Err(bad(format!("{key} must be an integer"))),
    }
}

fn parse_layer(o: &Map<String, Value>) -> Result<Layer> {
    Ok(match o.get("content_layer").and_then(Value::as_str) {
        None => Layer::Body,
        Some("body") => Layer::Body,
        Some("furniture") => Layer::Furniture,
        Some("background") => Layer::Background,
        Some("invisible") => Layer::Invisible,
        Some("notes") => Layer::Notes,
        Some(other) => return Err(bad(format!("unknown content layer {other}"))),
    })
}

/// The common `NodeItem` fields.
fn parse_node_base(o: &Map<String, Value>, class: MetaClass, kind: Kind) -> Result<Node> {
    let parent = match o.get("parent") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_ref(v)?),
    };
    let meta = match o.get("meta") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_meta(v, class)?),
    };
    Ok(Node {
        self_ref: req_str(o, "self_ref")?,
        parent,
        children: parse_refs(o, "children")?,
        layer: parse_layer(o)?,
        meta,
        label: None,
        prov: match o.get("prov") {
            Some(Value::Array(p)) => p.clone(),
            _ => Vec::new(),
        },
        floating: None,
        kind,
    })
}

fn parse_group_node(v: &Value, root: bool) -> Result<Node> {
    let o = obj(v)?;
    let label = opt_str(o, "label")?.unwrap_or_else(|| "unspecified".into());
    if !GROUP_LABELS.contains(&label.as_str()) {
        return Err(bad(format!("unknown group label {label}")));
    }
    let kind = if root {
        GroupKind::Plain
    } else {
        match label.as_str() {
            "list" | "ordered_list" => GroupKind::List,
            "inline" => GroupKind::Inline,
            _ => GroupKind::Plain,
        }
    };
    let mut node = parse_node_base(o, MetaClass::Base, Kind::Group(kind))?;
    node.prov = Vec::new();
    Ok(node)
}

fn parse_floating(o: &Map<String, Value>) -> Result<Floating> {
    Ok(Floating {
        captions: parse_refs(o, "captions")?,
        footnotes: parse_refs(o, "footnotes")?,
        has_image: o.get("image").is_some_and(|v| !v.is_null()),
    })
}

/// A `DocItem` with one of `labels` (the first is the default).
fn parse_doc_node(v: &Value, labels: &[&str], kind: Kind, floating: bool) -> Result<Node> {
    let o = obj(v)?;
    let label = opt_str(o, "label")?.unwrap_or_else(|| labels[0].to_owned());
    if !labels.contains(&label.as_str()) {
        return Err(bad(format!("unexpected label {label}")));
    }
    let class = if floating { MetaClass::Floating } else { MetaClass::Base };
    let mut node = parse_node_base(o, class, kind)?;
    node.label = Some(label);
    if floating {
        node.floating = Some(parse_floating(o)?);
    }
    Ok(node)
}

/// A string as pydantic validates `AnyUrl | Path` (left to right).
fn parse_hyperlink(s: &str) -> Hyperlink {
    if !s.is_empty()
        && let Ok(url) = url::Url::parse(s)
    {
        return Hyperlink::Url(url.as_str().to_owned());
    }
    Hyperlink::Path(posix_path(s))
}

/// `str(PurePosixPath(s))`.
fn posix_path(s: &str) -> String {
    let root = if s.starts_with("//") && !s.starts_with("///") {
        "//"
    } else if s.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let joined = parts.join("/");
    if root.is_empty() && joined.is_empty() { ".".into() } else { format!("{root}{joined}") }
}

fn parse_formatting(v: &Value) -> Result<Formatting> {
    let o = obj(v)?;
    let script = match o.get("script").and_then(Value::as_str) {
        None | Some("baseline") => Script::Baseline,
        Some("sub") => Script::Sub,
        Some("super") => Script::Super,
        Some(other) => return Err(bad(format!("unknown script {other}"))),
    };
    Ok(Formatting {
        bold: opt_bool(o, "bold", false)?,
        italic: opt_bool(o, "italic", false)?,
        underline: opt_bool(o, "underline", false)?,
        strikethrough: opt_bool(o, "strikethrough", false)?,
        script,
    })
}

fn parse_text_node(v: &Value) -> Result<Node> {
    let o = obj(v)?;
    let label = req_str(o, "label")?;
    let level = || -> Result<i64> {
        let level = opt_int(o, "level")?.unwrap_or(1);
        if (1..=100).contains(&level) {
            Ok(level)
        } else {
            Err(bad("level must be within 1 and 100"))
        }
    };
    let sub = match label.as_str() {
        "title" => TextSub::Title,
        "section_header" => TextSub::Section { level: level()? },
        "list_item" => TextSub::ListItem {
            enumerated: opt_bool(o, "enumerated", false)?,
            marker: opt_str(o, "marker")?.unwrap_or_else(|| "-".into()),
        },
        "code" => {
            let language = opt_str(o, "code_language")?.unwrap_or_else(|| "unknown".into());
            if !CODE_LANGUAGES.iter().any(|(_, v)| *v == language) {
                return Err(bad(format!("unknown code language {language}")));
            }
            TextSub::Code { language }
        }
        "formula" => TextSub::Formula,
        "field_heading" => {
            level()?;
            TextSub::FieldHeading
        }
        "field_value" => TextSub::FieldValue,
        l if TEXT_LABELS.contains(&l) => TextSub::Plain,
        other => return Err(bad(format!("unknown text label {other}"))),
    };
    let is_code = matches!(sub, TextSub::Code { .. });
    let class = if is_code { MetaClass::Floating } else { MetaClass::Base };
    let data = TextData {
        orig: req_str(o, "orig")?,
        text: req_str(o, "text")?,
        formatting: match o.get("formatting") {
            None | Some(Value::Null) => None,
            Some(f) => Some(parse_formatting(f)?),
        },
        hyperlink: opt_str(o, "hyperlink")?.map(|h| parse_hyperlink(&h)),
        sub,
    };
    let mut node = parse_node_base(o, class, Kind::Text(data))?;
    node.label = Some(label);
    if is_code {
        node.floating = Some(parse_floating(o)?);
    }
    Ok(node)
}

fn parse_table_data(v: &Value) -> Result<TableData> {
    let o = obj(v)?;
    let mut cells = Vec::new();
    if let Some(list) = o.get("table_cells") {
        for cell in list.as_array().ok_or_else(|| bad("table_cells must be a list"))? {
            let c = obj(cell)?;
            let text = match c.get("text") {
                Some(_) => req_str(c, "text")?,
                None => {
                    let token = c
                        .get("bbox")
                        .and_then(|b| b.get("token"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if token.is_empty() {
                        c.get("text_cell_bboxes")
                            .and_then(Value::as_array)
                            .map(|t| {
                                t.iter()
                                    .map(|el| el.get("token").and_then(Value::as_str).unwrap_or(""))
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            })
                            .unwrap_or_default()
                    } else {
                        token.to_owned()
                    }
                }
            };
            let idx = |k: &str| -> Result<i64> {
                let i = opt_int(c, k)?.ok_or_else(|| bad(format!("{k} is required")))?;
                if i < 0 { Err(bad(format!("{k} must be >= 0"))) } else { Ok(i) }
            };
            let cell = Cell {
                start_row: idx("start_row_offset_idx")?,
                end_row: idx("end_row_offset_idx")?,
                start_col: idx("start_col_offset_idx")?,
                end_col: idx("end_col_offset_idx")?,
                text,
                column_header: opt_bool(c, "column_header", false)?,
                rich_ref: c.get("ref").and_then(|r| parse_ref(r).ok()),
            };
            if cell.end_row < cell.start_row || cell.end_col < cell.start_col {
                return Err(bad("a table cell has an inverted offset range"));
            }
            cells.push(cell);
        }
    }
    Ok(TableData {
        cells,
        num_rows: opt_int(o, "num_rows")?.unwrap_or(0),
        num_cols: opt_int(o, "num_cols")?.unwrap_or(0),
    })
}

fn parse_table_node(v: &Value) -> Result<Node> {
    let o = obj(v)?;
    let data = parse_table_data(o.get("data").ok_or_else(|| bad("table data is required"))?)?;
    let mut node = parse_doc_node(v, &["table", "document_index"], Kind::Table(data), true)?;
    migrate_annotations(&mut node, o, MetaClass::Floating)?;
    Ok(node)
}

fn parse_picture_node(v: &Value) -> Result<Node> {
    let o = obj(v)?;
    let label = opt_str(o, "label")?.unwrap_or_else(|| "picture".into());
    if label != "picture" && label != "chart" {
        return Err(bad(format!("unexpected picture label {label}")));
    }
    let mut node = parse_node_base(o, MetaClass::Picture, Kind::Picture)?;
    node.label = Some(label);
    node.floating = Some(parse_floating(o)?);
    migrate_annotations(&mut node, o, MetaClass::Picture)?;
    Ok(node)
}

/// `_migrate_annotations_to_meta` of `PictureItem` and `TableItem`.
fn migrate_annotations(node: &mut Node, o: &Map<String, Value>, class: MetaClass) -> Result<()> {
    let Some(Value::Array(anns)) = o.get("annotations") else { return Ok(()) };
    for ann in anns {
        let a = obj(ann)?;
        let kind = req_str(a, "kind")?;
        let meta = node.meta.get_or_insert_with(Meta::default);
        let is_picture = class == MetaClass::Picture;
        match kind.as_str() {
            "classification" if is_picture => {
                if !meta.has("classification") {
                    let classes = a
                        .get("predicted_classes")
                        .and_then(Value::as_array)
                        .ok_or_else(|| bad("predicted_classes is required"))?;
                    let preds: Vec<Value> = classes
                        .iter()
                        .map(|c| json!({"class_name": c.get("class_name"), "confidence": c.get("confidence")}))
                        .collect();
                    let value = parse_classification(&json!({ "predictions": preds }))?;
                    meta.set_declared(class, "classification", value);
                }
            }
            "description" => {
                if !meta.has("description") {
                    meta.set_declared(class, "description", MetaValue::Text(req_str(a, "text")?));
                }
            }
            "molecule_data" if is_picture => {
                if !meta.has("molecule") {
                    meta.set_declared(class, "molecule", MetaValue::Molecule(req_str(a, "smi")?));
                }
            }
            "tabular_chart_data" if is_picture => {
                if !meta.has("tabular_chart") {
                    let data = parse_table_data(
                        a.get("chart_data").ok_or_else(|| bad("chart_data is required"))?,
                    )?;
                    meta.set_declared(class, "tabular_chart", MetaValue::TabularChart(data));
                }
            }
            "misc"
            | "line_chart_data"
            | "bar_chart_data"
            | "stacked_bar_chart_data"
            | "pie_chart_data"
            | "scatter_chart_data"
                if is_picture || kind == "misc" =>
            {
                let key = format!("docling_legacy__{kind}");
                if !meta.has(&key) {
                    let value = if kind == "misc" {
                        a.get("content").cloned().unwrap_or(Value::Null)
                    } else {
                        ann.clone()
                    };
                    meta.fields.push((key, MetaValue::Extra(value)));
                }
            }
            other => return Err(bad(format!("unknown annotation kind {other}"))),
        }
    }
    Ok(())
}

/// Checks the name of a custom field (`namespace__name`).
fn check_custom_name(key: &str) -> Result<()> {
    match key.split_once("__") {
        Some((ns, name)) if !ns.is_empty() && !name.is_empty() => Ok(()),
        _ => Err(bad(format!(
            "Custom meta field name must be in format 'namespace__field_name' (e.g. 'my_corp__max_size'): {key}"
        ))),
    }
}

/// A field of a model `repr`.
enum PyField<'a> {
    /// `float | None`.
    Float,
    /// `str | None`.
    OptStr,
    /// `str`.
    Str,
    /// `tuple[int, int] | None`.
    CharSpan,
    /// An enum, by class name and its (name, value) members.
    Enum(&'a str, &'a dyn Fn(&str) -> Option<String>),
    /// A required enum.
    ReqEnum(&'a str, &'a dyn Fn(&str) -> Option<String>),
}

/// `str()` of a pydantic model with `fields` read from `o`: `a=1 b='x'`,
/// with the extras after the declared fields.
fn model_args(o: &Map<String, Value>, fields: &[(&str, PyField<'_>)], sep: &str) -> Result<String> {
    let mut args = Vec::new();
    for (name, kind) in fields {
        let v = o.get(*name).unwrap_or(&Value::Null);
        let r = match (kind, v) {
            (
                PyField::Float | PyField::OptStr | PyField::CharSpan | PyField::Enum(..),
                Value::Null,
            ) => "None".into(),
            (PyField::Float, Value::Number(n)) => {
                let f = n.as_f64().ok_or_else(|| bad("bad number"))?;
                if *name == "confidence" && !(0.0..=1.0).contains(&f) {
                    return Err(bad("confidence must be within 0 and 1"));
                }
                pyfmt::repr_float(f)
            }
            (PyField::OptStr | PyField::Str, Value::String(s)) => pyfmt::repr_str(s),
            (PyField::CharSpan, Value::Array(a)) if a.len() == 2 && a.iter().all(Value::is_i64) => {
                format!("({}, {})", a[0], a[1])
            }
            (PyField::Enum(class, names) | PyField::ReqEnum(class, names), Value::String(s)) => {
                let name = names(s).ok_or_else(|| bad(format!("{s} is not a valid {class}")))?;
                format!("<{class}.{name}: {}>", pyfmt::repr_str(s))
            }
            _ => return Err(bad(format!("{name} has an unexpected value"))),
        };
        args.push(format!("{name}={r}"));
    }
    for (k, v) in o {
        if fields.iter().any(|(n, _)| n == k) {
            continue;
        }
        check_custom_name(k)?;
        args.push(format!("{k}={}", pyfmt::repr_json(v)));
    }
    Ok(args.join(sep))
}

fn human_language(s: &str) -> Option<String> {
    HUMAN_LANGUAGES.split(' ').any(|c| c == s).then(|| s.to_uppercase())
}

fn code_language(s: &str) -> Option<String> {
    CODE_LANGUAGES.iter().find(|(_, v)| *v == s).map(|(n, _)| (*n).to_owned())
}

/// Checks the extras of a model holding the declared `fields`.
fn check_extras(o: &Map<String, Value>, fields: &[&str]) -> Result<()> {
    o.keys().filter(|k| !fields.contains(&k.as_str())).try_for_each(|k| check_custom_name(k))
}

fn parse_classification(v: &Value) -> Result<MetaValue> {
    let o = obj(v)?;
    check_extras(o, &["predictions"])?;
    let preds = o.get("predictions").and_then(Value::as_array).filter(|p| !p.is_empty());
    let preds = preds.ok_or_else(|| bad("classification needs at least one prediction"))?;
    let mut best: Option<(usize, f64)> = None;
    let mut names = Vec::with_capacity(preds.len());
    for (i, p) in preds.iter().enumerate() {
        let po = obj(p)?;
        check_extras(po, &["confidence", "created_by", "class_name"])?;
        names.push(req_str(po, "class_name")?);
        if let Some(c) = po.get("confidence").and_then(Value::as_f64)
            && best.is_none_or(|(_, b)| c > b)
        {
            best = Some((i, c));
        }
    }
    Ok(MetaValue::Classification(names[best.map_or(0, |(i, _)| i)].clone()))
}

fn parse_meta(v: &Value, class: MetaClass) -> Result<Meta> {
    let o = obj(v)?;
    let mut meta = Meta::default();
    let pred = |name: &'static str, rest: &'static [&'static str]| -> Result<&Map<String, Value>> {
        let fo = obj(&o[name])?;
        let mut fields = vec!["confidence", "created_by"];
        fields.extend_from_slice(rest);
        check_extras(fo, &fields)?;
        Ok(fo)
    };
    for name in class.fields() {
        let Some(fv) = o.get(*name).filter(|v| !v.is_null()) else { continue };
        let value = match *name {
            "summary" | "description" => MetaValue::Text(req_str(pred(name, &["text"])?, "text")?),
            "language" => MetaValue::Model(model_args(
                obj(fv)?,
                &[
                    ("confidence", PyField::Float),
                    ("created_by", PyField::OptStr),
                    ("code", PyField::ReqEnum("HumanLanguageLabel", &human_language)),
                ],
                " ",
            )?),
            "entities" => {
                let eo = obj(fv)?;
                let mentions =
                    eo.get("mentions").and_then(Value::as_array).filter(|m| !m.is_empty());
                let mentions = mentions.ok_or_else(|| bad("entities need at least one mention"))?;
                let mut reprs = Vec::new();
                for m in mentions {
                    let args = model_args(
                        obj(m)?,
                        &[
                            ("confidence", PyField::Float),
                            ("created_by", PyField::OptStr),
                            ("text", PyField::Str),
                            ("orig", PyField::OptStr),
                            ("label", PyField::OptStr),
                            ("charspan", PyField::CharSpan),
                        ],
                        ", ",
                    )?;
                    reprs.push(format!("EntityMention({args})"));
                }
                let mut s = format!("mentions=[{}]", reprs.join(", "));
                for (k, v) in eo {
                    if k != "mentions" {
                        check_custom_name(k)?;
                        s.push_str(&format!(" {k}={}", pyfmt::repr_json(v)));
                    }
                }
                MetaValue::Model(s)
            }
            "keywords" | "topics" => {
                let ko = obj(fv)?;
                check_extras(ko, &["values"])?;
                let values = ko.get("values").and_then(Value::as_array).filter(|v| !v.is_empty());
                let values =
                    values.ok_or_else(|| bad(format!("{name} need at least one value")))?;
                let mut out: Vec<String> = Vec::new();
                for val in values {
                    let s = val
                        .as_str()
                        .ok_or_else(|| bad(format!("{name} values must be strings")))?;
                    if !out.iter().any(|x| x == s) {
                        out.push(s.to_owned());
                    }
                }
                MetaValue::Values(out)
            }
            "classification" => parse_classification(fv)?,
            "molecule" => MetaValue::Molecule(req_str(pred(name, &["smi"])?, "smi")?),
            "tabular_chart" => {
                let to = pred(name, &["title", "chart_data"])?;
                MetaValue::TabularChart(parse_table_data(
                    to.get("chart_data").ok_or_else(|| bad("chart_data is required"))?,
                )?)
            }
            _ => {
                if obj(fv)?.get("text").is_none_or(|t| !t.is_string()) {
                    return Err(bad("code meta needs a text"));
                }
                MetaValue::Model(model_args(
                    obj(fv)?,
                    &[
                        ("confidence", PyField::Float),
                        ("created_by", PyField::OptStr),
                        ("text", PyField::Str),
                        ("language", PyField::Enum("CodeLanguageLabel", &code_language)),
                    ],
                    " ",
                )?)
            }
        };
        meta.fields.push(((*name).to_owned(), value));
    }
    for (k, v) in o {
        if class.fields().contains(&k.as_str()) {
            continue;
        }
        check_custom_name(k)?;
        meta.fields.push((k.clone(), MetaValue::Extra(v.clone())));
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn hyperlinks_follow_pydantic() {
        assert_eq!(
            parse_hyperlink("https://Example.com"),
            Hyperlink::Url("https://example.com/".into())
        );
        assert_eq!(parse_hyperlink("mailto:a@b.c"), Hyperlink::Url("mailto:a@b.c".into()));
        assert_eq!(parse_hyperlink("docs//a/./b/"), Hyperlink::Path("docs/a/b".into()));
        assert_eq!(parse_hyperlink(""), Hyperlink::Path(".".into()));
        assert_eq!(parse_hyperlink("#frag"), Hyperlink::Path("#frag".into()));
    }

    #[test]
    fn versions_are_checked() {
        assert!(load(&json!({"name": "x", "version": "1.14.0"})).is_err());
        assert!(load(&json!({"name": "x", "version": "2.0.0"})).is_err());
        assert!(load(&json!({"name": "x", "version": "1.13.0"})).is_ok());
        assert!(load(&json!({"name": "x"})).is_ok());
    }

    #[test]
    fn meta_models_repr_like_pydantic() {
        let meta = parse_meta(
            &json!({"language": {"code": "en", "confidence": 1}, "my__x": [1, "a"]}),
            MetaClass::Base,
        )
        .unwrap();
        assert!(matches!(&meta.fields[0].1,
            MetaValue::Model(s) if s == "confidence=1.0 created_by=None code=<HumanLanguageLabel.EN: 'en'>"));
        assert_eq!(meta.fields[1].0, "my__x");
        assert!(parse_meta(&json!({"description": {"text": "d"}}), MetaClass::Base).is_err());
    }
}
