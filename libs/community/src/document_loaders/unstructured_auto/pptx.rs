//! `partition_pptx` on the object model of python-pptx 1.0.2.

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::super::unstructured_elements::{
    Element, is_email_address, is_possible_narrative_text, is_possible_title, py_int,
    py_split_join, py_strip,
};
use super::docx_labels::py_float;
use super::dom::{Child, Document};
use super::html_table::{SpannedCell, htmlify, normalized};
use super::opc::{
    Flavour, Package, Part, Target, attribute_error, key_error, missing_attribute, value_error,
};

const PRESENTATION: &str =
    "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml";
const MACRO_PRESENTATION: &str = "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml";
const SLIDE: &str = "application/vnd.openxmlformats-officedocument.presentationml.slide+xml";
const LAYOUT: &str = "application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml";
const MASTER: &str = "application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml";
const PARSED: &[&str] = &[
    PRESENTATION,
    MACRO_PRESENTATION,
    SLIDE,
    LAYOUT,
    MASTER,
    "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
    "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
    "application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml",
    "application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml",
    "application/vnd.openxmlformats-officedocument.drawingml.chart+xml",
    "application/vnd.openxmlformats-package.core-properties+xml",
];
const TABLE_URI: &str = "http://schemas.openxmlformats.org/drawingml/2006/table";

fn missing_child(tag: &str) -> Error {
    Error::InvalidInput(format!("InvalidXmlError: required ``<{tag}>`` child element not present"))
}

/// The required child at the end of a path.
fn required(document: &Document, id: usize, path: &[&str]) -> Result<usize> {
    path.iter().try_fold(id, |id, tag| document.child(id, tag).ok_or_else(|| missing_child(tag)))
}

fn attribute<'a>(document: &'a Document, id: usize, name: &str) -> Result<&'a str> {
    document.attribute(id, name).ok_or_else(|| missing_attribute(name, document.tag(id)))
}

#[allow(clippy::cast_precision_loss)]
fn number(value: &str) -> Result<f64> {
    py_int(value).map(|value| value as f64)
}

/// `ST_Coordinate`: a number of EMUs, or one with a unit.
fn coordinate(value: &str) -> Result<f64> {
    if !value.contains(['i', 'm', 'p']) {
        return number(value);
    }
    let split = value.char_indices().rev().nth(1).map_or(0, |(i, _)| i);
    let (amount, unit) = value.split_at(split);
    let amount = py_float(amount)?;
    let factor = match unit {
        "mm" => 36_000.0,
        "cm" => 360_000.0,
        "in" => 914_400.0,
        "pt" => 12_700.0,
        "pc" | "pi" => 152_400.0,
        unit => return Err(key_error(format!("'{unit}'"))),
    };
    let value = amount * factor;
    if !value.is_finite() {
        return Err(value_error("cannot convert float to integer"));
    }
    Ok(value.round_ties_even())
}

/// `XsdBoolean`
fn boolean(document: &Document, id: usize, name: &str) -> Result<bool> {
    match document.attribute(id, name) {
        None | Some("0" | "false") => Ok(false),
        Some("1" | "true") => Ok(true),
        Some(other) => Err(Error::InvalidInput(format!(
            "InvalidXmlError: value must be one of '1', '0', 'true' or 'false', got '{other}'"
        ))),
    }
}

fn is_shape(tag: &str) -> bool {
    matches!(tag, "p:sp" | "p:grpSp" | "p:graphicFrame" | "p:cxnSp" | "p:pic" | "p:contentPart")
}

/// `iter_shape_elms`
fn shapes(document: &Document, tree: usize) -> Vec<usize> {
    document.children(tree).filter(|id| is_shape(document.tag(*id))).collect()
}

/// `ph` of a shape.
fn placeholder(document: &Document, shape: usize) -> Option<usize> {
    document.path(document.children(shape).next()?, &["p:nvPr", "p:ph"])
}

fn placeholder_index(document: &Document, placeholder: usize) -> Result<i64> {
    document.attribute(placeholder, "idx").map_or(Ok(0), py_int)
}

/// `PP_PLACEHOLDER`, an object without a type.
fn placeholder_type(document: &Document, placeholder: usize) -> Result<&str> {
    let kind = document.attribute(placeholder, "type").unwrap_or("obj");
    if matches!(
        kind,
        "clipArt"
            | "body"
            | "ctrTitle"
            | "chart"
            | "dt"
            | "ftr"
            | "hdr"
            | "media"
            | "obj"
            | "dgm"
            | "pic"
            | "sldImg"
            | "sldNum"
            | "subTitle"
            | "tbl"
            | "title"
    ) {
        Ok(kind)
    } else {
        Err(value_error(format!("PP_PLACEHOLDER has no XML mapping for '{kind}'")))
    }
}

/// A side of the box of a shape.
#[derive(Clone, Copy)]
enum Side {
    Left,
    Top,
    Width,
    Height,
}

/// The `a:xfrm` of a shape, or the `p:xfrm` of a graphic frame.
fn transform(document: &Document, shape: usize) -> Result<Option<usize>> {
    if document.tag(shape) == "p:graphicFrame" {
        return required(document, shape, &["p:xfrm"]).map(Some);
    }
    Ok(document.child(required(document, shape, &["p:spPr"])?, "a:xfrm"))
}

/// What the shape itself says about a side.
fn own_side(document: &Document, shape: usize, side: Side) -> Result<Option<f64>> {
    let (tag, name) = match side {
        Side::Left => ("a:off", "x"),
        Side::Top => ("a:off", "y"),
        Side::Width => ("a:ext", "cx"),
        Side::Height => ("a:ext", "cy"),
    };
    let Some(element) = transform(document, shape)?.and_then(|t| document.child(t, tag)) else {
        return Ok(None);
    };
    let value = attribute(document, element, name)?;
    match side {
        Side::Left | Side::Top => coordinate(value),
        Side::Width | Side::Height => number(value),
    }
    .map(Some)
}

/// `paragraph.text`, a line break as a new line.
fn paragraph_text(document: &Document, paragraph: usize) -> Result<String> {
    let mut out = String::new();
    for id in document.children(paragraph) {
        match document.tag(id) {
            "a:r" => out.push_str(&document.text(required(document, id, &["a:t"])?)),
            "a:fld" => {
                out.push_str(
                    &document.child(id, "a:t").map(|t| document.text(t)).unwrap_or_default(),
                );
            }
            "a:br" => out.push('\n'),
            _ => {}
        }
    }
    Ok(out)
}

/// The paragraphs of a text body, if there is one.
fn paragraphs(document: &Document, body: Option<usize>) -> Vec<usize> {
    let children = body.into_iter().flat_map(|body| document.children(body));
    children.filter(|id| document.tag(*id) == "a:p").collect()
}

/// The offset, size, child offset and child size of a group
/// (`_group_transform`), `None` for a rotated, flipped or incomplete one.
fn group_transform(document: &Document, group: usize) -> Option<[f64; 8]> {
    let frame = document.path(group, &["p:grpSpPr", "a:xfrm"])?;
    if document.attribute(frame, "rot").is_some_and(|rot| rot != "0") {
        return None;
    }
    let flipped = |name| {
        let value = document.attribute(frame, name).unwrap_or_default();
        matches!(value.trim_matches([' ', '\t', '\r', '\n']), "1" | "true")
    };
    if flipped("flipH") || flipped("flipV") {
        return None;
    }
    let mut out = [0.0; 8];
    let names = [
        ("a:off", "x"),
        ("a:off", "y"),
        ("a:ext", "cx"),
        ("a:ext", "cy"),
        ("a:chOff", "x"),
        ("a:chOff", "y"),
        ("a:chExt", "cx"),
        ("a:chExt", "cy"),
    ];
    for (value, (tag, name)) in out.iter_mut().zip(names) {
        *value = number(document.attribute(document.child(frame, tag)?, name)?).ok()?;
    }
    (out[6] > 0.0 && out[7] > 0.0).then_some(out)
}

struct Partitioner<'a> {
    package: &'a Package,
    slide_size: Option<(f64, f64)>,
    page: i64,
    elements: Vec<Element>,
}

/// A slide: its part and document.
#[derive(Clone, Copy)]
struct Slide<'a> {
    part: &'a Part,
    document: &'a Document,
    tree: usize,
}

/// A shape with whether it is in a group, where a placeholder inherits
/// nothing.
#[derive(Clone, Copy)]
struct Shape {
    id: usize,
    grouped: bool,
}

type Sides = [Option<f64>; 4];

impl<'a> Partitioner<'a> {
    /// The document of a part of a type, with its tree of shapes.
    fn slide(&self, part: usize, content_type: &str, tag: &str) -> Result<Slide<'a>> {
        let part = &self.package.parts[part];
        let document = part
            .xml
            .as_ref()
            .filter(|document| part.content_type == content_type && document.tag(0) == tag)
            .ok_or_else(|| attribute_error("'Part' object is not the part of a slide"))?;
        let tree = required(document, 0, &["p:cSld", "p:spTree"])?;
        Ok(Slide { part, document, tree })
    }

    fn related(&self, slide: Slide<'a>, kind: &str) -> Result<usize> {
        self.package.related_by(&slide.part.relationships, kind)?.ok_or_else(|| {
            key_error(format!("\"no relationship of type '.../{kind}' in collection\""))
        })
    }

    /// `_inherited_value`: what the placeholder of the layout says about a
    /// side, or else that of the master.
    fn inherited_side(&self, slide: Slide<'a>, index: i64, side: Side) -> Result<Option<f64>> {
        let layout = self.slide(self.related(slide, "slideLayout")?, LAYOUT, "p:sldLayout")?;
        let document = layout.document;
        for shape in shapes(document, layout.tree) {
            let Some(found) = placeholder(document, shape) else { continue };
            if placeholder_index(document, found)? != index {
                continue;
            }
            let value = own_side(document, shape, side)?;
            if value.is_some() || document.tag(shape) != "p:sp" {
                return Ok(value);
            }
            let base = match placeholder_type(document, found)? {
                "ctrTitle" | "title" => "title",
                kind @ ("dt" | "ftr" | "sldNum") => kind,
                kind @ ("hdr" | "sldImg") => return Err(key_error(format!("'{kind}'"))),
                _ => "body",
            };
            let master = self.slide(self.related(layout, "slideMaster")?, MASTER, "p:sldMaster")?;
            let document = master.document;
            for shape in shapes(document, master.tree) {
                let Some(found) = placeholder(document, shape) else { continue };
                if document.tag(shape) != "p:sp" {
                    return Err(attribute_error("object has no attribute 'ph_type'"));
                }
                if placeholder_type(document, found)? == base {
                    return own_side(document, shape, side);
                }
            }
            return Ok(None);
        }
        Ok(None)
    }

    fn side(&self, slide: Slide<'a>, shape: Shape, side: Side) -> Result<Option<f64>> {
        let value = own_side(slide.document, shape.id, side)?;
        let inherits = !shape.grouped && matches!(slide.document.tag(shape.id), "p:sp" | "p:pic");
        match placeholder(slide.document, shape.id) {
            Some(found) if value.is_none() && inherits => {
                self.inherited_side(slide, placeholder_index(slide.document, found)?, side)
            }
            _ => Ok(value),
        }
    }

    /// `_order_shapes`: the shapes, those of groups too, from top to bottom
    /// and from left to right.
    fn ordered_shapes(&self, slide: Slide<'a>) -> Result<Vec<Shape>> {
        fn collect(
            document: &Document,
            tree: usize,
            grouped: bool,
            out: &mut Vec<Shape>,
        ) -> Result<()> {
            for id in shapes(document, tree) {
                match document.tag(id) {
                    "p:grpSp" => collect(document, id, true, out)?,
                    "p:contentPart" => {
                        return Err(attribute_error("object has no attribute 'has_ph_elm'"));
                    }
                    "p:sp" if !grouped => {
                        if let Some(found) = placeholder(document, id) {
                            placeholder_type(document, found)?;
                        }
                        out.push(Shape { id, grouped });
                    }
                    _ => out.push(Shape { id, grouped }),
                }
            }
            Ok(())
        }
        let mut found = Vec::new();
        collect(slide.document, slide.tree, false, &mut found)?;
        let mut keyed = found
            .into_iter()
            .map(|shape| {
                let top = self.side(slide, shape, Side::Top)?.unwrap_or(0.0);
                let left = self.side(slide, shape, Side::Left)?.unwrap_or(0.0);
                Ok((top, left, shape))
            })
            .collect::<Result<Vec<_>>>()?;
        keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        Ok(keyed.into_iter().map(|(_, _, shape)| shape).collect())
    }

    /// `_shape_slide_box`: the box of a shape on the slide.
    fn slide_box(&self, slide: Slide<'a>, shape: Shape) -> Result<Sides> {
        let document = slide.document;
        let own = [
            self.side(slide, shape, Side::Left)?,
            self.side(slide, shape, Side::Top)?,
            self.side(slide, shape, Side::Width)?,
            self.side(slide, shape, Side::Height)?,
        ];
        let [Some(own_left), Some(own_top), own_width, own_height] = own else { return Ok(own) };
        let (mut scale, mut offset) = ((1.0, 1.0), (0.0, 0.0));
        let mut grouped = false;
        let mut element = shape.id;
        while let Some(parent) =
            document.0[element].parent.filter(|p| document.tag(*p) == "p:grpSp")
        {
            let Some([x, y, cx, cy, child_x, child_y, child_cx, child_cy]) =
                group_transform(document, parent)
            else {
                return Ok(own);
            };
            let group_scale = (cx / child_cx, cy / child_cy);
            offset.0 = x + (offset.0 - child_x) * group_scale.0;
            offset.1 = y + (offset.1 - child_y) * group_scale.1;
            scale.0 *= group_scale.0;
            scale.1 *= group_scale.1;
            grouped = true;
            element = parent;
        }
        if !grouped {
            return Ok(own);
        }
        let left = offset.0 + own_left * scale.0;
        let top = offset.1 + own_top * scale.1;
        let (Some(width), Some(height)) = (own_width, own_height) else {
            return Ok([Some(left), Some(top), own_width, own_height]);
        };
        let rotation = match transform(document, shape.id)? {
            Some(frame) => document.attribute(frame, "rot").map_or(Ok(0), py_int)?,
            None => 0,
        };
        // -- 60,000ths of a degree --
        let rotation = rotation.rem_euclid(360 * 60_000);
        if rotation == 0 {
            return Ok([Some(left), Some(top), Some(width * scale.0), Some(height * scale.1)]);
        }
        if (scale.0 - scale.1).abs() > 1e-9 * scale.0.abs().max(scale.1.abs()) {
            return Ok(own);
        }
        #[allow(clippy::cast_precision_loss)]
        let (sin, cos) = (rotation as f64 / 60_000.0).to_radians().sin_cos();
        let center = (own_left + width / 2.0, own_top + height / 2.0);
        let half = (width / 2.0, height / 2.0);
        let mut low = (f64::INFINITY, f64::INFINITY);
        let mut high = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (sign_x, sign_y) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let x = center.0 + sign_x * half.0 * cos - sign_y * half.1 * sin;
            let y = center.1 + sign_x * half.0 * sin + sign_y * half.1 * cos;
            let (x, y) = (offset.0 + x * scale.0, offset.1 + y * scale.1);
            low = (low.0.min(x), low.1.min(y));
            high = (high.0.max(x), high.1.max(y));
        }
        Ok([Some(low.0), Some(low.1), Some(high.0 - low.0), Some(high.1 - low.1)])
    }

    /// `_shape_is_off_slide`: less than half of the shape is on the slide.
    fn is_off_slide(&self, slide: Slide<'a>, shape: Shape) -> Result<bool> {
        let [Some(left), Some(top), width, height] = self.slide_box(slide, shape)? else {
            return Ok(false);
        };
        let Some((slide_width, slide_height)) = self.slide_size else {
            return Ok(left < 0.0 || top < 0.0);
        };
        let size = width.zip(height).filter(|(width, height)| *width != 0.0 && *height != 0.0);
        let Some((width, height)) = size else {
            let inside = (0.0..=slide_width).contains(&left) && (0.0..=slide_height).contains(&top);
            return Ok(!inside);
        };
        let visible_width = ((left + width).min(slide_width) - left.max(0.0)).max(0.0);
        let visible_height = ((top + height).min(slide_height) - top.max(0.0)).max(0.0);
        Ok(visible_width * visible_height < 0.5 * width * height)
    }

    fn push(&mut self, category: &'static str, text: String, depth: Option<i64>) {
        let mut element = Element::new(category, text);
        element.metadata.insert("page_number".into(), Value::from(self.page));
        if let Some(depth) = depth {
            element.metadata.insert("category_depth".into(), Value::from(depth));
        }
        self.elements.push(element);
    }

    /// `_iter_title_shape_element` and `_iter_shape_elements`
    fn text_shape(&mut self, slide: Slide<'a>, shape: Shape, is_title: bool) -> Result<()> {
        if self.is_off_slide(slide, shape)? {
            return Ok(());
        }
        let document = slide.document;
        let mut depth = 0;
        for paragraph in paragraphs(document, document.child(shape.id, "p:txBody")) {
            let text = paragraph_text(document, paragraph)?;
            if py_strip(&text).is_empty() {
                continue;
            }
            let properties = document.child(paragraph, "a:pPr");
            let level = || {
                let level = properties.and_then(|id| document.attribute(id, "lvl"));
                level.map_or(Ok(0), py_int)
            };
            if properties.is_some_and(|id| document.child(id, "a:buChar").is_some()) {
                self.push("ListItem", text, Some(level()?));
            } else if is_title {
                if is_email_address(&text) {
                    self.push("EmailAddress", text, Some(depth));
                } else {
                    self.push("Title", text, Some(depth));
                    depth += 1;
                }
            } else {
                let level = level()?;
                if is_email_address(&text) {
                    self.push("EmailAddress", text, Some(level));
                } else if is_possible_narrative_text(&text)? {
                    self.push("NarrativeText", text, Some(level));
                } else if is_possible_title(&text)? {
                    self.push("Title", text, Some(level.saturating_add(1)));
                } else {
                    self.push("UncategorizedText", text, Some(level));
                }
            }
        }
        Ok(())
    }

    /// `_iter_table_element`
    fn table(&mut self, document: &Document, table: usize) -> Result<()> {
        let cell_text = |cell: usize| -> Result<String> {
            let texts = paragraphs(document, document.child(cell, "a:txBody"))
                .into_iter()
                .map(|paragraph| paragraph_text(document, paragraph));
            // -- a line break in a cell is a vertical tab, which is a space --
            Ok(texts
                .map(|text| text.map(|text| text.replace('\n', "\u{b}")))
                .collect::<Result<Vec<_>>>()?
                .join("\n"))
        };
        let tagged = |id: usize, tag: &'static str| {
            document.children(id).filter(move |child| document.tag(*child) == tag)
        };
        let mut texts = Vec::new();
        let mut rows: Vec<Vec<SpannedCell>> = Vec::new();
        for row in tagged(table, "a:tr") {
            let mut cells = Vec::new();
            for cell in tagged(row, "a:tc") {
                let text = cell_text(cell)?;
                if !boolean(document, cell, "hMerge")? && !boolean(document, cell, "vMerge")? {
                    let span = |name| document.attribute(cell, name).map_or(Ok(1), py_int);
                    cells.push((text.clone(), span("gridSpan")?, span("rowSpan")?));
                }
                texts.push(text);
            }
            rows.push(cells);
        }
        let text = py_split_join(&texts.join(" "));
        if text.is_empty() {
            return Ok(());
        }
        self.push("Table", text, None);
        if let Some(element) = self.elements.last_mut() {
            let html = normalized(&htmlify(&rows));
            element.metadata.insert("text_as_html".into(), Value::from(html));
        }
        Ok(())
    }

    /// The elements of a slide.
    fn partition(&mut self, slide: Slide<'a>) -> Result<()> {
        let document = slide.document;
        let mut title = None;
        for shape in shapes(document, slide.tree) {
            if let Some(found) = placeholder(document, shape)
                && placeholder_index(document, found)? == 0
            {
                title = Some(shape);
                break;
            }
        }
        for shape in self.ordered_shapes(slide)? {
            match document.tag(shape.id) {
                "p:graphicFrame" => {
                    let data = required(document, shape.id, &["a:graphic", "a:graphicData"])?;
                    if attribute(document, data, "uri")? == TABLE_URI {
                        let table = document.child(data, "a:tbl").ok_or_else(|| {
                            attribute_error("'NoneType' object has no attribute 'iter_tcs'")
                        })?;
                        self.table(document, table)?;
                    }
                }
                "p:sp" => self.text_shape(slide, shape, title == Some(shape.id))?,
                // -- pictures have no partitioner --
                _ => {}
            }
        }
        Ok(())
    }
}

/// `partition_pptx`
pub(super) fn partition_pptx(data: &[u8]) -> Result<Vec<Element>> {
    let package = Package::open(data, Flavour { drop_missing: true, parsed: PARSED })?;
    let main = &package.parts[package.main_part()?];
    if !matches!(main.content_type.as_str(), PRESENTATION | MACRO_PRESENTATION) {
        return Err(value_error(format!(
            "file is not a PowerPoint file, content type is '{}'",
            main.content_type
        )));
    }
    let document = main
        .xml
        .as_ref()
        .filter(|document| document.tag(0) == "p:presentation")
        .ok_or_else(|| attribute_error("object has no attribute 'get_or_add_sldIdLst'"))?;
    let slide_size = match document.child(0, "p:sldSz") {
        Some(size) => Some((
            number(attribute(document, size, "cx")?)?,
            number(attribute(document, size, "cy")?)?,
        )),
        None => None,
    };
    let mut slides = Vec::new();
    if let Some(list) = document.child(0, "p:sldIdLst") {
        for child in &document.0[list].children {
            let id = match child {
                Child::Text(_) => continue,
                Child::Element(id) if document.tag(*id) == "p:sldId" => *id,
                _ => return Err(attribute_error("object has no attribute 'rId'")),
            };
            let id = attribute(document, id, "r:id")?;
            match main.relationship(id).map(|relationship| &relationship.target) {
                Some(Target::Part(part)) => slides.push(*part),
                Some(Target::External(_)) => {
                    return Err(value_error(
                        "`.target_part` property on _Relationship is undefined when target-mode \
                         is external",
                    ));
                }
                None => return Err(key_error(format!("\"no relationship with key '{id}'\""))),
            }
        }
    }
    let mut partitioner =
        Partitioner { package: &package, slide_size, page: 0, elements: Vec::new() };
    for part in slides {
        let slide = partitioner.slide(part, SLIDE, "p:sld")?;
        if partitioner.page > 0 {
            let mut element = Element::new("PageBreak", "");
            element.metadata =
                Map::from_iter([("page_number".to_owned(), Value::from(partitioner.page))]);
            partitioner.elements.push(element);
        }
        partitioner.page += 1;
        partitioner.partition(slide)?;
    }
    Ok(partitioner.elements)
}

#[cfg(test)]
mod tests {
    use super::super::opc::build::{package, relationships};
    use super::*;

    fn slide(tag: &str, shapes: &str) -> String {
        format!(
            "<p:{tag} xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\" \
             xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
             xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\
             <p:cSld><p:spTree><p:nvGrpSpPr/><p:grpSpPr/>{shapes}</p:spTree></p:cSld></p:{tag}>"
        )
    }

    fn shape(placeholder: &str, frame: &str, paragraphs: &str) -> String {
        format!(
            "<p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"s\"/><p:cNvSpPr/><p:nvPr>{placeholder}\
             </p:nvPr></p:nvSpPr><p:spPr>{frame}</p:spPr><p:txBody><a:bodyPr/>{paragraphs}\
             </p:txBody></p:sp>"
        )
    }

    fn frame(x: i64, y: i64, cx: i64, cy: i64) -> String {
        format!("<a:xfrm><a:off x=\"{x}\" y=\"{y}\"/><a:ext cx=\"{cx}\" cy=\"{cy}\"/></a:xfrm>")
    }

    fn line(text: &str) -> String {
        format!("<a:p><a:r><a:t>{text}</a:t></a:r></a:p>")
    }

    #[test]
    fn partitions_slides() {
        let first = [
            // -- the position comes from the layout, then from the master --
            shape(
                "<p:ph idx=\"1\"/>",
                "",
                "<a:p><a:pPr lvl=\"2\"><a:buChar char=\"-\"/></a:pPr>\
                  <a:r><a:t>item</a:t></a:r><a:br/><a:fld><a:t>2</a:t></a:fld></a:p><a:p/>",
            ),
            shape(
                "<p:ph type=\"title\"/>",
                &frame(10, 10, 100, 10),
                &(line("First") + &line("Second")),
            ),
            shape("", &frame(950, 900, 200, 10), &line("outside")),
            format!(
                "<p:grpSp><p:nvGrpSpPr/><p:grpSpPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext \
                 cx=\"100\" cy=\"100\"/><a:chOff x=\"0\" y=\"0\"/><a:chExt cx=\"1000\" \
                 cy=\"1000\"/></a:xfrm></p:grpSpPr>{}</p:grpSp>",
                shape("", &frame(1500, 30, 1000, 10), &line("me@example.com"))
            ),
        ]
        .concat();
        let cell = |attributes: &str, text: &str| {
            format!("<a:tc{attributes}><a:txBody><a:bodyPr/>{text}</a:txBody></a:tc>")
        };
        let second = format!(
            "<p:graphicFrame><p:nvGraphicFramePr/><p:xfrm/><a:graphic><a:graphicData \
             uri=\"{TABLE_URI}\"><a:tbl><a:tblGrid/><a:tr>{}{}</a:tr><a:tr>{}{}</a:tr></a:tbl>\
             </a:graphicData></a:graphic></p:graphicFrame>",
            cell(" gridSpan=\"2\"", &(line("a") + &line("b's"))),
            cell(" hMerge=\"1\"", "<a:p/>"),
            cell("", &line("c")),
            cell("", "<a:p/>"),
        );
        let data = package(
            "ppt/presentation.xml",
            &[
                (
                    "ppt/presentation.xml",
                    PRESENTATION,
                    "<p:presentation \
                     xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\" \
                     xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\
                     \"><p:sldIdLst><p:sldId id=\"256\" r:id=\"rId1\"/><p:sldId id=\"257\" \
                     r:id=\"rId2\"/></p:sldIdLst><p:sldSz cx=\"1000\" cy=\"1000\"/>\
                     </p:presentation>"
                        .into(),
                ),
                (
                    "ppt/_rels/presentation.xml.rels",
                    "",
                    relationships(&[
                        ("rId1", "slide", "slides/slide1.xml"),
                        ("rId2", "slide", "slides/slide2.xml"),
                        ("rId3", "theme", "missing.xml"),
                    ]),
                ),
                ("ppt/slides/slide1.xml", SLIDE, slide("sld", &first)),
                (
                    "ppt/slides/_rels/slide1.xml.rels",
                    "",
                    relationships(&[("rId1", "slideLayout", "../slideLayouts/l.xml")]),
                ),
                ("ppt/slides/slide2.xml", SLIDE, slide("sld", &second)),
                (
                    "ppt/slideLayouts/l.xml",
                    LAYOUT,
                    slide("sldLayout", &shape("<p:ph type=\"body\" idx=\"1\"/>", "", "")),
                ),
                (
                    "ppt/slideLayouts/_rels/l.xml.rels",
                    "",
                    relationships(&[("rId1", "slideMaster", "../slideMasters/m.xml")]),
                ),
                (
                    "ppt/slideMasters/m.xml",
                    MASTER,
                    slide(
                        "sldMaster",
                        &shape("<p:ph type=\"body\"/>", &frame(0, 500, 100, 100), ""),
                    ),
                ),
            ],
        );
        let elements = partition_pptx(&data).unwrap();
        let summary: Vec<(&str, &str, Option<i64>, Option<i64>)> = elements
            .iter()
            .map(|e| {
                let number = |key| e.metadata.get(key).and_then(Value::as_i64);
                (e.category, e.text.as_str(), number("category_depth"), number("page_number"))
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("Title", "First", Some(0), Some(1)),
                ("Title", "Second", Some(1), Some(1)),
                ("EmailAddress", "me@example.com", Some(0), Some(1)),
                ("ListItem", "item\n2", Some(2), Some(1)),
                ("PageBreak", "", None, Some(1)),
                ("Table", "a b's c", None, Some(2)),
            ]
        );
        assert_eq!(
            elements[5].metadata["text_as_html"],
            "<table><tr><td colspan=\"2\">a<br/>b's</td></tr><tr><td>c</td><td/></tr></table>"
        );
    }
}
