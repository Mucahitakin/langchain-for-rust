//! Open Packaging Convention files as python-docx 1.2.0 and python-pptx
//! 1.0.2 load them: the parts reachable from the relationships of the
//! package, the XML ones parsed.

use std::collections::HashMap;
use std::io::{Cursor, Read};

use langchain_core::{Error, Result};

use super::dom::{self, Document};

const RELATIONSHIP_TYPE: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/";

/// `KeyError`
pub(super) fn key_error(message: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("KeyError: {message}"))
}

/// `ValueError`
pub(super) fn value_error(message: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("ValueError: {message}"))
}

/// `AttributeError: 'NoneType' object has no attribute ...` and the like,
/// for a document without a part it must have.
pub(super) fn attribute_error(message: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("AttributeError: {message}"))
}

/// `InvalidXmlError` of a missing required attribute.
pub(super) fn missing_attribute(name: &str, tag: &str) -> Error {
    Error::InvalidInput(format!(
        "InvalidXmlError: required '{name}' attribute not present on element {tag}"
    ))
}

#[derive(Debug, Clone)]
pub(super) enum Target {
    External(String),
    Part(usize),
}

#[derive(Debug, Clone)]
pub(super) struct Relationship {
    pub id: String,
    pub kind: String,
    pub target: Target,
}

#[derive(Debug)]
pub(super) struct Part {
    pub name: String,
    pub content_type: String,
    /// The document of a part the library parses.
    pub xml: Option<Document>,
    /// Whether the XML names `w:numPr` with the prefix `w`.
    pub literal_numbering: bool,
    pub relationships: Vec<Relationship>,
}

impl Part {
    fn base(&self) -> &str {
        split(&self.name).0
    }

    pub(super) fn relationship(&self, id: &str) -> Option<&Relationship> {
        self.relationships.iter().find(|r| r.id == id)
    }
}

#[derive(Debug)]
pub(super) struct Package {
    pub relationships: Vec<Relationship>,
    pub parts: Vec<Part>,
}

/// How the two libraries differ.
#[derive(Clone, Copy)]
pub(super) struct Flavour {
    /// Whether relationships to parts that are missing are dropped.
    pub drop_missing: bool,
    /// The content types of the parts that are parsed.
    pub parsed: &'static [&'static str],
}

/// `posixpath.split`
fn split(path: &str) -> (&str, &str) {
    let at = path.rfind('/').map_or(0, |i| i + 1);
    let (head, tail) = path.split_at(at);
    let trimmed = head.trim_end_matches('/');
    (if trimmed.is_empty() { head } else { trimmed }, tail)
}

/// `posixpath.abspath(posixpath.join(base, reference))` for an absolute base.
fn resolve(base: &str, reference: &str) -> String {
    let joined = if reference.starts_with('/') {
        reference.to_owned()
    } else if base.ends_with('/') {
        format!("{base}{reference}")
    } else {
        format!("{base}/{reference}")
    };
    let root = if joined.starts_with("//") && !joined.starts_with("///") { "//" } else { "/" };
    let mut names: Vec<&str> = Vec::new();
    for name in joined.split('/') {
        match name {
            "" | "." => {}
            ".." => {
                names.pop();
            }
            name => names.push(name),
        }
    }
    format!("{root}{}", names.join("/"))
}

/// `PackURI.relative_ref(base)`
pub(super) fn relative_reference(name: &str, base: &str) -> String {
    if base == "/" {
        return name[1..].to_owned();
    }
    let names = |path: &str| -> Vec<String> {
        path.split('/').filter(|n| !n.is_empty()).map(str::to_owned).collect()
    };
    let (start, path) = (names(base), names(name));
    let common = start.iter().zip(&path).take_while(|(a, b)| a == b).count();
    let mut out = vec!["..".to_owned(); start.len() - common];
    out.extend_from_slice(&path[common..]);
    if out.is_empty() { ".".into() } else { out.join("/") }
}

/// The extension of a name without its dot (`posixpath.splitext`).
fn extension(name: &str) -> &str {
    let file = split(name).1;
    let stem = file.trim_start_matches('.');
    stem.rfind('.').map_or("", |i| &stem[i + 1..])
}

/// `[Content_Types].xml`
struct ContentTypes {
    overrides: HashMap<String, String>,
    defaults: HashMap<String, String>,
}

impl ContentTypes {
    fn parse(data: &[u8]) -> Result<Self> {
        let document = dom::parse(data)?;
        let read = |tag: &str, key: &str| -> Result<HashMap<String, String>> {
            let mut out = HashMap::new();
            for id in document.children(0).filter(|id| document.tag(*id) == tag) {
                let attribute = |name: &str| {
                    document
                        .attribute(id, name)
                        .map(str::to_owned)
                        .ok_or_else(|| missing_attribute(name, tag))
                };
                out.insert(attribute(key)?.to_lowercase(), attribute("ContentType")?);
            }
            Ok(out)
        };
        Ok(Self {
            overrides: read("ct:Override", "PartName")?,
            defaults: read("ct:Default", "Extension")?,
        })
    }

    fn get(&self, name: &str) -> Result<&str> {
        self.overrides
            .get(&name.to_lowercase())
            .or_else(|| self.defaults.get(&extension(name).to_lowercase()))
            .map(String::as_str)
            .ok_or_else(|| {
                key_error(format!("no content type for partname '{name}' in [Content_Types].xml"))
            })
    }
}

/// A relationship as the file has it.
struct Raw {
    id: String,
    kind: String,
    target: String,
    external: bool,
}

struct Reader<'a> {
    archive: zip::ZipArchive<Cursor<&'a [u8]>>,
}

impl Reader<'_> {
    /// The member of a part name.
    fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>> {
        let mut file = match self.archive.by_name(name.get(1..).unwrap_or_default()) {
            Ok(file) => file,
            Err(zip::result::ZipError::FileNotFound) => return Ok(None),
            Err(error) => return Err(Error::Parse(format!("BadZipFile: {error}"))),
        };
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(|e| Error::Parse(format!("BadZipFile: {e}")))?;
        Ok(Some(data))
    }

    /// The relationships of a part, or of the package `/`.
    fn relationships(&mut self, name: &str) -> Result<Vec<Raw>> {
        let (base, file) = split(name);
        let base = if base == "/" { "" } else { base };
        let Some(data) = self.read(&format!("{base}/_rels/{file}.rels"))? else {
            return Ok(Vec::new());
        };
        let document = dom::parse(&data)?;
        document
            .children(0)
            .filter(|id| document.tag(*id) == "rel:Relationship")
            .map(|id| {
                let attribute = |name: &str| {
                    document
                        .attribute(id, name)
                        .map(str::to_owned)
                        .ok_or_else(|| missing_attribute(name, "Relationship"))
                };
                Ok(Raw {
                    id: attribute("Id")?,
                    kind: attribute("Type")?,
                    target: attribute("Target")?,
                    external: document.attribute(id, "TargetMode") == Some("External"),
                })
            })
            .collect()
    }
}

impl Package {
    /// The package in a file that is known to be a ZIP archive.
    pub(super) fn open(data: &[u8], flavour: Flavour) -> Result<Self> {
        let archive = zip::ZipArchive::new(Cursor::new(data))
            .map_err(|e| Error::Parse(format!("BadZipFile: {e}")))?;
        let mut reader = Reader { archive };
        let types = reader.read("/[Content_Types].xml")?.ok_or_else(|| {
            key_error("\"There is no item named '[Content_Types].xml' in the archive\"")
        })?;
        let types = ContentTypes::parse(&types)?;
        let root = reader.relationships("/")?;
        // -- the parts depth first, each with its relationships --
        let mut index: HashMap<String, Option<usize>> = HashMap::new();
        let mut parts: Vec<Part> = Vec::new();
        let mut raw: Vec<Vec<Raw>> = Vec::new();
        let targets = |base: &str, relationships: &[Raw]| -> Vec<String> {
            let targets = relationships.iter().filter(|r| !r.external);
            targets.map(|r| resolve(base, &r.target)).rev().collect()
        };
        let mut stack = targets("/", &root);
        while let Some(name) = stack.pop() {
            if index.contains_key(&name) {
                continue;
            }
            let relationships = reader.relationships(&name)?;
            stack.extend(targets(split(&name).0, &relationships));
            let Some(data) = reader.read(&name)? else {
                if flavour.drop_missing {
                    index.insert(name, None);
                    continue;
                }
                return Err(key_error(format!(
                    "\"There is no item named {:?} in the archive\"",
                    &name[1..]
                )));
            };
            let content_type = types.get(&name)?.to_owned();
            let parsed = flavour.parsed.contains(&content_type.as_str());
            index.insert(name.clone(), Some(parts.len()));
            parts.push(Part {
                xml: parsed.then(|| dom::parse(&data)).transpose()?,
                literal_numbering: data.windows(8).any(|w| w == b"<w:numPr") || data.contains(&0),
                name,
                content_type,
                relationships: Vec::new(),
            });
            raw.push(relationships);
        }
        // -- a repeated id keeps its place and takes the last target --
        let link = |base: &str, raw: Vec<Raw>| {
            let mut out: Vec<Relationship> = Vec::new();
            for Raw { id, kind, target, external } in raw {
                let target = if external {
                    Target::External(target)
                } else {
                    match index.get(&resolve(base, &target)) {
                        Some(Some(part)) => Target::Part(*part),
                        _ => continue,
                    }
                };
                let relationship = Relationship { id, kind, target };
                match out.iter_mut().find(|r| r.id == relationship.id) {
                    Some(old) => *old = relationship,
                    None => out.push(relationship),
                }
            }
            out
        };
        for (part, raw) in parts.iter_mut().zip(raw) {
            part.relationships = link(split(&part.name).0, raw);
        }
        Ok(Self { relationships: link("/", root), parts })
    }

    /// `part_related_by`: the target of the only relationship of a type,
    /// `None` when there is none.
    pub(super) fn related_by(
        &self,
        relationships: &[Relationship],
        kind: &str,
    ) -> Result<Option<usize>> {
        let mut matching = relationships
            .iter()
            .filter(|r| r.kind.strip_prefix(RELATIONSHIP_TYPE).is_some_and(|k| k == kind));
        let Some(found) = matching.next() else { return Ok(None) };
        if matching.next().is_some() {
            return Err(value_error(format!(
                "multiple relationships of type '{RELATIONSHIP_TYPE}{kind}' in collection"
            )));
        }
        match found.target {
            Target::Part(part) => Ok(Some(part)),
            Target::External(_) => Err(value_error(
                "`.target_part` property on _Relationship is undefined when target mode is External",
            )),
        }
    }

    /// The part the package is about.
    pub(super) fn main_part(&self) -> Result<usize> {
        self.related_by(&self.relationships, "officeDocument")?.ok_or_else(|| {
            key_error(format!(
                "\"no relationship of type '{RELATIONSHIP_TYPE}officeDocument' in collection\""
            ))
        })
    }

    /// `rels[id].target_ref` of a part.
    pub(super) fn target_reference(&self, part: usize, id: &str) -> Result<String> {
        let part = &self.parts[part];
        let relationship = part.relationship(id).ok_or_else(|| key_error(format!("'{id}'")))?;
        Ok(match &relationship.target {
            Target::External(target) => target.clone(),
            Target::Part(target) => relative_reference(&self.parts[*target].name, part.base()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_part_names_as_posixpath() {
        assert_eq!(resolve("/", "word/document.xml"), "/word/document.xml");
        assert_eq!(resolve("/word", "../a/./b.xml"), "/a/b.xml");
        assert_eq!(resolve("/word", "/x.xml"), "/x.xml");
        assert_eq!(resolve("/", "//x.xml"), "//x.xml");
        assert_eq!(split("/word/document.xml"), ("/word", "document.xml"));
        assert_eq!(split("/a.xml"), ("/", "a.xml"));
        assert_eq!(relative_reference("/word/media/i.png", "/word"), "media/i.png");
        assert_eq!(relative_reference("/x/y.xml", "/word"), "../x/y.xml");
        assert_eq!(relative_reference("/x/y.xml", "/"), "x/y.xml");
        assert_eq!(extension("/word/a.b.XML"), "XML");
        assert_eq!(extension("/_rels/.rels"), "");
    }
}

/// Builds packages for the tests of the formats.
#[cfg(test)]
pub(super) mod build {
    use std::io::{Cursor, Write};

    /// The relationships of a part, each with its id, type and target; a
    /// target with a scheme is external.
    pub(crate) fn relationships(entries: &[(&str, &str, &str)]) -> String {
        let entries: String = entries
            .iter()
            .map(|(id, kind, target)| {
                let mode = if target.contains("://") { " TargetMode=\"External\"" } else { "" };
                format!(
                    "<Relationship Id=\"{id}\" Type=\"{}{kind}\" Target=\"{target}\"{mode}/>",
                    super::RELATIONSHIP_TYPE
                )
            })
            .collect();
        format!(
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\
             \">{entries}</Relationships>"
        )
    }

    /// A package of parts: name, content type and data.
    pub(crate) fn package(main: &str, parts: &[(&str, &str, String)]) -> Vec<u8> {
        let overrides: String = parts
            .iter()
            .filter(|(_, content_type, _)| !content_type.is_empty())
            .map(|(name, content_type, _)| {
                format!("<Override PartName=\"/{name}\" ContentType=\"{content_type}\"/>")
            })
            .collect();
        let types = format!(
            "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\
             {overrides}</Types>"
        );
        let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let mut add = |name: &str, data: &str| {
            writer.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
            writer.write_all(data.as_bytes()).unwrap();
        };
        add("[Content_Types].xml", &types);
        add("_rels/.rels", &relationships(&[("rId1", "officeDocument", main)]));
        for (name, _, data) in parts {
            add(name, data);
        }
        writer.finish().unwrap().into_inner()
    }
}
