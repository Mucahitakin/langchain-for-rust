//! A port of Python 3.14's `html.parser.HTMLParser`, run as Beautiful Soup
//! runs it (`convert_charrefs=False`, one `feed` then `close`).
//!
//! The parser finds tags, text, comments and declarations and reports them
//! to a [`Handler`]; it keeps every tolerance and every quirk of the Python
//! code, such as dropping the rest of the document after a start tag that
//! never closes, or turning the rest of it into text after a broken
//! numeric reference.

use crate::pystr;

/// Receives what the parser finds. Python's overridable `handle_*` methods.
pub trait Handler {
    /// `handle_starttag(tag, attrs)`; a missing value is `None`.
    fn start_tag(&mut self, tag: &str, attrs: Vec<(String, Option<String>)>);
    /// `handle_startendtag`: `<tag/>`.
    fn start_end_tag(&mut self, tag: &str, attrs: Vec<(String, Option<String>)>);
    /// `handle_endtag`.
    fn end_tag(&mut self, tag: &str);
    /// `handle_data`.
    fn data(&mut self, data: &str);
    /// `handle_charref(name)`: the text after `&#`.
    fn charref(&mut self, name: &str);
    /// `handle_entityref(name)`: the text after `&`.
    fn entityref(&mut self, name: &str);
    /// `handle_comment`.
    fn comment(&mut self, data: &str);
    /// `handle_decl`: the text after `<!`.
    fn decl(&mut self, decl: &str);
    /// `handle_pi`: the text after `<?`.
    fn pi(&mut self, data: &str);
    /// `unknown_decl`: a CDATA section, from `CDATA[`.
    fn unknown_decl(&mut self, data: &str);
}

/// Elements whose content is raw text (`CDATA_CONTENT_ELEMENTS`).
const CDATA_CONTENT_ELEMENTS: &[&str] =
    &["script", "style", "xmp", "iframe", "noembed", "noframes"];
/// Elements whose content is text with references (`RCDATA_CONTENT_ELEMENTS`).
const RCDATA_CONTENT_ELEMENTS: &[&str] = &["textarea", "title"];

fn is_tag_space(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | b'\r' | b'\x0c' | b' ')
}

/// Parses `markup` and reports it to `handler`, as `feed(markup)` then
/// `close()`.
pub fn parse(markup: &str, handler: &mut dyn Handler) {
    let mut parser = Parser { rawdata: markup.to_owned(), cdata_elem: None, escapable: true };
    parser.goahead(false, handler);
    parser.goahead(true, handler);
}

struct Parser {
    rawdata: String,
    /// The element whose content is being read as raw or escapable text.
    cdata_elem: Option<String>,
    escapable: bool,
}

/// `tagfind_tolerant` at `at`: the tag name and the end of the match.
/// `([a-zA-Z][^\t\n\r\f />]*)(?:[\t\n\r\f ]|/(?!>))*`
fn tagfind(raw: &[u8], at: usize) -> Option<(usize, usize, usize)> {
    // `[a-zA-Z]` then `[^\t\n\r\f />]*`
    if !raw.get(at).is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    let mut k = at + 1;
    while k < raw.len() && !matches!(raw[k], b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/' | b'>') {
        k += 1;
    }
    let name_end = k;
    k = skip_attr_separators(raw, k);
    Some((at, name_end, k))
}

/// `(?:[\t\n\r\f ]|/(?!>))*`
fn skip_attr_separators(raw: &[u8], mut k: usize) -> usize {
    loop {
        match raw.get(k) {
            Some(&b) if is_tag_space(b) => k += 1,
            Some(b'/') if raw.get(k + 1) != Some(&b'>') => k += 1,
            _ => return k,
        }
    }
}

/// An attribute name may start here: the lookbehind `(?<=['"\t\n\r\f /])`
/// and `[^\t\n\r\f />]`.
fn attr_name_starts(raw: &[u8], k: usize) -> bool {
    k > 0
        && matches!(raw[k - 1], b'\'' | b'"' | b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/')
        && raw
            .get(k)
            .is_some_and(|&b| !matches!(b, b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/' | b'>'))
}

/// `[^\t\n\r\f /=>]*` after the first character of a name.
fn attr_name_end(raw: &[u8], k: usize) -> usize {
    let mut j = k + 1;
    while j < raw.len()
        && !matches!(raw[j], b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/' | b'=' | b'>')
    {
        j += 1;
    }
    j
}

/// The optional value group of an attribute, at `k` (right after the name):
/// `[\t\n\r\f ]*=[\t\n\r\f ]*('[^']*'|"[^"]*"|(?!['"])[^>\t\n\r\f ]*)`,
/// with the backtracking of Python's `re`. Returns the end of the group and
/// the span of the value.
fn attr_value(raw: &[u8], k: usize) -> Option<(usize, usize, usize)> {
    let mut j = k;
    while j < raw.len() && is_tag_space(raw[j]) {
        j += 1;
    }
    if raw.get(j) != Some(&b'=') {
        return None;
    }
    j += 1;
    let after_equals = j;
    while j < raw.len() && is_tag_space(raw[j]) {
        j += 1;
    }
    // The longest run of spaces first, then shorter ones.
    match raw.get(j) {
        Some(&quote @ (b'\'' | b'"')) => {
            if let Some(close) = raw[j + 1..].iter().position(|&b| b == quote) {
                let end = j + 1 + close + 1;
                return Some((end, j, end));
            }
            // The bare value cannot start with a quote: give back a space.
            if j > after_equals {
                return Some((j - 1, j - 1, j - 1));
            }
            None
        }
        _ => {
            let start = j;
            while j < raw.len() && !matches!(raw[j], b'>' | b'\t' | b'\n' | b'\r' | b'\x0c' | b' ')
            {
                j += 1;
            }
            Some((j, start, j))
        }
    }
}

/// `locatetagend` at `at`: the end of the tag that starts with a name there.
fn locate_tag_end(raw: &[u8], at: usize) -> usize {
    if !raw.get(at).is_some_and(u8::is_ascii_alphabetic) {
        return at;
    }
    let mut k = at + 1;
    while k < raw.len() && !matches!(raw[k], b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/' | b'>') {
        k += 1;
    }
    let skip_spaces_and_slashes = |mut k: usize| {
        while k < raw.len() && matches!(raw[k], b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/') {
            k += 1;
        }
        k
    };
    k = skip_spaces_and_slashes(k);
    while attr_name_starts(raw, k) {
        k = attr_name_end(raw, k);
        if let Some((end, _, _)) = attr_value(raw, k) {
            k = end;
        }
        k = skip_spaces_and_slashes(k);
    }
    if raw.get(k) == Some(&b'>') {
        k += 1;
    }
    k
}

impl Parser {
    fn set_cdata_mode(&mut self, elem: &str, escapable: bool) {
        self.cdata_elem = Some(elem.to_ascii_lowercase());
        self.escapable = escapable;
    }

    fn clear_cdata_mode(&mut self) {
        self.cdata_elem = None;
        self.escapable = true;
    }

    /// `self.interesting.search(rawdata, i)`: the start of the next markup.
    fn interesting(&self, i: usize) -> Option<usize> {
        let raw = self.rawdata.as_bytes();
        match &self.cdata_elem {
            None => raw[i..].iter().position(|&b| b == b'&' || b == b'<').map(|p| i + p),
            Some(elem) if elem == "plaintext" => Some(raw.len()),
            Some(elem) => {
                let elem = elem.as_bytes();
                let mut p = i;
                while p < raw.len() {
                    if self.escapable && raw[p] == b'&' {
                        return Some(p);
                    }
                    if raw[p] == b'<'
                        && raw.get(p + 1) == Some(&b'/')
                        && raw.len() >= p + 2 + elem.len()
                        && raw[p + 2..p + 2 + elem.len()].eq_ignore_ascii_case(elem)
                        && raw
                            .get(p + 2 + elem.len())
                            .is_some_and(|&b| is_tag_space(b) || b == b'/' || b == b'>')
                    {
                        return Some(p);
                    }
                    p += 1;
                }
                None
            }
        }
    }

    fn goahead(&mut self, end: bool, handler: &mut dyn Handler) {
        let n = self.rawdata.len();
        let mut i = 0;
        while i < n {
            let j = match self.interesting(i) {
                Some(j) => j,
                None if self.cdata_elem.is_some() => break,
                None => n,
            };
            if i < j {
                handler.data(&self.rawdata[i..j]);
            }
            i = j;
            if i == n {
                break;
            }
            let rest = &self.rawdata.as_bytes()[i..];
            let (letter_follows, end_tag, comment, pi, declaration) = (
                rest.get(1).is_some_and(u8::is_ascii_alphabetic),
                rest.starts_with(b"</"),
                rest.starts_with(b"<!--"),
                rest.starts_with(b"<?"),
                rest.starts_with(b"<!"),
            );
            if rest[0] == b'<' {
                let mut k = if letter_follows {
                    self.parse_starttag(i, handler)
                } else if end_tag {
                    self.parse_endtag(i, handler)
                } else if comment {
                    self.parse_comment(i, handler)
                } else if pi {
                    self.parse_pi(i, handler)
                } else if declaration {
                    self.parse_html_declaration(i, handler)
                } else if i + 1 < n || end {
                    handler.data("<");
                    Some(i + 1)
                } else {
                    break;
                };
                if k.is_none() {
                    if !end {
                        break;
                    }
                    let raw = self.rawdata.as_bytes();
                    let rest = &self.rawdata[i..];
                    if raw.get(i + 1).is_some_and(u8::is_ascii_alphabetic) {
                        // An unfinished start tag: the rest is dropped.
                    } else if rest.starts_with("</") {
                        if i + 2 == n {
                            handler.data("</");
                        } else if raw.get(i + 2).is_some_and(u8::is_ascii_alphabetic) {
                            // An unfinished end tag: dropped too.
                        } else {
                            handler.comment(&self.rawdata[i + 2..]);
                        }
                    } else if rest.starts_with("<!--") {
                        let mut j = n;
                        for suffix in ["--!", "--", "-"] {
                            if rest.len() >= 4 + suffix.len() && rest.ends_with(suffix) {
                                j -= suffix.len();
                                break;
                            }
                        }
                        handler.comment(&self.rawdata[i + 4..j]);
                    } else if rest.starts_with("<![CDATA[") {
                        handler.unknown_decl(&self.rawdata[i + 3..]);
                    } else if rest.len() >= 9
                        && rest.as_bytes()[..9].eq_ignore_ascii_case(b"<!doctype")
                    {
                        handler.decl(&self.rawdata[i + 2..]);
                    } else if rest.starts_with("<!") {
                        handler.comment(&self.rawdata[i + 2..]);
                    } else if rest.starts_with("<?") {
                        handler.pi(&self.rawdata[i + 2..]);
                    }
                    k = Some(n);
                }
                i = k.unwrap_or(n);
            } else if rest.starts_with(b"&#") {
                let raw = self.rawdata.as_bytes();
                if let Some((name, k)) = charref(raw, i) {
                    handler.charref(&self.rawdata[i + 2..name]);
                    i = k;
                    continue;
                }
                let incomplete = match raw.get(i + 2) {
                    Some(b) if b.is_ascii_digit() => true,
                    Some(b'x' | b'X') => raw.get(i + 3).is_some_and(u8::is_ascii_hexdigit),
                    _ => false,
                };
                if incomplete {
                    if end {
                        handler.charref(&self.rawdata[i + 2..]);
                        i = n;
                    }
                    break;
                } else if self.rawdata[i..].chars().nth(3).is_some() {
                    handler.data("&#");
                    i += 2;
                } else {
                    break;
                }
            } else {
                // `&`
                let raw = self.rawdata.as_bytes();
                if let Some((name, k)) = entityref(raw, i) {
                    handler.entityref(&self.rawdata[i + 1..name]);
                    i = k;
                    continue;
                }
                if raw.get(i + 1).is_some_and(|&b| b.is_ascii_alphabetic() || b == b'#') {
                    if end {
                        handler.entityref(&self.rawdata[i + 1..]);
                        i = n;
                    }
                    break;
                } else if i + 1 < n {
                    handler.data("&");
                    i += 1;
                } else {
                    break;
                }
            }
        }
        if end && i < n {
            handler.data(&self.rawdata[i..n]);
            i = n;
        }
        self.rawdata.drain(..i);
    }

    /// `parse_html_declaration`.
    fn parse_html_declaration(&mut self, i: usize, handler: &mut dyn Handler) -> Option<usize> {
        let rest = &self.rawdata[i..];
        if rest.starts_with("<!--") {
            return self.parse_comment(i, handler);
        }
        if rest.starts_with("<![CDATA[") {
            let j = self.rawdata[i + 9..].find("]]>")? + i + 9;
            handler.unknown_decl(&self.rawdata[i + 3..j]);
            return Some(j + 3);
        }
        if rest.len() >= 9 && rest.as_bytes()[..9].eq_ignore_ascii_case(b"<!doctype") {
            let gt = self.rawdata[i + 9..].find('>')? + i + 9;
            handler.decl(&self.rawdata[i + 2..gt]);
            return Some(gt + 1);
        }
        self.parse_bogus_comment(i, handler)
    }

    /// `parse_comment`.
    fn parse_comment(&mut self, i: usize, handler: &mut dyn Handler) -> Option<usize> {
        let raw = self.rawdata.as_bytes();
        let from = i + 4;
        // `-?>` right after `<!--` closes an empty comment.
        let abrupt = match raw.get(from) {
            Some(b'>') => Some((from, from + 1)),
            Some(b'-') if raw.get(from + 1) == Some(&b'>') => Some((from, from + 2)),
            _ => None,
        };
        let (start, end) = match abrupt {
            Some(span) => span,
            None => {
                // `--!?>`
                (from..raw.len()).find_map(|p| {
                    let rest = &raw[p..];
                    if rest.starts_with(b"--!>") {
                        Some((p, p + 4))
                    } else if rest.starts_with(b"-->") {
                        Some((p, p + 3))
                    } else {
                        None
                    }
                })?
            }
        };
        handler.comment(&self.rawdata[from..start]);
        Some(end)
    }

    /// `parse_bogus_comment`.
    fn parse_bogus_comment(&mut self, i: usize, handler: &mut dyn Handler) -> Option<usize> {
        let pos = self.rawdata[i + 2..].find('>')? + i + 2;
        handler.comment(&self.rawdata[i + 2..pos]);
        Some(pos + 1)
    }

    /// `parse_pi`.
    fn parse_pi(&mut self, i: usize, handler: &mut dyn Handler) -> Option<usize> {
        let j = self.rawdata[i + 2..].find('>')? + i + 2;
        handler.pi(&self.rawdata[i + 2..j]);
        Some(j + 1)
    }

    /// `parse_starttag`.
    fn parse_starttag(&mut self, i: usize, handler: &mut dyn Handler) -> Option<usize> {
        let raw = self.rawdata.as_bytes();
        let endpos = locate_tag_end(raw, i + 1);
        if raw[endpos - 1] != b'>' {
            return None;
        }
        let (name_start, name_end, mut k) = tagfind(raw, i + 1)?;
        let tag = pystr::lower(&self.rawdata[name_start..name_end]);
        let mut attrs = Vec::new();
        while k < endpos {
            if !attr_name_starts(raw, k) {
                break;
            }
            let name_end = attr_name_end(raw, k);
            let name = &self.rawdata[k..name_end];
            let mut next = name_end;
            let value = match attr_value(raw, name_end) {
                None => None,
                Some((end, start, value_end)) => {
                    next = end;
                    let mut value = &self.rawdata[start..value_end];
                    // Only a quoted value starts with a quote, and it ends
                    // with the same one.
                    if value.starts_with(['\'', '"']) {
                        value = &value[1..value.len() - 1];
                    }
                    Some(if value.is_empty() {
                        String::new()
                    } else {
                        crate::unescape::unescape_attribute_value(value)
                    })
                }
            };
            attrs.push((pystr::lower(name), value));
            k = skip_attr_separators(raw, next);
        }
        let end = pystr::strip(&self.rawdata[k..endpos]);
        if end != ">" && end != "/>" {
            handler.data(&self.rawdata[i..endpos]);
            return Some(endpos);
        }
        if end.ends_with("/>") {
            handler.start_end_tag(&tag, attrs);
        } else {
            handler.start_tag(&tag, attrs);
            if CDATA_CONTENT_ELEMENTS.contains(&tag.as_str()) || tag == "plaintext" {
                self.set_cdata_mode(&tag, false);
            } else if RCDATA_CONTENT_ELEMENTS.contains(&tag.as_str()) {
                self.set_cdata_mode(&tag, true);
            }
        }
        Some(endpos)
    }

    /// `parse_endtag`.
    fn parse_endtag(&mut self, i: usize, handler: &mut dyn Handler) -> Option<usize> {
        let raw = self.rawdata.as_bytes();
        self.rawdata[i + 2..].find('>')?;
        if !raw.get(i + 2).is_some_and(u8::is_ascii_alphabetic) {
            if raw.get(i + 2) == Some(&b'>') {
                return Some(i + 3);
            }
            return self.parse_bogus_comment(i, handler);
        }
        let j = locate_tag_end(raw, i + 2);
        if raw[j - 1] != b'>' {
            return None;
        }
        let (start, name_end, _) = tagfind(raw, i + 2)?;
        let tag = pystr::lower(&self.rawdata[start..name_end]);
        handler.end_tag(&tag);
        self.clear_cdata_mode();
        Some(j)
    }
}

/// `charref` at `i`: `&#(?:[0-9]+|[xX][0-9a-fA-F]+)[^0-9a-fA-F]`. Returns
/// the end of the number and where parsing goes on (after a `;`, else on
/// the terminating character).
fn charref(raw: &[u8], i: usize) -> Option<(usize, usize)> {
    let mut j = i + 2;
    let decimal = raw[j..].iter().take_while(|b| b.is_ascii_digit()).count();
    if decimal > 0 {
        // `[0-9]+` backtracks, but a shorter run is followed by a digit,
        // which the terminator refuses.
        j += decimal;
    } else if matches!(raw.get(j), Some(b'x' | b'X')) {
        let hex = raw[j + 1..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
        if hex == 0 {
            return None;
        }
        j += 1 + hex;
    } else {
        return None;
    }
    let terminator = *raw.get(j)?;
    if terminator.is_ascii_hexdigit() {
        return None;
    }
    // A non-ASCII terminator is one character of several bytes.
    let after = j + utf8_len(terminator);
    Some((j, if terminator == b';' { after } else { j }))
}

/// `entityref` at `i`: `&([a-zA-Z][-.a-zA-Z0-9]*)[^a-zA-Z0-9]`. Returns
/// the end of the name and where parsing goes on.
fn entityref(raw: &[u8], i: usize) -> Option<(usize, usize)> {
    if !raw.get(i + 1).is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    let mut j = i + 2;
    while j < raw.len() && (raw[j].is_ascii_alphanumeric() || raw[j] == b'-' || raw[j] == b'.') {
        j += 1;
    }
    let name_end = if j < raw.len() {
        // The character after the run is never a letter or digit.
        j
    } else {
        // Nothing follows the run: the regex gives back characters until a
        // `-` or `.` can end the name.
        i + 2 + raw[i + 2..j].iter().rposition(|&b| b == b'-' || b == b'.')?
    };
    let terminator = raw[name_end];
    let after = name_end + utf8_len(terminator);
    Some((name_end, if terminator == b';' { after } else { name_end }))
}

fn utf8_len(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}
