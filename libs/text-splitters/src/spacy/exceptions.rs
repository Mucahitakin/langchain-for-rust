//! `spacy/lang/tokenizer_exceptions.py` and
//! `spacy/lang/en/tokenizer_exceptions.py` (spaCy 3.8.21): `URL_PATTERN`,
//! `BASE_EXCEPTIONS` and the English `TOKENIZER_EXCEPTIONS`, built by the same
//! loops as the Python modules.
//!
//! Only the `ORTH` values are kept: the tokenizer's segmentation (and so the
//! sentencizer) depends on nothing else; `NORM` only changes `token.norm_`.

use std::collections::BTreeMap;

use super::char_classes::alpha_lower;

/// Special cases: the string and the `ORTH` of each of its tokens.
pub(super) type Exceptions = BTreeMap<String, Vec<String>>;

/// `URL_PATTERN`, its `\u00a1-\uffff` range written `\x{a1}-\x{ffff}`.
pub(super) fn url_pattern() -> String {
    let pattern = [
        r"^",
        // protocol identifier (mods: make optional and expand schemes)
        r"(?:(?:[\w\+\-\.]{2,})://)?",
        // mailto:user or user:pass authentication
        r"(?:\S+(?::\S*)?@)?",
        r"(?:",
        // IP address exclusion: private & local networks
        r"(?!(?:10|127)(?:\.\d{1,3}){3})",
        r"(?!(?:169\.254|192\.168)(?:\.\d{1,3}){2})",
        r"(?!172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2})",
        // IP address dotted notation octets
        r"(?:[1-9]\d?|1\d\d|2[01]\d|22[0-3])",
        r"(?:\.(?:1?\d{1,2}|2[0-4]\d|25[0-5])){2}",
        r"(?:\.(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-4]))",
        r"|",
        // host & domain names
        r"(?:",
        r"(?:",
        r"[A-Za-z0-9\x{a1}-\x{ffff}]",
        r"[A-Za-z0-9\x{a1}-\x{ffff}_-]{0,62}",
        r")?",
        r"[A-Za-z0-9\x{a1}-\x{ffff}]\.",
        r")+",
        // TLD identifier
        r"(?:[",
        &alpha_lower(),
        "]{2,63})",
        r")",
        // port number
        r"(?::\d{2,5})?",
        // resource path
        r"(?:[/?#]\S*)?",
        r"$",
    ]
    .concat();
    crate::py_str::strip(&pattern).to_owned()
}

/// `URL_MATCH`'s expression (`"(?u)" + URL_PATTERN`) with Python's `\w` and
/// `\S` spelled out for the Rust engine: `\w` is `str.isalnum()` or `_` (no
/// combining marks, unlike Rust's `\w`) and `\S` also excludes U+001C..U+001F,
/// which `str.isspace` counts as whitespace.
pub(super) fn url_match_expression() -> String {
    format!("(?u){}", url_pattern())
        .replace(r"[\w\+", r"[\p{L}\p{N}_\+")
        .replace(r"\S", r"[^\s\x{1c}-\x{1f}]")
}

const EMOTICONS: &str = r#"
:)
:-)
:))
:-))
:)))
:-)))
(:
(-:
=)
(=
:]
:-]
[:
[-:
[=
=]
:o)
(o:
:}
:-}
8)
8-)
(-8
;)
;-)
(;
(-;
:(
:-(
:((
:-((
:(((
:-(((
):
)-:
=(
>:(
:')
:'-)
:'(
:'-(
:/
:-/
=/
=|
:|
:-|
]=
=[
:1
:P
:-P
:p
:-p
:O
:-O
:o
:-o
:0
:-0
:()
>:o
:*
:-*
:3
:-3
=3
:>
:->
:X
:-X
:x
:-x
:D
:-D
;D
;-D
=D
xD
XD
xDD
XDD
8D
8-D

^_^
^__^
^___^
>.<
>.>
<.<
._.
;_;
-_-
-__-
v.v
V.V
v_v
V_V
o_o
o_O
O_o
O_O
0_o
o_0
0_0
o.O
O.o
O.O
o.o
0.0
o.0
0.o
@_@
<3
<33
<333
</3
(^_^)
(-_-)
(._.)
(>_<)
(*_*)
(¬_¬)
ಠ_ಠ
ಠ︵ಠ
(ಠ_ಠ)
¯\(ツ)/¯
(╯°□°）╯︵┻━┻
><(((*>
"#;

fn orths(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| (*s).to_owned()).collect()
}

fn single(exc: &mut Exceptions, orth: &str) {
    exc.insert(orth.to_owned(), vec![orth.to_owned()]);
}

/// `BASE_EXCEPTIONS`.
fn base_exceptions() -> Exceptions {
    let mut exc = Exceptions::new();
    for orth in [" ", "\t", "\\t", "\n", "\\n", "\u{2014}", "\u{00a0}"] {
        single(&mut exc, orth);
    }
    for orth in [
        "'", "\\\")", "<space>", "''", "C++", "a.", "b.", "c.", "d.", "e.", "f.", "g.", "h.", "i.",
        "j.", "k.", "l.", "m.", "n.", "o.", "p.", "q.", "r.", "s.", "t.", "u.", "v.", "w.", "x.",
        "y.", "z.", "ä.", "ö.", "ü.",
    ] {
        single(&mut exc, orth);
    }
    // `set(r"""...""".split())`
    for orth in EMOTICONS.split_whitespace() {
        single(&mut exc, orth);
    }
    for u in "cfkCFK".chars() {
        exc.insert(format!("°{u}."), vec!["°".to_owned(), u.to_string(), ".".to_owned()]);
    }
    exc
}

/// `str.title()` for the ASCII words of these tables.
fn title(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars.flat_map(char::to_lowercase)).collect(),
        None => String::new(),
    }
}

fn add(exc: &mut Exceptions, parts: &[&str]) {
    exc.insert(parts.concat(), orths(parts));
}

/// The English `_exc` before `update_exc`.
#[allow(clippy::too_many_lines)]
fn english_exc() -> Exceptions {
    let mut exc = Exceptions::new();
    // Pronouns
    for pron in ["i"] {
        for orth in [pron.to_owned(), title(pron)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "'m"]);
            add(&mut exc, &[o, "m"]);
            add(&mut exc, &[o, "'m", "a"]);
            add(&mut exc, &[o, "m", "a"]);
        }
    }
    for pron in ["i", "you", "he", "she", "it", "we", "they"] {
        for orth in [pron.to_owned(), title(pron)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "'ll"]);
            add(&mut exc, &[o, "ll"]);
            add(&mut exc, &[o, "'ll", "'ve"]);
            add(&mut exc, &[o, "ll", "ve"]);
            add(&mut exc, &[o, "'d"]);
            add(&mut exc, &[o, "d"]);
            add(&mut exc, &[o, "'d", "'ve"]);
            add(&mut exc, &[o, "d", "ve"]);
        }
    }
    for pron in ["i", "you", "we", "they"] {
        for orth in [pron.to_owned(), title(pron)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "'ve"]);
            add(&mut exc, &[o, "ve"]);
        }
    }
    for pron in ["you", "we", "they"] {
        for orth in [pron.to_owned(), title(pron)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "'re"]);
            add(&mut exc, &[o, "re"]);
        }
    }
    for pron in ["he", "she", "it"] {
        for orth in [pron.to_owned(), title(pron)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "'s"]);
            add(&mut exc, &[o, "s"]);
        }
    }
    // W-words, relative pronouns, prepositions etc.
    for (word, morph) in [
        ("who", None),
        ("what", None),
        ("when", None),
        ("where", None),
        ("why", None),
        ("how", None),
        ("there", None),
        ("that", Some("Number=Sing|Person=3")),
        ("this", Some("Number=Sing|Person=3")),
        ("these", Some("Number=Plur|Person=3")),
        ("those", Some("Number=Plur|Person=3")),
    ] {
        for orth in [word.to_owned(), title(word)] {
            let o = orth.as_str();
            if morph != Some("Number=Plur|Person=3") {
                add(&mut exc, &[o, "'s"]);
                add(&mut exc, &[o, "s"]);
            }
            add(&mut exc, &[o, "'ll"]);
            add(&mut exc, &[o, "ll"]);
            add(&mut exc, &[o, "'ll", "'ve"]);
            add(&mut exc, &[o, "ll", "ve"]);
            if morph != Some("Number=Sing|Person=3") {
                add(&mut exc, &[o, "'re"]);
                add(&mut exc, &[o, "re"]);
                add(&mut exc, &[o, "'ve"]);
                add(&mut exc, &[o, "ve"]);
            }
            add(&mut exc, &[o, "'d"]);
            add(&mut exc, &[o, "d"]);
            add(&mut exc, &[o, "'d", "'ve"]);
            add(&mut exc, &[o, "d", "ve"]);
        }
    }
    // Verbs
    for verb in [
        "ca", "could", "do", "does", "did", "had", "may", "might", "must", "need", "ought", "sha",
        "should", "wo", "would",
    ] {
        for orth in [verb.to_owned(), title(verb)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "n't"]);
            add(&mut exc, &[o, "nt"]);
            add(&mut exc, &[o, "n't", "'ve"]);
            add(&mut exc, &[o, "nt", "ve"]);
        }
    }
    for verb in ["could", "might", "must", "should", "would"] {
        for orth in [verb.to_owned(), title(verb)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "'ve"]);
            add(&mut exc, &[o, "ve"]);
        }
    }
    for verb in ["ai", "are", "is", "was", "were", "have", "has", "dare"] {
        for orth in [verb.to_owned(), title(verb)] {
            let o = orth.as_str();
            add(&mut exc, &[o, "n't"]);
            add(&mut exc, &[o, "nt"]);
        }
    }
    // Other contractions with trailing apostrophe
    for word in ["doin", "goin", "nothin", "nuthin", "ol", "somethin"] {
        for orth in [word.to_owned(), title(word)] {
            single(&mut exc, &orth);
            single(&mut exc, &format!("{orth}'"));
        }
    }
    // Other contractions with leading apostrophe
    for word in ["em", "ll", "nuff"] {
        single(&mut exc, word);
        single(&mut exc, &format!("'{word}"));
    }
    // Times
    for h in 1..=12 {
        let hour = h.to_string();
        for period in ["a.m.", "am", "p.m.", "pm"] {
            add(&mut exc, &[&hour, period]);
        }
    }
    // Rest
    for parts in [
        &["y'", "all"][..],
        &["y", "all"],
        &["how", "'d", "'y"],
        &["How", "'d", "'y"],
        &["not", "'ve"],
        &["not", "ve"],
        &["Not", "'ve"],
        &["Not", "ve"],
        &["can", "not"],
        &["Can", "not"],
        &["gon", "na"],
        &["Gon", "na"],
        &["got", "ta"],
        &["Got", "ta"],
        &["let", "'s"],
        &["Let", "'s"],
        &["c'm", "on"],
        &["C'm", "on"],
    ] {
        add(&mut exc, parts);
    }
    for orth in [
        "'S",
        "'s",
        "\u{2018}S",
        "\u{2018}s",
        "and/or",
        "w/o",
        "'re",
        "'Cause",
        "'cause",
        "'cos",
        "'Cos",
        "'coz",
        "'Coz",
        "'cuz",
        "'Cuz",
        "'bout",
        "ma'am",
        "Ma'am",
        "o'clock",
        "O'clock",
        "lovin'",
        "Lovin'",
        "lovin",
        "Lovin",
        "havin'",
        "Havin'",
        "havin",
        "Havin",
        "doin'",
        "Doin'",
        "doin",
        "Doin",
        "goin'",
        "Goin'",
        "goin",
        "Goin",
        "Mt.",
        "Ak.",
        "Ala.",
        "Apr.",
        "Ariz.",
        "Ark.",
        "Aug.",
        "Calif.",
        "Colo.",
        "Conn.",
        "Dec.",
        "Del.",
        "Feb.",
        "Fla.",
        "Ga.",
        "Ia.",
        "Id.",
        "Ill.",
        "Ind.",
        "Jan.",
        "Jul.",
        "Jun.",
        "Kan.",
        "Kans.",
        "Ky.",
        "La.",
        "Mar.",
        "Mass.",
        "Mich.",
        "Minn.",
        "Miss.",
        "N.C.",
        "N.D.",
        "N.H.",
        "N.J.",
        "N.M.",
        "N.Y.",
        "Neb.",
        "Nebr.",
        "Nev.",
        "Nov.",
        "Oct.",
        "Okla.",
        "Ore.",
        "Pa.",
        "S.C.",
        "Sep.",
        "Sept.",
        "Tenn.",
        "Va.",
        "Wash.",
        "Wis.",
    ] {
        single(&mut exc, orth);
    }
    for orth in [
        "'d", "a.m.", "Adm.", "Bros.", "co.", "Co.", "Corp.", "D.C.", "Dr.", "e.g.", "E.g.",
        "E.G.", "Gen.", "Gov.", "i.e.", "I.e.", "I.E.", "Inc.", "Jr.", "Ltd.", "Md.", "Messrs.",
        "Mo.", "Mont.", "Mr.", "Mrs.", "Ms.", "p.m.", "Ph.D.", "Prof.", "Rep.", "Rev.", "Sen.",
        "St.", "vs.", "v.s.",
    ] {
        single(&mut exc, orth);
    }
    for string in [
        "Ill", "ill", "Its", "its", "Hell", "hell", "Shell", "shell", "Shed", "shed", "were",
        "Were", "Well", "well", "Whore", "whore",
    ] {
        exc.remove(string);
    }
    exc
}

/// `expand_exc(excs, "'", "’")`.
fn expand_exc(excs: Exceptions, search: &str, replace: &str) -> Exceptions {
    let mut new_excs = excs.clone();
    for (token_string, tokens) in excs {
        if token_string.contains(search) {
            let fixed = tokens.iter().map(|t| t.replace(search, replace)).collect();
            new_excs.insert(token_string.replace(search, replace), fixed);
        }
    }
    new_excs
}

/// The English `TOKENIZER_EXCEPTIONS`: `update_exc(BASE_EXCEPTIONS, _exc)`.
pub(super) fn english_tokenizer_exceptions() -> Exceptions {
    let mut exc = base_exceptions();
    exc.extend(english_exc());
    expand_exc(exc, "'", "’")
}
