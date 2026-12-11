//! `fetch_url`: the SSRF guard, URL canonicalization, markdown conversion and
//! the fetch path, checked against values produced by Python (`ipaddress`,
//! `requests` 2.34, urllib3 2.8, `urllib.parse` of Python 3.14) and against
//! `markdownify`'s documented conversions.
#![allow(clippy::unwrap_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener};

use deepagents_cli::fetch::{
    self, FETCH_URL_DESCRIPTION, MAX_FETCH_REDIRECTS, SsrfGuard, USER_AGENT, UrlError,
};
use langchain_core::tools::Tool;
use serde_json::{Value, json};

/// `(address, blocked, str(ip_address(address)))` from Python 3.14's `ipaddress`.
const BLOCKED: &[(&str, bool, &str)] = &[
    ("0.0.0.0", true, "0.0.0.0"),
    ("1.1.1.1", false, "1.1.1.1"),
    ("8.8.8.8", false, "8.8.8.8"),
    ("10.1.2.3", true, "10.1.2.3"),
    ("100.64.0.1", true, "100.64.0.1"),
    ("100.127.255.255", true, "100.127.255.255"),
    ("127.0.0.1", true, "127.0.0.1"),
    ("169.254.169.254", true, "169.254.169.254"),
    ("172.16.0.1", true, "172.16.0.1"),
    ("172.32.0.1", false, "172.32.0.1"),
    ("192.0.0.8", true, "192.0.0.8"),
    ("192.0.0.9", false, "192.0.0.9"),
    ("192.0.0.10", false, "192.0.0.10"),
    ("192.0.0.170", true, "192.0.0.170"),
    ("192.0.2.1", true, "192.0.2.1"),
    ("192.88.99.1", false, "192.88.99.1"),
    ("192.168.1.1", true, "192.168.1.1"),
    ("198.18.0.1", true, "198.18.0.1"),
    ("198.51.100.1", true, "198.51.100.1"),
    ("203.0.113.1", true, "203.0.113.1"),
    ("224.0.0.1", true, "224.0.0.1"),
    ("239.255.255.255", true, "239.255.255.255"),
    ("240.0.0.1", true, "240.0.0.1"),
    ("255.255.255.255", true, "255.255.255.255"),
    ("93.184.216.34", false, "93.184.216.34"),
    ("::", true, "::"),
    ("::1", true, "::1"),
    ("::ffff:127.0.0.1", true, "::ffff:127.0.0.1"),
    ("::ffff:8.8.8.8", false, "::ffff:8.8.8.8"),
    ("::127.0.0.1", true, "::7f00:1"),
    ("64:ff9b::808:808", true, "64:ff9b::808:808"),
    ("64:ff9b:1::1", true, "64:ff9b:1::1"),
    ("100::1", true, "100::1"),
    ("2001::1", true, "2001::1"),
    ("2001:1::1", false, "2001:1::1"),
    ("2001:1::3", true, "2001:1::3"),
    ("2001:3::1", false, "2001:3::1"),
    ("2001:4:112::1", false, "2001:4:112::1"),
    ("2001:20::1", false, "2001:20::1"),
    ("2001:db8::1", true, "2001:db8::1"),
    ("2002:a9fe:a9fe::1", true, "2002:a9fe:a9fe::1"),
    ("2002:808:808::1", false, "2002:808:808::1"),
    ("2606:4700::6810:84e5", false, "2606:4700::6810:84e5"),
    ("2a00:1450:4001:82a::200e", false, "2a00:1450:4001:82a::200e"),
    ("3fff::1", true, "3fff::1"),
    ("fc00::1", true, "fc00::1"),
    ("fd12::1", true, "fd12::1"),
    ("fe80::1", true, "fe80::1"),
    ("fec0::1", false, "fec0::1"),
    ("ff02::1", true, "ff02::1"),
    ("4000::1", true, "4000::1"),
    ("e000::1", true, "e000::1"),
    ("2001:30::1", false, "2001:30::1"),
    ("2001:40::1", true, "2001:40::1"),
];

/// `(url, outcome, canonical or message, hostname)` from Python's `_canonical_target`.
const CANONICAL: &[(&str, &str, &str, &str)] = &[
    ("https://example.com", "ok", "https://example.com/", "example.com"),
    (
        "http://Example.COM/a b?q=1 2#frag ment",
        "ok",
        "http://example.com/a%20b?q=1%202#frag%20ment",
        "example.com",
    ),
    ("HTTPS://example.com:443/x", "ok", "https://example.com:443/x", "example.com"),
    ("http://example.com:0080/", "ok", "http://example.com:80/", "example.com"),
    ("http://example.com:/p", "ok", "http://example.com/p", "example.com"),
    ("http://user:p@ss@example.com/", "ok", "http://user:p%40ss@example.com/", "example.com"),
    ("http://example.com/a/../b/./c", "ok", "http://example.com/b/c", "example.com"),
    (
        "http://example.com/%7euser/%2fx%zz",
        "ok",
        "http://example.com/%257Euser/%252Fx%25zz",
        "example.com",
    ),
    ("http://fa\u{df}.de/", "ok", "http://xn--fa-hia.de/", "xn--fa-hia.de"),
    ("http://b\u{fc}cher.de/x", "ok", "http://xn--bcher-kva.de/x", "xn--bcher-kva.de"),
    ("http://[::1]:8080/", "ok", "http://[::1]:8080/", "::1"),
    (
        "http://[fe80::1%25eth0]/",
        "validation",
        "URL 'http://[fe80::1%25eth0]/' has an ambiguous host ('fe80::1%25eth0' vs 'fe80::1%eth0')",
        "",
    ),
    ("http://0x7f.1/", "ok", "http://0x7f.1/", "0x7f.1"),
    ("http://2130706433/", "ok", "http://2130706433/", "2130706433"),
    ("http://example.com/?", "ok", "http://example.com/", "example.com"),
    ("http://example.com/#", "ok", "http://example.com/", "example.com"),
    (
        "ftp://example.com/",
        "validation",
        "URL scheme not allowed: 'ftp' (must be http or https)",
        "",
    ),
    (
        "file:///etc/passwd",
        "validation",
        "URL scheme not allowed: 'file' (must be http or https)",
        "",
    ),
    ("example.com", "validation", "URL scheme not allowed: '' (must be http or https)", ""),
    ("//example.com/x", "validation", "URL scheme not allowed: '' (must be http or https)", ""),
    ("http://", "validation", "URL is missing a hostname", ""),
    ("http:///x", "validation", "URL is missing a hostname", ""),
    ("http://[::1/", "value", "Invalid IPv6 URL", ""),
    ("http://[1.2.3.4]/", "value", "An IPv4 address cannot be in brackets", ""),
    (
        "http://exa mple.com/",
        "validation",
        "Malformed URL 'http://exa mple.com/': Failed to parse: Host 'exa mple.com' contains invalid character ' '",
        "",
    ),
    ("http://ex%61mple.com/", "ok", "http://example.com/", "example.com"),
    (
        "http://127.0.0.1\\@example.com/",
        "validation",
        "URL contains a backslash, which HTTP clients parse inconsistently",
        "",
    ),
    (" http://example.com/lead", "ok", "http://example.com/lead", "example.com"),
    (
        "http://example.com\u{9}/tab",
        "validation",
        "Malformed URL 'http://example.com\\t/tab': Failed to parse: Host 'example.com\\t' contains invalid character '\\t'",
        "",
    ),
    (
        "http://*.example.com/",
        "validation",
        "Malformed URL 'http://*.example.com/': URL has an invalid label.",
        "",
    ),
    (
        "http://.example.com/",
        "validation",
        "Malformed URL 'http://.example.com/': URL has an invalid label.",
        "",
    ),
    (
        "http://example.com:99999/",
        "validation",
        "Malformed URL 'http://example.com:99999/': Failed to parse: http://example.com:99999/",
        "",
    ),
    (
        "http://example.com:65536/",
        "validation",
        "Malformed URL 'http://example.com:65536/': Failed to parse: http://example.com:65536/",
        "",
    ),
    ("http://a@b@c.com/", "ok", "http://a%40b@c.com/", "c.com"),
    (
        "javascript:alert(1)",
        "validation",
        "URL scheme not allowed: 'javascript' (must be http or https)",
        "",
    ),
    (
        "http://example.com/\u{fc}?\u{e4}=\u{f6}#\u{df}",
        "ok",
        "http://example.com/%C3%BC?%C3%A4=%C3%B6#%C3%9F",
        "example.com",
    ),
    (
        "http://[v1.fe]/",
        "validation",
        "Malformed URL 'http://[v1.fe]/': Failed to parse: '[v1.fe]' is not a valid host or port",
        "",
    ),
    ("http://example.com/%41%42%2F", "ok", "http://example.com/AB%2F", "example.com"),
    ("http://EXAMPLE.com./", "ok", "http://example.com./", "example.com."),
    ("http://xn--bcher-kva.de/", "ok", "http://xn--bcher-kva.de/", "xn--bcher-kva.de"),
    ("http://example.com/a%", "ok", "http://example.com/a%25", "example.com"),
    (
        "http://ex%00ample.com/",
        "validation",
        "Malformed URL 'http://ex%00ample.com/': Failed to parse: Host 'ex%00ample.com' contains invalid percent-encoded control character '%00'",
        "",
    ),
    ("http://[::ffff:127.0.0.1]/", "ok", "http://[::ffff:127.0.0.1]/", "::ffff:127.0.0.1"),
    (
        "http://example.com:abc/",
        "validation",
        "Malformed URL 'http://example.com:abc/': Failed to parse: 'example.com:abc' is not a valid host or port",
        "",
    ),
    (
        "http://\u{2100}.example/",
        "value",
        "netloc '\u{2100}.example' contains invalid characters under NFKC normalization",
        "",
    ),
    (
        "http://a\u{3002}b.com/",
        "validation",
        "Malformed URL 'http://a\u{3002}b.com/': Failed to parse: Name 'a\u{3002}b' is not a valid IDNA label",
        "",
    ),
    ("http://example.com/p;params?x", "ok", "http://example.com/p;params?x", "example.com"),
    (
        "http://[a]@example.com/",
        "value",
        "'example.com' does not appear to be an IPv4 or IPv6 address",
        "",
    ),
    (
        "http://example.com/x?y=%E2%82%AC&z=\u{20ac}",
        "ok",
        "http://example.com/x?y=%E2%82%AC&z=%E2%82%AC",
        "example.com",
    ),
];

/// `(url, ok, prepared url or error)` from `requests.Request("GET", url).prepare()`.
const PREPARED: &[(&str, bool, &str)] = &[
    ("https://example.com", true, "https://example.com/"),
    (
        "http://Example.COM/a b?q=1 2#frag ment",
        true,
        "http://example.com/a%20b?q=1%202#frag%20ment",
    ),
    ("HTTPS://example.com:443/x", true, "https://example.com:443/x"),
    ("http://example.com:0080/", true, "http://example.com:80/"),
    ("http://example.com:/p", true, "http://example.com/p"),
    ("http://user:p@ss@example.com/", true, "http://user:p%40ss@example.com/"),
    ("http://example.com/a/../b/./c", true, "http://example.com/b/c"),
    ("http://example.com/%7euser/%2fx%zz", true, "http://example.com/%257Euser/%252Fx%25zz"),
    ("http://fa\u{df}.de/", true, "http://xn--fa-hia.de/"),
    ("http://b\u{fc}cher.de/x", true, "http://xn--bcher-kva.de/x"),
    ("http://[::1]:8080/", true, "http://[::1]:8080/"),
    ("http://[fe80::1%25eth0]/", true, "http://[fe80::1%25eth0]/"),
    ("http://0x7f.1/", true, "http://0x7f.1/"),
    ("http://2130706433/", true, "http://2130706433/"),
    ("http://example.com/?", true, "http://example.com/"),
    ("http://example.com/#", true, "http://example.com/"),
    ("ftp://example.com/", true, "ftp://example.com/"),
    ("file:///etc/passwd", true, "file:///etc/passwd"),
    (
        "example.com",
        false,
        "Invalid URL 'example.com': No scheme supplied. Perhaps you meant https://example.com?",
    ),
    (
        "//example.com/x",
        false,
        "Invalid URL '//example.com/x': No scheme supplied. Perhaps you meant https:////example.com/x?",
    ),
    ("http://", false, "Invalid URL 'http://': No host supplied"),
    ("http:///x", false, "Invalid URL 'http:///x': No host supplied"),
    ("http://[::1/", false, "Failed to parse: '[::1' is not a valid host or port"),
    ("http://[1.2.3.4]/", false, "Failed to parse: '[1.2.3.4]' is not a valid host or port"),
    (
        "http://exa mple.com/",
        false,
        "Failed to parse: Host 'exa mple.com' contains invalid character ' '",
    ),
    ("http://ex%61mple.com/", true, "http://example.com/"),
    ("http://127.0.0.1\\@example.com/", true, "http://127.0.0.1/%5C@example.com/"),
    (" http://example.com/lead", true, "http://example.com/lead"),
    (
        "http://example.com\u{9}/tab",
        false,
        "Failed to parse: Host 'example.com\\t' contains invalid character '\\t'",
    ),
    ("http://*.example.com/", false, "URL has an invalid label."),
    ("http://.example.com/", false, "URL has an invalid label."),
    ("http://example.com:99999/", false, "Failed to parse: http://example.com:99999/"),
    ("http://example.com:65536/", false, "Failed to parse: http://example.com:65536/"),
    ("http://a@b@c.com/", true, "http://a%40b@c.com/"),
    ("javascript:alert(1)", true, "javascript:alert(1)"),
    (
        "http://example.com/\u{fc}?\u{e4}=\u{f6}#\u{df}",
        true,
        "http://example.com/%C3%BC?%C3%A4=%C3%B6#%C3%9F",
    ),
    ("http://[v1.fe]/", false, "Failed to parse: '[v1.fe]' is not a valid host or port"),
    ("http://example.com/%41%42%2F", true, "http://example.com/AB%2F"),
    ("http://EXAMPLE.com./", true, "http://example.com./"),
    ("http://xn--bcher-kva.de/", true, "http://xn--bcher-kva.de/"),
    ("http://example.com/a%", true, "http://example.com/a%25"),
    (
        "http://ex%00ample.com/",
        false,
        "Failed to parse: Host 'ex%00ample.com' contains invalid percent-encoded control character '%00'",
    ),
    ("http://[::ffff:127.0.0.1]/", true, "http://[::ffff:127.0.0.1]/"),
    (
        "http://example.com:abc/",
        false,
        "Failed to parse: 'example.com:abc' is not a valid host or port",
    ),
    (
        "http://\u{2100}.example/",
        false,
        "Failed to parse: Name '\u{2100}' is not a valid IDNA label",
    ),
    (
        "http://a\u{3002}b.com/",
        false,
        "Failed to parse: Name 'a\u{3002}b' is not a valid IDNA label",
    ),
    ("http://example.com/p;params?x", true, "http://example.com/p;params?x"),
    ("http://[a]@example.com/", true, "http://%5Ba%5D@example.com/"),
    (
        "http://example.com/x?y=%E2%82%AC&z=\u{20ac}",
        true,
        "http://example.com/x?y=%E2%82%AC&z=%E2%82%AC",
    ),
];

/// `(base, url, joined)` from Python's `urljoin`.
const JOINED: &[(&str, &str, &str)] = &[
    ("https://a.com/b/c?q", "d", "https://a.com/b/d"),
    ("https://a.com/b/c?q", "../d", "https://a.com/d"),
    ("https://a.com/b/c?q", "/d/./e/../f", "https://a.com/d/f"),
    ("https://a.com/b/c?q", "?x", "https://a.com/b/c?x"),
    ("https://a.com/b/c?q#f", "#y", "https://a.com/b/c?q#y"),
    ("https://a.com/b/c", "//other.com/x", "https://other.com/x"),
    ("https://a.com/b/c", "http://other.com", "http://other.com"),
    ("https://a.com/b/c", "ftp://x/y", "ftp://x/y"),
    ("https://a.com/b/c/", "./", "https://a.com/b/c/"),
    ("https://a.com/b/c", "../../../x", "https://a.com/x"),
    ("https://a.com/", "a//b/../c", "https://a.com/a/c"),
    ("https://a.com/b", ".", "https://a.com/"),
    ("https://a.com/b/c", "javascript:alert(1)", "javascript:alert(1)"),
    ("http://a.com/b", "HTTP://C.com/d", "http://C.com/d"),
    ("https://a.com/b", "https:rel", "https://a.com/rel"),
    ("https://a.com/b/c", "x?", "https://a.com/b/x?"),
];
/// `(html, markdownify(html), _TextExtractor text)`.
const MARKDOWN: &[(&str, &str, &str)] = &[
    (
        "<h1>Title</h1><p>Hello <b>world</b> and <i>you</i>.</p>",
        "Title\u{a}=====\u{a}\u{a}Hello **world** and *you*.",
        "Title\u{a}\u{a}Hello\u{a}\u{a}world\u{a}\u{a}and\u{a}\u{a}you\u{a}\u{a}.",
    ),
    (
        "<html><head><title>T</title><style>p{}</style><script>var a=1<2;</script></head><body><h2>Sub</h2><h3>Third  level</h3><p>x_y*z</p></body></html>",
        "T\u{a}\u{a}Sub\u{a}---\u{a}\u{a}### Third level\u{a}\u{a}x\\_y\\*z",
        "T\u{a}\u{a}Sub\u{a}\u{a}Third level\u{a}\u{a}x_y*z",
    ),
    (
        "<ul><li>a</li><li>b<ul><li>c</li><li>d<ul><li>e</li></ul></li></ul></li></ul><p>after</p>",
        "* a\u{a}* b\u{a}  + c\u{a}  + d\u{a}    - e\u{a}\u{a}after",
        "a\u{a}\u{a}b\u{a}\u{a}c\u{a}\u{a}d\u{a}\u{a}e\u{a}\u{a}after",
    ),
    (
        "<ol start=\"3\"><li>one</li><li>two</li></ol><ol><li>x</li></ol>",
        "3. one\u{a}4. two\u{a}\u{a}1. x",
        "one\u{a}\u{a}two\u{a}\u{a}x",
    ),
    (
        "<p>See <a href=\"https://e.com/a_b\">https://e.com/a_b</a> and <a href=\"/rel\" title='T \"q\"'> link </a> or <a>none</a>.</p>",
        "See <https://e.com/a_b> and  [link](/rel \"T \\\"q\\\"\")  or none.",
        "See\u{a}\u{a}https://e.com/a_b\u{a}\u{a}and\u{a}\u{a}link\u{a}\u{a}or\u{a}\u{a}none\u{a}\u{a}.",
    ),
    (
        "<pre>\u{a}  code  *x*\u{a}\u{a}</pre><p><code>a`b</code> <code>plain</code> <kbd>K</kbd></p>",
        "```\u{a}  code  *x*\u{a}```\u{a}\u{a}`` a`b `` `plain` `K`",
        "code *x*\u{a}\u{a}a`b\u{a}\u{a}plain\u{a}\u{a}K",
    ),
    (
        "<blockquote><p>quoted</p><p>more</p></blockquote>",
        "> quoted\u{a}>\u{a}> more",
        "quoted\u{a}\u{a}more",
    ),
    (
        "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td colspan=\"2\">2</td></tr></table>",
        "| A | B |\u{a}| --- | --- |\u{a}| 1 | 2 | |",
        "A\u{a}\u{a}B\u{a}\u{a}1\u{a}\u{a}2",
    ),
    (
        "<table><thead><tr><td>h1</td></tr></thead><tbody><tr><td>v</td></tr></tbody></table>",
        "| h1 |\u{a}| --- |\u{a}| v |",
        "h1\u{a}\u{a}v",
    ),
    (
        "<table><tbody><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></tbody></table>",
        "|  |  |\u{a}| --- | --- |\u{a}| a | b |\u{a}| c | d |",
        "a\u{a}\u{a}b\u{a}\u{a}c\u{a}\u{a}d",
    ),
    (
        "<p>line<br>break<br/>again</p><hr><img src=\"i.png\" alt=\"Alt\" title=\"Ti\">",
        "line  \u{a}break  \u{a}again\u{a}\u{a}---\u{a}\u{a}![Alt](i.png \"Ti\")",
        "line\u{a}\u{a}break\u{a}\u{a}again",
    ),
    (
        "<div>  lots   of\u{a}\u{a} spaces \u{9} here </div><div><span> inline </span><em> em </em></div>",
        "lots of\u{a}spaces here\u{a}\u{a}inline  *em*",
        "lots of spaces here\u{a}\u{a}inline\u{a}\u{a}em",
    ),
    (
        "<dl><dt>Term\u{a} one</dt><dd>Def line</dd></dl>",
        "Term one\u{a}:   Def line",
        "Term one\u{a}\u{a}Def line",
    ),
    (
        "<p>a &amp; b &lt;c&gt; &copy; &#8364; &nbsp;x</p>",
        "a & b <c> \u{a9} \u{20ac} \u{a0}x",
        "a & b <c> \u{a9} \u{20ac} x",
    ),
    ("<!DOCTYPE html><!-- comment --><p>after comment</p>", "after comment", "after comment"),
    (
        "text only with - dash # hash 1. one",
        "text only with - dash # hash 1. one",
        "text only with - dash # hash 1. one",
    ),
    (
        "<h1><a href=\"#\">Anchor</a> <img src=x alt=y></h1><table><tr><td><p>para</p><img src=z alt=w></td></tr></table>",
        "[Anchor](#) y\u{a}=============\u{a}\u{a}|  |\u{a}| --- |\u{a}| para w |",
        "Anchor\u{a}\u{a}para",
    ),
    (
        "<video src=\"v.mp4\" poster=\"p.jpg\">Vid</video><video><source src=\"s.mp4\">Src</video>",
        "[![Vid](p.jpg)](v.mp4)[Src](s.mp4)",
        "Vid\u{a}\u{a}Src",
    ),
    (
        "<q>quote</q> <del>gone</del> <s>struck</s> <sub>2</sub> <sup>3</sup> <strong>s</strong>",
        "\"quote\" ~~gone~~ ~~struck~~ 2 3 **s**",
        "quote\u{a}\u{a}gone\u{a}\u{a}struck\u{a}\u{a}2\u{a}\u{a}3\u{a}\u{a}s",
    ),
    (
        "<p>unclosed <b>bold <i>both</p> tail",
        "unclosed **bold *both***\u{a}\u{a}tail",
        "unclosed\u{a}\u{a}bold\u{a}\u{a}both\u{a}\u{a}tail",
    ),
    ("<div><p>one<p>two</div>", "one\u{a}\u{a}two", "one\u{a}\u{a}two"),
    ("<br></br><br><p>x</p></br>", "  \u{a}  \u{a}\u{a}x", "x"),
    (
        "<h7>seven</h7><h10>ten</h10><h2></h2>",
        "###### seven\u{a}\u{a}###### ten",
        "seven\u{a}\u{a}ten",
    ),
    (
        "<ul><li></li><li><p>para in li</p><p>second</p></li></ul>",
        "* para in li\u{a}\u{a}  second",
        "para in li\u{a}\u{a}second",
    ),
    (
        "<section><article>Art</article></section><figure><img src=a alt=b><figcaption>Cap</figcaption></figure>",
        "Art\u{a}\u{a}![b](a)\u{a}\u{a}Cap",
        "Art\u{a}\u{a}Cap",
    ),
    (
        "<p>a</p>\u{a}\u{a}\u{a}<p>b</p>   <span>c</span>",
        "a\u{a}\u{a}b\u{a}\u{a}c",
        "a\u{a}\u{a}b\u{a}\u{a}c",
    ),
    (
        "<textarea>  <b>raw</b>  </textarea><title>T &amp; t</title>",
        " <b>raw</b> T & t",
        "<b>raw</b>\u{a}\u{a}T & t",
    ),
    (
        "<![CDATA[cdata *text*]]><?xml version=\"1.0\"?><p>p</p>",
        "cdata \\*text\\*xml version=\"1.0\"?\u{a}\u{a}p",
        "p",
    ),
    (
        "<pre><code class=\"lang\">fn main() {\u{a}    x_y\u{a}}</code></pre>",
        "```\u{a}fn main() {\u{a}    x_y\u{a}}\u{a}```",
        "fn main() { x_y }",
    ),
    (
        "<p>\u{a0}nbsp\u{a0}</p><p>tab\u{9}here</p>",
        "\u{a0}nbsp\u{a}\u{a}tab here",
        "nbsp\u{a}\u{a}tab here",
    ),
    (
        "<list><li>in list</li></list><div>next</div>",
        "- in list\u{a}\u{a}next",
        "in list\u{a}\u{a}next",
    ),
    (
        "<ul><li>a</li></ul>text after list",
        "* a\u{a}\u{a}text after list",
        "a\u{a}\u{a}text after list",
    ),
    (
        "<td>stray cell</td><tr><td>stray row</td></tr>",
        " stray cell || stray row |",
        "stray cell\u{a}\u{a}stray row",
    ),
    (
        "<a href=\"x\"><b>bold link</b></a><a href=\"\">empty href</a>",
        "[**bold link**](x)empty href",
        "bold link\u{a}\u{a}empty href",
    ),
    ("<div>a<!---->b</div>", "ab", "a\u{a}\u{a}b"),
    (
        "<noscript>ns</noscript><template>tp</template><iframe><p>raw</p></iframe>",
        "nstp<p>raw</p>",
        "<p>raw</p>",
    ),
    ("", "", ""),
    ("   ", " ", ""),
    ("<p></p>", "", ""),
];

#[test]
fn blocked_addresses_match_python_ipaddress() {
    for (address, blocked, shown) in BLOCKED {
        let ip: IpAddr = address.parse().unwrap();
        assert_eq!(fetch::is_blocked_ip(ip), *blocked, "{address}");
        assert_eq!(ip.to_string(), *shown, "{address}");
    }
}

#[test]
fn canonical_target_matches_python() {
    for (url, outcome, value, hostname) in CANONICAL {
        let got = fetch::canonical_target(url);
        match *outcome {
            "ok" => assert_eq!(got, Ok(((*value).to_owned(), (*hostname).to_owned())), "{url:?}"),
            "validation" => {
                assert_eq!(got, Err(UrlError::Validation((*value).to_owned())), "{url:?}")
            }
            _ => assert_eq!(got, Err(UrlError::Value((*value).to_owned())), "{url:?}"),
        }
    }
}

#[test]
fn prepare_url_matches_requests() {
    for (url, ok, value) in PREPARED {
        let got = fetch::prepare_url(url);
        if *ok {
            assert_eq!(got, Ok((*value).to_owned()), "{url:?}");
        } else {
            assert_eq!(got, Err((*value).to_owned()), "{url:?}");
        }
    }
}

#[test]
fn urljoin_matches_python() {
    for (base, url, joined) in JOINED {
        assert_eq!(fetch::urljoin(base, url).unwrap(), *joined, "{base} + {url}");
    }
    assert_eq!(
        fetch::urljoin("http://a.com/", "http://[::1/"),
        Err(UrlError::Value("Invalid IPv6 URL".into()))
    );
}

#[test]
fn markdownify_matches_documented_conversions() {
    for (html, markdown, text) in MARKDOWN {
        assert_eq!(fetch::markdownify(html).unwrap(), *markdown, "{html:?}");
        assert_eq!(fetch::html_to_markdown_content(html).unwrap(), *markdown, "{html:?}");
        assert_eq!(fetch::extract_text(html), *text, "{html:?}");
    }
}

#[test]
fn deep_nesting_falls_back_to_text_extraction() {
    let depth = fetch::MARKDOWNIFY_MAX_DEPTH + 30;
    let html = format!(
        "{}<script>x()</script>deep <b>text</b>{}",
        "<div>".repeat(depth),
        "</div>".repeat(depth)
    );
    assert_eq!(fetch::markdownify(&html), Err(fetch::MarkdownifyError::Recursion));
    assert_eq!(fetch::html_to_markdown_content(&html).unwrap(), "deep\n\ntext");

    let shallow = format!("{}<b>ok</b>{}", "<span>".repeat(100), "</span>".repeat(100));
    assert_eq!(fetch::html_to_markdown_content(&shallow).unwrap(), "**ok**");

    // The deepest nesting markdownify still converts (the text node counts),
    // on a 2 MiB thread.
    let depth = fetch::MARKDOWNIFY_MAX_DEPTH;
    let limit = format!("{}<b>ok</b>{}", "<div>".repeat(depth - 2), "</div>".repeat(depth - 2));
    assert_eq!(fetch::markdownify(&limit).unwrap(), "**ok**");
}

#[test]
fn markdownify_type_errors_escape_like_python() {
    let error = fetch::markdownify("<soup>x</soup>").unwrap_err();
    assert!(matches!(error, fetch::MarkdownifyError::Type(_)));
    // The cache is empty for the first lookup, so `convert_fn_cache` is falsy.
    assert_eq!(fetch::markdownify("<fn-cache>x</fn-cache>").unwrap(), "x");
    assert!(fetch::markdownify("<fn-cache><b>x</b></fn-cache>").is_err());
}

#[test]
fn hostnames_are_idna_encoded_like_requests() {
    assert_eq!(fetch::encode_hostname("example.com").unwrap(), "example.com");
    assert_eq!(fetch::encode_hostname("faß.de").unwrap(), "xn--fa-hia.de");
    assert_eq!(fetch::encode_hostname("Bücher.de").unwrap(), "xn--bcher-kva.de");
    assert!(
        matches!(fetch::encode_hostname("a\u{200d}.de"), Err(UrlError::Validation(m)) if m.starts_with("Could not encode hostname 'a\\u200d.de' as IDNA: "))
    );
}

#[test]
fn validate_url_rejects_internal_targets() {
    let blocked = |url: &str, host: &str, ip: &str| {
        assert_eq!(
            fetch::validate_url(url),
            Err(UrlError::Validation(format!(
                "URL hostname '{host}' resolves to blocked address {ip} (private, loopback, \
                 link-local, reserved, or non-global range)"
            ))),
            "{url}"
        );
    };
    blocked("http://127.0.0.1/", "127.0.0.1", "127.0.0.1");
    blocked("http://169.254.169.254/latest/meta-data/", "169.254.169.254", "169.254.169.254");
    blocked("http://[::1]:8080/", "::1", "::1");
    blocked("http://[::ffff:127.0.0.1]/", "::ffff:127.0.0.1", "::ffff:127.0.0.1");
    blocked("http://10.0.0.1/", "10.0.0.1", "10.0.0.1");
    blocked("http://0.0.0.0/", "0.0.0.0", "0.0.0.0");
    assert!(
        matches!(fetch::validate_url("http://localhost/"), Err(UrlError::Validation(m)) if m.contains("resolves to blocked address"))
    );
    assert_eq!(
        fetch::validate_url("ftp://example.com/"),
        Err(UrlError::Validation("URL scheme not allowed: 'ftp' (must be http or https)".into()))
    );
    assert_eq!(
        fetch::validate_url_with("http://8.8.8.8/", &SsrfGuard::default()),
        Ok(vec!["8.8.8.8".to_owned()])
    );
}

#[test]
fn resolution_failures_and_empty_answers_are_validation_errors() {
    let guard = SsrfGuard { resolve: |_| Ok(Vec::new()), is_blocked: fetch::is_blocked_ip };
    assert_eq!(
        fetch::resolve_validated_ips_with("empty.test", "http://empty.test/", &guard),
        Err(UrlError::Validation("Hostname 'empty.test' resolved to no addresses".into()))
    );
    let guard = SsrfGuard {
        resolve: |_| Err(std::io::Error::other("getaddrinfo failed")),
        is_blocked: fetch::is_blocked_ip,
    };
    assert_eq!(
        fetch::resolve_validated_ips_with("nx.test", "http://nx.test/", &guard),
        Err(UrlError::Validation(
            "Could not resolve hostname 'nx.test': getaddrinfo failed".into()
        ))
    );
}

// --- the fetch path, against a local server ------------------------------

/// Resolves the `.test` names of these tests: `evil.test` to a private
/// address, the others to the loopback server.
fn test_resolve(host: &str) -> std::io::Result<Vec<IpAddr>> {
    match host {
        "fetch.test" | "other.test" => Ok(vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]),
        "evil.test" => Ok(vec![IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))]),
        _ => Err(std::io::Error::other("unknown test host")),
    }
}

/// Python's rules, except that the loopback test server is reachable.
fn test_blocked(ip: IpAddr) -> bool {
    ip != IpAddr::V4(Ipv4Addr::LOCALHOST) && fetch::is_blocked_ip(ip)
}

const GUARD: SsrfGuard = SsrfGuard { resolve: test_resolve, is_blocked: test_blocked };

/// A one-thread HTTP/1.1 server answering from the request line and headers.
fn serve() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            if reader.read_line(&mut request_line).is_err() {
                continue;
            }
            let mut headers = Vec::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).is_err() || line == "\r\n" || line.is_empty() {
                    break;
                }
                headers.push(line.trim_end().to_owned());
            }
            let header = |name: &str| {
                headers
                    .iter()
                    .find_map(|h| {
                        let (k, v) = h.split_once(':')?;
                        k.eq_ignore_ascii_case(name).then(|| v.trim().to_owned())
                    })
                    .unwrap_or_default()
            };
            let path = request_line.split(' ').nth(1).unwrap_or("/").to_owned();
            let (status, extra, body): (&str, String, Vec<u8>) = match path.as_str() {
                "/page" => (
                    "200 OK",
                    "Content-Type: text/html; charset=utf-8\r\n".into(),
                    "<h1>Hi</h1><p>caf\u{e9} <b>x</b></p>".as_bytes().to_vec(),
                ),
                "/latin" => (
                    "200 OK",
                    "Content-Type: text/html\r\n".into(),
                    "caf\u{e9}".as_bytes().to_vec(),
                ),
                "/ua" => (
                    "200 OK",
                    "Content-Type: text/plain; charset=utf-8\r\n".into(),
                    header("user-agent").into_bytes(),
                ),
                "/redirect" => ("302 Found", "Location: final?x=1\r\n".into(), Vec::new()),
                "/final?x=1" => (
                    "200 OK",
                    "Content-Type: text/html; charset=utf-8\r\n".into(),
                    b"<p>done</p>".to_vec(),
                ),
                "/to-evil" => {
                    ("301 Moved Permanently", "Location: http://evil.test/\r\n".into(), Vec::new())
                }
                "/to-other" => (
                    "307 Temporary Redirect",
                    format!(
                        "Location: http://other.test:{}/page\r\n",
                        header("host").rsplit(':').next().unwrap_or("")
                    ),
                    Vec::new(),
                ),
                "/loop" => ("302 Found", "Location: /loop\r\n".into(), Vec::new()),
                "/no-location" => ("303 See Other", String::new(), Vec::new()),
                "/missing" => ("404 Not Found", String::new(), b"nope".to_vec()),
                "/weird" => ("599 Totally Weird", String::new(), Vec::new()),
                "/set-cookie" => (
                    "302 Found",
                    "Location: /cookie\r\nSet-Cookie: sid=abc; Path=/\r\n".into(),
                    Vec::new(),
                ),
                "/cookie" => (
                    "200 OK",
                    "Content-Type: text/plain; charset=utf-8\r\n".into(),
                    header("cookie").into_bytes(),
                ),
                "/empty" => ("200 OK", "Content-Type: text/html\r\n".into(), Vec::new()),
                _ => ("500 Internal Server Error", String::new(), Vec::new()),
            };
            let head = format!(
                "HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
            let _ = stream.flush();
            let mut sink = [0u8; 1];
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(10)));
            let _ = stream.read(&mut sink);
        }
    });
    port
}

async fn fetch(url: &str) -> Value {
    fetch::fetch_url_with(url, 30, &GUARD).await.unwrap()
}

#[tokio::test]
async fn fetches_page_as_markdown() {
    let port = serve();
    let url = format!("http://fetch.test:{port}/page");
    assert_eq!(
        fetch(&url).await,
        json!({
            "url": url,
            "markdown_content": "Hi\n==\n\ncaf\u{e9} **x**",
            "status_code": 200,
            "content_length": 17,
        })
    );
    // Keys in Python's order.
    let keys: Vec<String> = fetch(&url).await.as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys, ["url", "markdown_content", "status_code", "content_length"]);
}

#[tokio::test]
async fn decodes_like_requests_and_sends_the_user_agent() {
    let port = serve();
    // text/* without a charset is ISO-8859-1 in requests.
    let latin = fetch(&format!("http://fetch.test:{port}/latin")).await;
    assert_eq!(latin["markdown_content"], "caf\u{c3}\u{a9}");
    let ua = fetch(&format!("http://fetch.test:{port}/ua")).await;
    assert_eq!(ua["markdown_content"], USER_AGENT);
    let empty = fetch(&format!("http://fetch.test:{port}/empty")).await;
    assert_eq!(empty["markdown_content"], "");
    assert_eq!(empty["content_length"], 0);
}

#[tokio::test]
async fn follows_and_revalidates_redirects() {
    let port = serve();
    let done = fetch(&format!("http://fetch.test:{port}/redirect")).await;
    assert_eq!(done["url"], format!("http://fetch.test:{port}/final?x=1"));
    assert_eq!(done["markdown_content"], "done");

    let other = fetch(&format!("http://fetch.test:{port}/to-other")).await;
    assert_eq!(other["url"], format!("http://other.test:{port}/page"));

    let start = format!("http://fetch.test:{port}/to-evil");
    assert_eq!(
        fetch(&start).await,
        json!({
            "error": "Fetch URL error: URL hostname 'evil.test' resolves to blocked address \
                      10.0.0.1 (private, loopback, link-local, reserved, or non-global range)",
            "url": start,
            "category": "validation",
        })
    );

    let start = format!("http://fetch.test:{port}/loop");
    assert_eq!(
        fetch(&start).await,
        json!({
            "error": format!("Fetch URL error: Exceeded {MAX_FETCH_REDIRECTS} redirects starting from '{start}'"),
            "url": start,
            "category": "redirects",
        })
    );

    let start = format!("http://fetch.test:{port}/no-location");
    assert_eq!(
        fetch(&start).await["error"],
        format!(
            "Fetch URL error: Redirect response (status 303) at '{start}' is missing a Location header"
        )
    );
}

#[tokio::test]
async fn cookies_carry_across_hops_like_a_session() {
    let port = serve();
    let reply = fetch(&format!("http://fetch.test:{port}/set-cookie")).await;
    assert_eq!(reply["markdown_content"], "sid=abc");
}

#[tokio::test]
async fn http_errors_are_network_errors() {
    let port = serve();
    let url = format!("http://fetch.test:{port}/missing");
    assert_eq!(
        fetch(&url).await,
        json!({
            "error": format!("Fetch URL error: 404 Client Error: Not Found for url: {url}"),
            "url": url,
            "category": "network",
        })
    );
    let url = format!("http://fetch.test:{port}/weird");
    assert_eq!(
        fetch(&url).await["error"],
        format!("Fetch URL error: 599 Server Error: Totally Weird for url: {url}")
    );
    // Nothing listens on this port: a connection error.
    let closed = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let reply = fetch(&format!("http://fetch.test:{closed}/")).await;
    assert_eq!(reply["category"], "network");
    assert!(reply["error"].as_str().unwrap().starts_with("Fetch URL error: "));
}

#[tokio::test]
async fn default_guard_blocks_loopback_and_uncaught_errors_fail_the_call() {
    let port = serve();
    let url = format!("http://127.0.0.1:{port}/page");
    let reply = fetch::fetch_url(&url, 30).await.unwrap();
    assert_eq!(reply["category"], "validation");
    assert_eq!(
        reply["error"],
        "Fetch URL error: URL hostname '127.0.0.1' resolves to blocked address 127.0.0.1 \
         (private, loopback, link-local, reserved, or non-global range)"
    );
    assert!(fetch::fetch_url("http://[::1/", 30).await.is_err());
    assert!(
        fetch::fetch_url_with(&format!("http://fetch.test:{port}/page"), 0, &GUARD).await.is_err()
    );
    let scheme = fetch::fetch_url("file:///etc/passwd", 30).await.unwrap();
    assert_eq!(
        scheme,
        json!({
            "error": "Fetch URL error: URL scheme not allowed: 'file' (must be http or https)",
            "url": "file:///etc/passwd",
            "category": "validation",
        })
    );
}

#[tokio::test]
async fn the_tool_matches_python() {
    let tool = fetch::fetch_url_tool().unwrap();
    let definition = tool.definition();
    assert_eq!(definition.name, "fetch_url");
    assert_eq!(definition.description, FETCH_URL_DESCRIPTION);
    let properties = &definition.parameters["properties"];
    assert_eq!(
        properties["url"]["description"],
        "The URL to fetch (must be a valid HTTP/HTTPS URL)."
    );
    assert_eq!(properties["timeout"]["description"], "Request timeout in seconds.");
    assert_eq!(properties["timeout"]["default"], 30);
    assert_eq!(definition.parameters["required"], json!(["url"]));

    let reply = tool.call(json!({"url": "http://127.0.0.1/"})).await.unwrap();
    let reply: Value = serde_json::from_str(&reply).unwrap();
    assert_eq!(reply["category"], "validation");
    let reply = tool.call(json!({"url": "http://10.0.0.1/", "timeout": "5"})).await.unwrap();
    assert!(reply.contains("blocked address 10.0.0.1"));
}

/// What a raw test server does after reading the request head.
#[derive(Clone, Copy)]
enum After {
    /// Write the bytes and close.
    Close(&'static [u8]),
    /// Write the bytes and stay silent for a while.
    Stall(&'static [u8]),
    /// Read one packet of whatever comes, write the bytes, linger, close.
    Early(&'static [u8]),
}

/// A server answering every connection with raw bytes.
fn raw_server(after: After) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            std::thread::spawn(move || {
                if let After::Early(bytes) = after {
                    let mut packet = [0u8; 4096];
                    let _ = stream.read(&mut packet);
                    let _ = stream.write_all(bytes);
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    return;
                }
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && head.len() < 65536 {
                    match stream.read(&mut byte) {
                        Ok(1) => head.push(byte[0]),
                        _ => break,
                    }
                }
                match after {
                    After::Close(bytes) => {
                        let _ = stream.write_all(bytes);
                    }
                    After::Early(_) => {}
                    After::Stall(bytes) => {
                        let _ = stream.write_all(bytes);
                        std::thread::sleep(std::time::Duration::from_secs(4));
                    }
                }
            });
        }
    });
    port
}

async fn network_error(url: &str, timeout: i64) -> String {
    let reply = fetch::fetch_url_with(url, timeout, &GUARD).await.unwrap();
    assert_eq!(reply["category"], "network", "{reply}");
    reply["error"].as_str().unwrap().strip_prefix("Fetch URL error: ").unwrap().to_owned()
}

#[tokio::test]
async fn connection_failures_read_like_requests() {
    // Recorded from requests 2.34.2 / urllib3 2.8.0 against the same servers.
    let closed = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let error = network_error(&format!("http://fetch.test:{closed}/x?y=1#f"), 30).await;
    let os = if cfg!(windows) { "[WinError 10061] " } else { "[Errno " };
    let prefix = format!(
        "HTTPConnectionPool(host='fetch.test', port={closed}): Max retries exceeded with url: \
         /x?y=1 (Caused by NewConnectionError(\"HTTPConnection(host='fetch.test', \
         port={closed}): Failed to establish a new connection: {os}"
    );
    assert!(error.starts_with(&prefix), "{error}");
    assert!(error.ends_with("\"))") && !error.contains("os error"), "{error}");

    let port = raw_server(After::Close(b""));
    assert_eq!(
        network_error(&format!("http://fetch.test:{port}/a"), 30).await,
        "('Connection aborted.', RemoteDisconnected('Remote end closed connection without \
         response'))"
    );

    let port = raw_server(After::Close(b"garbage\r\n\r\n"));
    let error = network_error(&format!("http://fetch.test:{port}/a"), 30).await;
    assert!(error.starts_with("('Connection aborted.', BadStatusLine("), "{error}");

    // A TLS handshake with a plain HTTP server.
    let port = raw_server(After::Early(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n"));
    assert_eq!(
        network_error(&format!("https://fetch.test:{port}/a"), 30).await,
        format!(
            "HTTPSConnectionPool(host='fetch.test', port={port}): Max retries exceeded with url: \
             /a (Caused by SSLError(SSLError(1, '[SSL: WRONG_VERSION_NUMBER] wrong version \
             number (_ssl.c:1082)')))"
        )
    );
}

#[tokio::test]
async fn broken_bodies_and_timeouts_read_like_requests() {
    let port = raw_server(After::Close(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc"));
    assert_eq!(
        network_error(&format!("http://fetch.test:{port}/a"), 30).await,
        "('Connection broken: IncompleteRead(3 bytes read, 7 more expected)', IncompleteRead(3 \
         bytes read, 7 more expected))"
    );
    let port = raw_server(After::Close(
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nabcde\r\n",
    ));
    assert_eq!(
        network_error(&format!("http://fetch.test:{port}/a"), 30).await,
        "Response ended prematurely"
    );
    let port = raw_server(After::Stall(b""));
    assert_eq!(
        network_error(&format!("http://fetch.test:{port}/a"), 1).await,
        format!(
            "HTTPConnectionPool(host='fetch.test', port={port}): Read timed out. (read timeout=1)"
        )
    );
    // A server that never answers the TLS handshake.
    let port = raw_server(After::Stall(b""));
    assert_eq!(
        network_error(&format!("https://fetch.test:{port}/a"), 1).await,
        format!(
            "HTTPSConnectionPool(host='fetch.test', port={port}): Read timed out. (read timeout=1)"
        )
    );
    let port = raw_server(After::Stall(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc"));
    assert_eq!(
        network_error(&format!("http://fetch.test:{port}/a"), 1).await,
        format!("HTTPConnectionPool(host='fetch.test', port={port}): Read timed out.")
    );
}

/// `(name, body hex, charset_normalizer.detect(body)["encoding"], Response.text)`
/// recorded with requests 2.34.2 and charset_normalizer 3.5.2 for bodies
/// without a declared charset.
const APPARENT: &[(&str, &str, &str, &str)] = &[
    (
        "ascii",
        "3c68746d6c3e3c626f64793e48656c6c6f20776f726c643c2f626f64793e3c2f68746d6c3e",
        "ascii",
        "<html><body>Hello world</body></html>",
    ),
    (
        "utf8",
        "3c703ec38761207661207472c3a873206269656e2c206d657263692e204772c3b6c39f6520e697a5e69cace8aa9e3c2f703e",
        "utf-8",
        "<p>\u{c7}a va tr\u{e8}s bien, merci. Gr\u{f6}\u{df}e \u{65e5}\u{672c}\u{8a9e}</p>",
    ),
    ("utf8_bom", "efbbbf3c703e686920636166c3a93c2f703e", "UTF-8-SIG", "<p>hi caf\u{e9}</p>"),
    (
        "utf16_bom",
        "fffe3c0070003e00680065006c006c006f0020007700f60072006c0064003c002f0070003e00",
        "UTF-16",
        "<p>hello w\u{f6}rld</p>",
    ),
    (
        "latin1_fr",
        "3c703e4c6520636166e920657374207472e87320626f6e2c20e0206c61206672616ee7616973652e204ff920657374206c61206269626c696f7468e87175653f20c96ce876652c20676172e76f6e2c2064e96ae02e3c2f703e",
        "cp1257",
        "<p>Le caf\u{e9} est tr\u{10d}s bon, \u{105} la fran\u{113}aise. O\u{142} est la biblioth\u{10d}que? \u{c9}l\u{10d}ve, gar\u{113}on, d\u{e9}j\u{105}.</p>",
    ),
    (
        "cp1252_quotes",
        "3c703e93536d6172742071756f74657394209720616e6420616e20656d20646173688520706c757320803520616e64206e61ef766520636166e92e3c2f703e",
        "windows-1250",
        "<p>\u{201c}Smart quotes\u{201d} \u{2014} and an em dash\u{2026} plus \u{20ac}5 and na\u{10f}ve caf\u{e9}.</p>",
    ),
    (
        "cp1251_ru",
        "3c703ecff0e8e2e5f22c20eae0ea20e4e5ebe03f20ddf2ee20f2e5f1f2eee2e0ff20f1f2f0e0ede8f6e020ede020f0f3f1f1eaeeec20ffe7fbeae520e4ebff20eff0eee2e5f0eae82e3c2f703e",
        "windows-1251",
        "<p>\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}, \u{43a}\u{430}\u{43a} \u{434}\u{435}\u{43b}\u{430}? \u{42d}\u{442}\u{43e} \u{442}\u{435}\u{441}\u{442}\u{43e}\u{432}\u{430}\u{44f} \u{441}\u{442}\u{440}\u{430}\u{43d}\u{438}\u{446}\u{430} \u{43d}\u{430} \u{440}\u{443}\u{441}\u{441}\u{43a}\u{43e}\u{43c} \u{44f}\u{437}\u{44b}\u{43a}\u{435} \u{434}\u{43b}\u{44f} \u{43f}\u{440}\u{43e}\u{432}\u{435}\u{440}\u{43a}\u{438}.</p>",
    ),
    (
        "koi8r_ru",
        "3c703ef0d2c9d7c5d42c20cbc1cb20c4c5ccc13f20fcd4cf20d4c5d3d4cfd7c1d120d3d4d2c1cec9c3c120cec120d2d5d3d3cbcfcd20d1dad9cbc520c4ccd120d0d2cfd7c5d2cbc92e3c2f703e",
        "shift_jis_2004",
        "<p>\u{5d39}\u{ff89}\u{ff97}\u{ff85}\u{ff94}, \u{ff8b}\u{ff81}\u{ff8b} \u{ff84}\u{ff85}\u{ff8c}\u{ff81}? \u{9e9b}\u{ff8f} \u{ff94}\u{ff85}\u{ff93}\u{ff94}\u{ff8f}\u{ff97}\u{ff81}\u{ff91} \u{ff93}\u{ff94}\u{ff92}\u{ff81}\u{ff8e}\u{ff89}\u{ff83}\u{ff81} \u{ff8e}\u{ff81} \u{ff92}\u{ff95}\u{ff93}\u{ff93}\u{ff8b}\u{ff8f}\u{ff8d} \u{ff91}\u{ff9a}\u{ff99}\u{ff8b}\u{ff85} \u{ff84}\u{ff8c}\u{ff91} \u{ff90}\u{ff92}\u{ff8f}\u{ff97}\u{ff85}\u{ff92}\u{ff8b}\u{ff89}.</p>",
    ),
    (
        "sjis_ja",
        "3c703e82b182ea82cd93fa967b8cea82cc8365835883678379815b835782c582b7814295b68e9a8352815b836882cc94bb92e882f08a6d944682b582dc82b781423c2f703e",
        "CP932",
        "<p>\u{3053}\u{308c}\u{306f}\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30b9}\u{30c8}\u{30da}\u{30fc}\u{30b8}\u{3067}\u{3059}\u{3002}\u{6587}\u{5b57}\u{30b3}\u{30fc}\u{30c9}\u{306e}\u{5224}\u{5b9a}\u{3092}\u{78ba}\u{8a8d}\u{3057}\u{307e}\u{3059}\u{3002}</p>",
    ),
    (
        "eucjp_ja",
        "3c703ea4b3a4eca4cfc6fccbdcb8eca4cea5c6a5b9a5c8a5daa1bca5b8a4c7a4b9a1a3cab8bbfaa5b3a1bca5c9a4cec8bdc4eaa4f2b3cec7a7a4b7a4dea4b9a1a33c2f703e",
        "euc_jis_2004",
        "<p>\u{3053}\u{308c}\u{306f}\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30b9}\u{30c8}\u{30da}\u{30fc}\u{30b8}\u{3067}\u{3059}\u{3002}\u{6587}\u{5b57}\u{30b3}\u{30fc}\u{30c9}\u{306e}\u{5224}\u{5b9a}\u{3092}\u{78ba}\u{8a8d}\u{3057}\u{307e}\u{3059}\u{3002}</p>",
    ),
    (
        "gbk_zh",
        "3c703ed5e2cac7d2bbb8f6d6d0cec4b2e2cad4d2b3c3e6a3acd3c3d3dabcecb2e9d7d6b7fbb1e0c2ebb5c4bcecb2e2bde1b9fba1a33c2f703e",
        "GB18030",
        "<p>\u{8fd9}\u{662f}\u{4e00}\u{4e2a}\u{4e2d}\u{6587}\u{6d4b}\u{8bd5}\u{9875}\u{9762}\u{ff0c}\u{7528}\u{4e8e}\u{68c0}\u{67e5}\u{5b57}\u{7b26}\u{7f16}\u{7801}\u{7684}\u{68c0}\u{6d4b}\u{7ed3}\u{679c}\u{3002}</p>",
    ),
    (
        "big5_zh",
        "3c703eb36fac4fa440add3a4a4a4e5b4fab8d5adb6adb1a141a5cea9f3c0cbac64a672a4b8bd73bd58aabab0bbb4fab5b2aa47a1433c2f703e",
        "Big5",
        "<p>\u{9019}\u{662f}\u{4e00}\u{500b}\u{4e2d}\u{6587}\u{6e2c}\u{8a66}\u{9801}\u{9762}\u{ff0c}\u{7528}\u{65bc}\u{6aa2}\u{67e5}\u{5b57}\u{5143}\u{7de8}\u{78bc}\u{7684}\u{5075}\u{6e2c}\u{7d50}\u{679c}\u{3002}</p>",
    ),
    (
        "euckr_ko",
        "3c703ec0ccb0cdc0ba20c7d1b1b9beee20c5d7bdbac6ae20c6e4c0ccc1f6c0d4b4cfb4d92e20b9aec0da20c0cec4dab5f920b0a8c1f6b8a620c8aec0cec7d5b4cfb4d92e3c2f703e",
        "CP949",
        "<p>\u{c774}\u{ac83}\u{c740} \u{d55c}\u{ad6d}\u{c5b4} \u{d14c}\u{c2a4}\u{d2b8} \u{d398}\u{c774}\u{c9c0}\u{c785}\u{b2c8}\u{b2e4}. \u{bb38}\u{c790} \u{c778}\u{cf54}\u{b529} \u{ac10}\u{c9c0}\u{b97c} \u{d655}\u{c778}\u{d569}\u{b2c8}\u{b2e4}.</p>",
    ),
    (
        "greek",
        "3c703ec1f5f4de20e5dfede1e920ece9e120e4efeae9ece1f3f4e9eade20f3e5ebdfe4e120f3f4e120e5ebebe7ede9eadc20e3e9e120ddebe5e3f7ef2e3c2f703e",
        "ISO-8859-5",
        "<p>\u{421}\u{455}\u{454}\u{43e} \u{445}\u{43f}\u{44d}\u{441}\u{449} \u{44c}\u{449}\u{441} \u{444}\u{44f}\u{44a}\u{449}\u{44c}\u{441}\u{453}\u{454}\u{449}\u{44a}\u{43e} \u{453}\u{445}\u{44b}\u{43f}\u{444}\u{441} \u{453}\u{454}\u{441} \u{445}\u{44b}\u{44b}\u{447}\u{44d}\u{449}\u{44a}\u{43c} \u{443}\u{449}\u{441} \u{43d}\u{44b}\u{445}\u{443}\u{457}\u{44f}.</p>",
    ),
    (
        "cp1250_pl",
        "3c703e5a61bff3b3e62067ea9c6cb9206a619ff12e20546f206a65737420706f6c736b61207374726f6e6120746573746f776120646f207370726177647a656e6961206b6f646f77616e69612e3c2f703e",
        "windows-1250",
        "<p>Za\u{17c}\u{f3}\u{142}\u{107} g\u{119}\u{15b}l\u{105} ja\u{17a}\u{144}. To jest polska strona testowa do sprawdzenia kodowania.</p>",
    ),
    (
        "cp1254_tr",
        "3c703e4275206269722054fc726be765207465737420736179666173fd64fd722e204b6172616b746572206b6f646c616d6173fd6efd206b6f6e74726f6c20656469796f72757a3a20f0fcfefdf6e72e3c2f703e",
        "Windows-1254",
        "<p>Bu bir T\u{fc}rk\u{e7}e test sayfas\u{131}d\u{131}r. Karakter kodlamas\u{131}n\u{131} kontrol ediyoruz: \u{11f}\u{fc}\u{15f}\u{131}\u{f6}\u{e7}.</p>",
    ),
    (
        "hebrew",
        "3c703ee6e4e520e3f320e1e3e9f7e420e1f2e1f8e9fa20ece1e3e9f7fa20e6e9e4e5e920f7e9e3e5e320e4fae5e5e9ed2e3c2f703e",
        "windows-1255",
        "<p>\u{5d6}\u{5d4}\u{5d5} \u{5d3}\u{5e3} \u{5d1}\u{5d3}\u{5d9}\u{5e7}\u{5d4} \u{5d1}\u{5e2}\u{5d1}\u{5e8}\u{5d9}\u{5ea} \u{5dc}\u{5d1}\u{5d3}\u{5d9}\u{5e7}\u{5ea} \u{5d6}\u{5d9}\u{5d4}\u{5d5}\u{5d9} \u{5e7}\u{5d9}\u{5d3}\u{5d5}\u{5d3} \u{5d4}\u{5ea}\u{5d5}\u{5d5}\u{5d9}\u{5dd}.</p>",
    ),
    (
        "binaryish",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9fa0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcdddedfe0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfeff",
        "None",
        "\u{0}\u{1}\u{2}\u{3}\u{4}\u{5}\u{6}\u{7}\u{8}\u{9}\u{a}\u{b}\u{c}\u{d}\u{e}\u{f}\u{10}\u{11}\u{12}\u{13}\u{14}\u{15}\u{16}\u{17}\u{18}\u{19}\u{1a}\u{1b}\u{1c}\u{1d}\u{1e}\u{1f} !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\u{7f}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}",
    ),
    ("short_latin", "636166e9", "utf_16_be", "\u{6361}\u{66e9}"),
    (
        "meta_latin1",
        "3c68746d6c3e3c686561643e3c6d65746120636861727365743d2269736f2d383835392d31223e3c2f686561643e3c626f64793e3c703e4c6520636166e920657374207472e87320626f6e2c20e0206c61206672616ee7616973652e204ff920657374206c61206269626c696f7468e87175653f20c96ce876652c20676172e76f6e2c2064e96ae02e3c2f703e3c2f626f64793e3c2f68746d6c3e",
        "latin_1",
        "<html><head><meta charset=\"iso-8859-1\"></head><body><p>Le caf\u{e9} est tr\u{e8}s bon, \u{e0} la fran\u{e7}aise. O\u{f9} est la biblioth\u{e8}que? \u{c9}l\u{e8}ve, gar\u{e7}on, d\u{e9}j\u{e0}.</p></body></html>",
    ),
    (
        "meta_cp1252",
        "3c68746d6c3e3c686561643e3c6d65746120687474702d65717569763d22436f6e74656e742d547970652220636f6e74656e743d22746578742f68746d6c3b20636861727365743d77696e646f77732d31323532223e3c2f686561643e3c626f64793e3c703e934c6520636166e920657374207472e87320626f6e2c20e0206c61206672616ee7616973652e204ff920657374206c61206269626c696f7468e87175653f20c96ce876652c20676172e76f6e2c2064e96ae02e943c2f703e3c2f626f64793e3c2f68746d6c3e",
        "Windows-1252",
        "<html><head><meta http-equiv=\"Content-Type\" content=\"text/html; charset=windows-1252\"></head><body><p>\u{201c}Le caf\u{e9} est tr\u{e8}s bon, \u{e0} la fran\u{e7}aise. O\u{f9} est la biblioth\u{e8}que? \u{c9}l\u{e8}ve, gar\u{e7}on, d\u{e9}j\u{e0}.\u{201d}</p></body></html>",
    ),
    (
        "xml_decl",
        "3c3f786d6c2076657273696f6e3d22312e302220656e636f64696e673d2249534f2d383835392d3135223f3e3c646f633e4c6520636166e920657374207472e87320626f6e2c20e0206c61206672616ee7616973652e204ff920657374206c61206269626c696f7468e87175653f20c96ce876652c20676172e76f6e2c2064e96ae02e20a43c2f646f633e",
        "iso8859_15",
        "<?xml version=\"1.0\" encoding=\"ISO-8859-15\"?><doc>Le caf\u{e9} est tr\u{e8}s bon, \u{e0} la fran\u{e7}aise. O\u{f9} est la biblioth\u{e8}que? \u{c9}l\u{e8}ve, gar\u{e7}on, d\u{e9}j\u{e0}. \u{20ac}</doc>",
    ),
    (
        "meta_sjis",
        "3c6d65746120636861727365743d53686966745f4a49533e3c703e82b182ea82cd93fa967b8cea82cc8365835883678379815b835782c582b781423c2f703e",
        "SHIFT_JIS",
        "<meta charset=Shift_JIS><p>\u{3053}\u{308c}\u{306f}\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30b9}\u{30c8}\u{30da}\u{30fc}\u{30b8}\u{3067}\u{3059}\u{3002}</p>",
    ),
    (
        "meta_wrong_utf8",
        "3c6d65746120636861727365743d227574662d38223e3c703e4c6520636166e920657374207472e87320626f6e2c20e0206c61206672616ee7616973652e204ff920657374206c61206269626c696f7468e87175653f20c96ce876652c20676172e76f6e2c2064e96ae02e3c2f703e",
        "cp1257",
        "<meta charset=\"utf-8\"><p>Le caf\u{e9} est tr\u{10d}s bon, \u{105} la fran\u{113}aise. O\u{142} est la biblioth\u{10d}que? \u{c9}l\u{10d}ve, gar\u{113}on, d\u{e9}j\u{105}.</p>",
    ),
    (
        "utf32_bom",
        "fffe0000fffe00003c000000700000003e00000068000000650000006c0000006c0000006f0000002000000077000000f6000000720000006c000000640000003c0000002f000000700000003e000000",
        "UTF-32",
        "\u{feff}<p>hello w\u{f6}rld</p>",
    ),
    (
        "utf16be_bom",
        "feff003c0070003e00680065006c006c006f0020007700f60072006c0064003c002f0070003e",
        "UTF-16",
        "<p>hello w\u{f6}rld</p>",
    ),
];

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn undeclared_charsets_decode_like_requests() {
    for &(name, hex, encoding, text) in APPARENT {
        let body = unhex(hex);
        let expected = (encoding != "None").then_some(encoding);
        assert_eq!(fetch::apparent_encoding(&body).as_deref(), expected, "{name}");
        for content_type in [None, Some("application/octet-stream")] {
            assert_eq!(fetch::response_text(&body, content_type), text, "{name}");
        }
    }
}

#[test]
fn declared_charsets_decode_like_requests() {
    let body = "caf\u{e9} \u{201c}x\u{201d}".as_bytes();
    assert_eq!(
        fetch::response_text(body, Some("text/html; charset=utf-8")),
        "caf\u{e9} \u{201c}x\u{201d}"
    );
    // `text/*` without a charset is ISO-8859-1, byte for byte.
    assert_eq!(fetch::response_text(b"\x93caf\xe9", Some("text/html")), "\u{93}caf\u{e9}");
    assert_eq!(fetch::response_text(b"caf\xc3\xa9", Some("application/json")), "caf\u{e9}");
    assert_eq!(
        fetch::response_text(b"\x93x\x94", Some("text/plain; charset=\"windows-1252\"")),
        "\u{201c}x\u{201d}"
    );
    // An unknown charset falls back to UTF-8 with replacement.
    assert_eq!(fetch::response_text(b"a\xffb", Some("text/plain; charset=nope")), "a\u{fffd}b");
    assert_eq!(fetch::response_text(b"", None), "");
}

/// Malformed responses: `(name, payload hex, Ok((status, reason, text)) or Err(requests' text))`,
/// recorded from requests 2.34.2 / urllib3 2.8.0 / Python 3.14 against the same bytes;
/// an empty payload is built in the test (70 000-byte lines).
type Malformed =
    (&'static str, &'static str, Result<(u16, &'static str, &'static str), &'static str>);
const MALFORMED: &[Malformed] = &[
    (
        "bad_version",
        "4854502f312e3120323030204f4b0d0a0d0a6869",
        Err("('Connection aborted.', BadStatusLine('HTP/1.1 200 OK\\r\\n'))"),
    ),
    (
        "non_numeric",
        "485454502f312e3120616263204f4b0d0a0d0a6869",
        Err("('Connection aborted.', BadStatusLine('HTTP/1.1 abc OK\\r\\n'))"),
    ),
    (
        "four_digit",
        "485454502f312e312032303030204f4b0d0a0d0a6869",
        Err("('Connection aborted.', BadStatusLine('HTTP/1.1 2000 OK\\r\\n'))"),
    ),
    (
        "low_status",
        "485454502f312e3120303939204f4b0d0a0d0a6869",
        Err("('Connection aborted.', BadStatusLine('HTTP/1.1 099 OK\\r\\n'))"),
    ),
    (
        "plus_status",
        "485454502f312e31202b323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "underscore_status",
        "485454502f312e3120325f3030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "no_reason",
        "485454502f312e31203230300d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "", "hi")),
    ),
    ("blank_line", "0d0a0d0a", Err("('Connection aborted.', BadStatusLine('\\r\\n'))")),
    (
        "garbage",
        "68656c6c6f20776f726c640d0a0d0a",
        Err("('Connection aborted.', BadStatusLine('hello world\\r\\n'))"),
    ),
    (
        "http2",
        "485454502f322e3020323030204f4b0d0a0d0a6869",
        Err("('Connection aborted.', UnknownProtocol('HTTP/2.0'))"),
    ),
    (
        "http10",
        "485454502f312e3020323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a0d0a68656c6c6f",
        Ok((200, "OK", "hello")),
    ),
    (
        "http09ver",
        "485454502f302e3920323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a0d0a68656c6c6f",
        Ok((200, "OK", "hello")),
    ),
    (
        "http12",
        "485454502f312e3220323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a0d0a68656c6c6f",
        Ok((200, "OK", "hello")),
    ),
    (
        "lf_only",
        "485454502f312e3120323030204f4b0a436f6e74656e742d547970653a20746578742f706c61696e0a436f6e74656e742d4c656e6774683a20320a0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "status_line_long",
        "",
        Err(
            "('Connection aborted.', LineTooLong('got more than 65536 bytes when reading status line'))",
        ),
    ),
    (
        "header_long",
        "",
        Err(
            "('Connection aborted.', LineTooLong('got more than 65536 bytes when reading header line'))",
        ),
    ),
    (
        "too_many_headers",
        "485454502f312e3120323030204f4b0d0a582d303a20790d0a582d313a20790d0a582d323a20790d0a582d333a20790d0a582d343a20790d0a582d353a20790d0a582d363a20790d0a582d373a20790d0a582d383a20790d0a582d393a20790d0a582d31303a20790d0a582d31313a20790d0a582d31323a20790d0a582d31333a20790d0a582d31343a20790d0a582d31353a20790d0a582d31363a20790d0a582d31373a20790d0a582d31383a20790d0a582d31393a20790d0a582d32303a20790d0a582d32313a20790d0a582d32323a20790d0a582d32333a20790d0a582d32343a20790d0a582d32353a20790d0a582d32363a20790d0a582d32373a20790d0a582d32383a20790d0a582d32393a20790d0a582d33303a20790d0a582d33313a20790d0a582d33323a20790d0a582d33333a20790d0a582d33343a20790d0a582d33353a20790d0a582d33363a20790d0a582d33373a20790d0a582d33383a20790d0a582d33393a20790d0a582d34303a20790d0a582d34313a20790d0a582d34323a20790d0a582d34333a20790d0a582d34343a20790d0a582d34353a20790d0a582d34363a20790d0a582d34373a20790d0a582d34383a20790d0a582d34393a20790d0a582d35303a20790d0a582d35313a20790d0a582d35323a20790d0a582d35333a20790d0a582d35343a20790d0a582d35353a20790d0a582d35363a20790d0a582d35373a20790d0a582d35383a20790d0a582d35393a20790d0a582d36303a20790d0a582d36313a20790d0a582d36323a20790d0a582d36333a20790d0a582d36343a20790d0a582d36353a20790d0a582d36363a20790d0a582d36373a20790d0a582d36383a20790d0a582d36393a20790d0a582d37303a20790d0a582d37313a20790d0a582d37323a20790d0a582d37333a20790d0a582d37343a20790d0a582d37353a20790d0a582d37363a20790d0a582d37373a20790d0a582d37383a20790d0a582d37393a20790d0a582d38303a20790d0a582d38313a20790d0a582d38323a20790d0a582d38333a20790d0a582d38343a20790d0a582d38353a20790d0a582d38363a20790d0a582d38373a20790d0a582d38383a20790d0a582d38393a20790d0a582d39303a20790d0a582d39313a20790d0a582d39323a20790d0a582d39333a20790d0a582d39343a20790d0a582d39353a20790d0a582d39363a20790d0a582d39373a20790d0a582d39383a20790d0a582d39393a20790d0a582d3130303a20790d0a0d0a6869",
        Err("('Connection aborted.', HTTPException('got more than 100 headers'))"),
    ),
    (
        "hundred_headers",
        "485454502f312e3120323030204f4b0d0a582d303a20790d0a582d313a20790d0a582d323a20790d0a582d333a20790d0a582d343a20790d0a582d353a20790d0a582d363a20790d0a582d373a20790d0a582d383a20790d0a582d393a20790d0a582d31303a20790d0a582d31313a20790d0a582d31323a20790d0a582d31333a20790d0a582d31343a20790d0a582d31353a20790d0a582d31363a20790d0a582d31373a20790d0a582d31383a20790d0a582d31393a20790d0a582d32303a20790d0a582d32313a20790d0a582d32323a20790d0a582d32333a20790d0a582d32343a20790d0a582d32353a20790d0a582d32363a20790d0a582d32373a20790d0a582d32383a20790d0a582d32393a20790d0a582d33303a20790d0a582d33313a20790d0a582d33323a20790d0a582d33333a20790d0a582d33343a20790d0a582d33353a20790d0a582d33363a20790d0a582d33373a20790d0a582d33383a20790d0a582d33393a20790d0a582d34303a20790d0a582d34313a20790d0a582d34323a20790d0a582d34333a20790d0a582d34343a20790d0a582d34353a20790d0a582d34363a20790d0a582d34373a20790d0a582d34383a20790d0a582d34393a20790d0a582d35303a20790d0a582d35313a20790d0a582d35323a20790d0a582d35333a20790d0a582d35343a20790d0a582d35353a20790d0a582d35363a20790d0a582d35373a20790d0a582d35383a20790d0a582d35393a20790d0a582d36303a20790d0a582d36313a20790d0a582d36323a20790d0a582d36333a20790d0a582d36343a20790d0a582d36353a20790d0a582d36363a20790d0a582d36373a20790d0a582d36383a20790d0a582d36393a20790d0a582d37303a20790d0a582d37313a20790d0a582d37323a20790d0a582d37333a20790d0a582d37343a20790d0a582d37353a20790d0a582d37363a20790d0a582d37373a20790d0a582d37383a20790d0a582d37393a20790d0a582d38303a20790d0a582d38313a20790d0a582d38323a20790d0a582d38333a20790d0a582d38343a20790d0a582d38353a20790d0a582d38363a20790d0a582d38373a20790d0a582d38383a20790d0a582d38393a20790d0a582d39303a20790d0a582d39313a20790d0a582d39323a20790d0a582d39333a20790d0a582d39343a20790d0a582d39353a20790d0a582d39363a20790d0a582d39373a20790d0a582d39383a20790d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Err("('Connection aborted.', HTTPException('got more than 100 headers'))"),
    ),
    (
        "bad_header_name",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a426164204865616465723a20780d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "header_no_colon",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a4e6f436f6c6f6e486572650d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "header_space_before_colon",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a582d41203a20620d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "bad_content_length",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a206162630d0a0d0a68656c6c6f",
        Ok((200, "OK", "hello")),
    ),
    (
        "neg_content_length",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a202d350d0a0d0a68656c6c6f",
        Ok((200, "OK", "hello")),
    ),
    (
        "dup_content_length",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a436f6e74656e742d4c656e6774683a20330d0a0d0a68656c6c6f",
        Err("Content-Length contained multiple unmatching values (2, 3)"),
    ),
    (
        "cl_list",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20322c20320d0a0d0a68656c6c6f",
        Err(
            "('Connection broken: IncompleteRead(5 bytes read, -3 more expected)', IncompleteRead(5 bytes read, -3 more expected))",
        ),
    ),
    (
        "bad_chunk",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a7a7a0d0a68690d0a300d0a0d0a",
        Err(
            "(\"Connection broken: InvalidChunkLength(got length b'zz\\\\r\\\\n', 0 bytes read)\", InvalidChunkLength(got length b'zz\\r\\n', 0 bytes read))",
        ),
    ),
    (
        "bad_chunk_later",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a320d0a68690d0a71310d0a61620d0a300d0a0d0a",
        Err(
            "(\"Connection broken: InvalidChunkLength(got length b'q1\\\\r\\\\n', 0 bytes read)\", InvalidChunkLength(got length b'q1\\r\\n', 0 bytes read))",
        ),
    ),
    (
        "chunk_ext",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a323b666f6f3d6261720d0a68690d0a300d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "chunk_no_crlf",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a320d0a68695858330d0a6162630d0a300d0a0d0a",
        Ok((200, "OK", "hiabc")),
    ),
    (
        "chunk_space",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a2032200d0a68690d0a300d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "chunk_plus",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a2b320d0a68690d0a300d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "chunk_0x",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a3078320d0a68690d0a300d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "chunk_huge",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a6666666666666666666666666666666666660d0a68690d0a300d0a0d0a",
        Err(
            "('Connection broken: IncompleteRead(9 bytes read, 10231 more expected)', IncompleteRead(9 bytes read, 10231 more expected))",
        ),
    ),
    (
        "chunk_trunc_eof",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a320d0a68690d0a",
        Err("Response ended prematurely"),
    ),
    (
        "chunk_trailer",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a0d0a320d0a68690d0a300d0a582d543a20310d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "te_gzip_chunked",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a20666f6f2c206368756e6b65640d0a0d0a320d0a68690d0a300d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "te_unknown",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a20666f6f0d0a0d0a68656c6c6f",
        Ok((200, "OK", "hello")),
    ),
    (
        "te_and_cl",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a5472616e736665722d456e636f64696e673a206368756e6b65640d0a436f6e74656e742d4c656e6774683a2035300d0a0d0a320d0a68690d0a300d0a0d0a",
        Ok((200, "OK", "hi")),
    ),
    (
        "continue_then_ok",
        "485454502f312e312031303020436f6e74696e75650d0a0d0a485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "header_continuation",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a582d413a20620d0a2020636f6e74696e7565640d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "nul_in_header",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a582d413a206200630d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "latin1_reason",
        "485454502f312e3120343034204e6963687420676566fc6e64656e0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((404, "Nicht gefünden", "")),
    ),
    (
        "utf8_reason",
        "485454502f312e31203530302045727265757220c3a90d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((500, "Erreur Ã©", "")),
    ),
    (
        "reason_tabs",
        "485454502f312e312034303420204e6f7409466f756e64200d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((404, "Not\tFound", "")),
    ),
    (
        "version_lower",
        "687474702f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Err("('Connection aborted.', BadStatusLine('http/1.1 200 OK\\r\\n'))"),
    ),
    (
        "tab_sep",
        "485454502f312e3109323030094f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a20320d0a0d0a6869",
        Ok((200, "OK", "hi")),
    ),
    (
        "eof_in_headers",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a",
        Ok((200, "OK", "")),
    ),
    ("eof_in_status", "485454502f312e3120323030", Ok((200, "", ""))),
    (
        "cl_too_long_eof",
        "485454502f312e3120323030204f4b0d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a436f6e74656e742d4c656e6774683a2031300d0a0d0a6869",
        Err(
            "('Connection broken: IncompleteRead(2 bytes read, 8 more expected)', IncompleteRead(2 bytes read, 8 more expected))",
        ),
    ),
    (
        "body_after_204",
        "485454502f312e3120323034204e6f20436f6e74656e740d0a436f6e74656e742d547970653a20746578742f706c61696e0d0a0d0a6869",
        Ok((204, "No Content", "")),
    ),
    (
        "redirect_no_loc_space",
        "485454502f312e312033303220466f756e640d0a4c6f636174696f6e3a20200d0a0d0a",
        Ok((302, "Found", "")),
    ),
];

#[tokio::test]
async fn malformed_responses_read_like_requests() {
    for &(name, hex, expected) in MALFORMED {
        let payload = match name {
            "status_line_long" => [&b"HTTP/1.1 200 "[..], &[b'O'; 70000], b"\r\n\r\n"].concat(),
            "header_long" => {
                [&b"HTTP/1.1 200 OK\r\nX-A: "[..], &[b'a'; 70000], b"\r\n\r\n"].concat()
            }
            _ => unhex(hex),
        };
        let port = raw_server(After::Close(Box::leak(payload.into_boxed_slice())));
        let url = format!("http://fetch.test:{port}/x?y=1");
        let reply = fetch::fetch_url_with(&url, 5, &GUARD).await.unwrap();
        match expected {
            Err(text) => assert_eq!(
                reply["error"],
                format!("Fetch URL error: {}", text.replace("{port}", &port.to_string())),
                "{name}"
            ),
            // `fetch_url` follows redirects itself.
            Ok((300..=399, ..)) => {}
            Ok((status @ 400.., reason, _)) => {
                let kind = if status < 500 { "Client" } else { "Server" };
                assert_eq!(
                    reply["error"],
                    format!("Fetch URL error: {status} {kind} Error: {reason} for url: {url}"),
                    "{name}"
                );
            }
            Ok((status, _, text)) => {
                assert_eq!(reply["status_code"], status, "{name}: {reply}");
                assert_eq!(reply["markdown_content"], text, "{name}");
            }
        }
    }
}
