//! OutlookMessageLoader against `.msg` files built in the test.

#![cfg(feature = "outlook-message")]
#![allow(clippy::unwrap_used)]

use std::io::Write as _;

use langchain_community::document_loaders::OutlookMessageLoader;
use langchain_core::BaseLoader;
use serde_json::json;

fn utf16(text: &str) -> Vec<u8> {
    text.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

/// A `.msg` file with these string streams and fixed properties.
fn msg(strings: &[(&str, &str)], properties: &[(u32, u64)]) -> Vec<u8> {
    let mut file = cfb::CompoundFile::create(std::io::Cursor::new(Vec::new())).unwrap();
    for (id, text) in strings {
        let mut stream = file.create_stream(format!("/__substg1.0_{id}001F")).unwrap();
        stream.write_all(&utf16(text)).unwrap();
    }
    let mut props = vec![0u8; 32];
    for (tag, value) in properties {
        props.extend_from_slice(&tag.to_le_bytes());
        props.extend_from_slice(&6u32.to_le_bytes());
        props.extend_from_slice(&value.to_le_bytes());
    }
    file.create_stream("/__properties_version1.0").unwrap().write_all(&props).unwrap();
    file.flush().unwrap();
    file.into_inner().into_inner()
}

#[tokio::test]
async fn reads_body_subject_sender_and_date() {
    let dir = std::env::temp_dir().join(format!("msg-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // 2024-01-02 03:04:05 UTC as a FILETIME.
    let filetime = (1_704_164_645u64) * 10_000_000 + 116_444_736_000_000_000;
    let path = dir.join("a.msg");
    std::fs::write(
        &path,
        msg(
            &[("1000", "Hello\r\nthere"), ("0037", "Subject"), ("0C1A", "Jo"), ("5D01", "jo@x.io")],
            &[(0x340D_0003, 0x40000), (0x0039_0040, filetime)],
        ),
    )
    .unwrap();
    let documents = OutlookMessageLoader::new(&path).unwrap().load().await.unwrap();
    assert_eq!(documents.len(), 1);
    let document = &documents[0];
    assert_eq!(document.page_content, "Hello\r\nthere");
    assert_eq!(document.metadata["source"], json!(path.display().to_string()));
    assert_eq!(document.metadata["subject"], "Subject");
    assert_eq!(document.metadata["sender"], "Jo <jo@x.io>");
    let date = document.metadata["date"].as_str().unwrap();
    let parsed = chrono::DateTime::parse_from_str(date, "%Y-%m-%d %H:%M:%S%:z").unwrap();
    assert_eq!(parsed.timestamp(), 1_704_164_645);

    // Transport headers win for the sender; unsent messages have no date.
    let path = dir.join("b.msg");
    std::fs::write(
        &path,
        msg(
            &[("1000", "b"), ("007D", "From: =?utf-8?Q?J=C3=B6?= <j@x.io>\r\nTo: y\r\n")],
            &[(0x340D_0003, 0x40000), (0x0E07_0003, 8), (0x0039_0040, filetime)],
        ),
    )
    .unwrap();
    let documents = OutlookMessageLoader::new(&path).unwrap().load().await.unwrap();
    assert_eq!(documents[0].metadata["sender"], "Jö <j@x.io>");
    assert_eq!(documents[0].metadata["date"], json!(null));
    assert_eq!(documents[0].metadata["subject"], json!(null));
    assert!(OutlookMessageLoader::new(dir.join("missing.msg")).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
