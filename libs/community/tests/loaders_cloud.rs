//! The GitHub, S3, Cloud Storage and Azure Blob loaders against local mocks
//! of their APIs.

#![cfg(any(feature = "github", feature = "s3", feature = "gcs", feature = "azure-blob"))]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_core::utils::RetryPolicy;
use langchain_core::{BaseLoader, Document, SecretString};
use wiremock::matchers::{method, path, query_param, query_param_is_missing};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[allow(dead_code)]
fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

#[allow(dead_code)]
fn sources(documents: &[Document]) -> Vec<String> {
    documents.iter().map(|d| d.metadata["source"].as_str().unwrap_or_default().to_owned()).collect()
}

#[cfg(feature = "github")]
mod github {
    use langchain_community::document_loaders::GithubRepoLoader;
    use langchain_core::Error;
    use serde_json::json;
    use wiremock::matchers::header;

    use super::*;

    const TOKEN: &str = "ghp_test_token_0123456789";

    fn blob(sha: &str, body: &[u8]) -> Mock {
        Mock::given(method("GET"))
            .and(path(format!("/repos/octo/hello/git/blobs/{sha}")))
            .and(header("accept", "application/vnd.github.raw+json"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(body.to_vec()))
    }

    fn entry(path: &str, kind: &str, sha: &str, size: u64) -> serde_json::Value {
        json!({"path": path, "type": kind, "sha": sha, "size": size, "mode": "100644"})
    }

    #[tokio::test]
    async fn loads_filtered_files_with_metadata() {
        let server = MockServer::start().await;
        let tree = json!({"sha": "root", "truncated": false, "tree": [
            entry("README.md", "blob", "aaa1", 12),
            entry("src", "tree", "ttt1", 0),
            entry("src/main.rs", "blob", "bbb2", 12),
            entry("logo.png", "blob", "ccc3", 6),
            entry("docs/guide.png", "blob", "ddd4", 6),
            entry("big.txt", "blob", "eee5", 10_000_000),
            entry("vendor", "commit", "fff6", 0),
            entry("data.bin", "blob", "ggg7", 4),
        ]});
        Mock::given(method("GET"))
            .and(path("/repos/octo/hello/git/trees/feature%2Fx"))
            .and(query_param("recursive", "1"))
            .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
            .and(header("accept", "application/vnd.github+json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(tree))
            .mount(&server)
            .await;
        blob("aaa1", b"# Hello\nhi").mount(&server).await;
        blob("bbb2", b"fn main() {}").mount(&server).await;
        blob("ggg7", b"\x00\x01\x02\x03").mount(&server).await;
        let loader = GithubRepoLoader::with_config("octo", "hello", config(&server))
            .unwrap()
            .with_access_token(&SecretString::new(TOKEN))
            .unwrap()
            .with_branch("feature/x")
            .with_ignore_paths(["*.png"])
            .unwrap();
        let documents = loader.load().await.unwrap();
        assert_eq!(sources(&documents), ["README.md", "src/main.rs"]);
        let readme = &documents[0];
        assert_eq!(readme.page_content, "# Hello\nhi", "text files are loaded as they are");
        assert_eq!(readme.metadata["repository"], "https://github.com/octo/hello");
        assert_eq!(readme.metadata["branch"], "feature/x");
        assert_eq!(readme.metadata["sha"], "aaa1");
        assert_eq!(
            readme.metadata["url"],
            "https://github.com/octo/hello/blob/feature/x/README.md"
        );
        let debug = format!("{loader:?}");
        assert!(!debug.contains(TOKEN), "{debug}");
        // At most one file.
        let one = loader.clone().with_max_files(1).load().await.unwrap();
        assert_eq!(one.len(), 1);
    }

    #[tokio::test]
    async fn walks_the_tree_when_the_listing_is_truncated() {
        let server = MockServer::start().await;
        let truncated = json!({"truncated": true, "tree": [entry("a.txt", "blob", "aaa1", 1)]});
        Mock::given(method("GET"))
            .and(path("/repos/octo/hello/git/trees/main"))
            .and(query_param("recursive", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(truncated))
            .mount(&server)
            .await;
        let root = json!({"truncated": false, "tree": [
            entry("a.txt", "blob", "aaa1", 1),
            entry("dir", "tree", "d1r", 0),
        ]});
        Mock::given(method("GET"))
            .and(path("/repos/octo/hello/git/trees/main"))
            .and(query_param_is_missing("recursive"))
            .respond_with(ResponseTemplate::new(200).set_body_json(root))
            .mount(&server)
            .await;
        let dir = json!({"truncated": false, "tree": [entry("b.txt", "blob", "bbb2", 1)]});
        Mock::given(method("GET"))
            .and(path("/repos/octo/hello/git/trees/d1r"))
            .respond_with(ResponseTemplate::new(200).set_body_json(dir))
            .mount(&server)
            .await;
        blob("aaa1", b"a").mount(&server).await;
        blob("bbb2", b"b").mount(&server).await;
        let loader = GithubRepoLoader::with_config("octo", "hello", config(&server)).unwrap();
        let documents = loader.load().await.unwrap();
        assert_eq!(sources(&documents), ["a.txt", "dir/b.txt"]);
    }

    #[tokio::test]
    async fn reports_rate_limits() {
        let server = MockServer::start().await;
        let tree = json!({"truncated": false, "tree": [entry("a.txt", "blob", "aaa1", 1)]});
        Mock::given(method("GET"))
            .and(path("/repos/octo/hello/git/trees/main"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-ratelimit-remaining", "0")
                    .insert_header("x-ratelimit-reset", "1700000000")
                    .set_body_json(tree),
            )
            .mount(&server)
            .await;
        blob("aaa1", b"a").mount(&server).await;
        let loader = GithubRepoLoader::with_config("octo", "hello", config(&server)).unwrap();
        let error = loader.load().await.unwrap_err();
        assert!(matches!(&error, Error::Provider { status: Some(403), .. }), "{error:?}");
        let text = error.to_string();
        assert!(text.contains("rate limit") && text.contains("1700000000"), "{text}");
        let blobs = server.received_requests().await.unwrap();
        assert_eq!(blobs.len(), 1, "no request after the limit was exhausted");

        let limited = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(403).set_body_json(json!({
                "message": "API rate limit exceeded for 127.0.0.1.",
                "documentation_url": "https://docs.github.com/rest/rate-limit"
            })))
            .mount(&limited)
            .await;
        let loader = GithubRepoLoader::with_config("octo", "hello", config(&limited)).unwrap();
        let error = loader.load().await.unwrap_err().to_string();
        assert!(error.contains("GITHUB_ACCESS_TOKEN"), "{error}");
        assert!(GithubRepoLoader::with_config("../x", "hello", config(&limited)).is_err());
    }
}

#[cfg(feature = "s3")]
mod s3 {
    use langchain_community::document_loaders::{
        S3Addressing, S3Bucket, S3DirectoryLoader, S3Loader,
    };
    use langchain_http::aws_sigv4::AwsCredentials;
    use wiremock::Request;

    use super::*;

    const SECRET: &str = "s3-secret-access-key-0123";

    fn bucket(server: &MockServer) -> S3Bucket {
        let credentials = AwsCredentials::new("AKIDTEST", SecretString::new(SECRET));
        S3Bucket::with_endpoint(
            "docs",
            "us-east-1",
            credentials,
            config(server),
            S3Addressing::Path,
        )
        .unwrap()
    }

    fn check_signed(request: &Request) {
        let text = |name: &str| request.headers.get(name).unwrap().to_str().unwrap().to_owned();
        assert_eq!(
            text("x-amz-content-sha256"),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let authorization = text("authorization");
        assert!(
            authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIDTEST/"),
            "{authorization}"
        );
        assert!(authorization.contains("/us-east-1/s3/aws4_request"), "{authorization}");
        assert!(
            authorization.contains("SignedHeaders=host;x-amz-content-sha256;x-amz-date,"),
            "{authorization}"
        );
        assert!(!authorization.contains(SECRET));
    }

    fn listing(keys: &[(&str, u64)], next: Option<&str>) -> String {
        let contents: String = keys
            .iter()
            .map(|(key, size)| {
                format!(
                    "<Contents><Key>{key}</Key><LastModified>2024-01-01T00:00:00.000Z</LastModified>\
                     <ETag>&quot;e-{size}&quot;</ETag><Size>{size}</Size></Contents>"
                )
            })
            .collect();
        let next = next.map_or_else(String::new, |token| {
            format!("<NextContinuationToken>{token}</NextContinuationToken>")
        });
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
             <ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><Name>docs</Name>\
             <IsTruncated>{}</IsTruncated>{contents}{next}</ListBucketResult>",
            !next.is_empty()
        )
    }

    async fn object(server: &MockServer, encoded: &str, body: &str) {
        Mock::given(method("GET"))
            .and(path(format!("/docs/{encoded}")))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn lists_pages_and_parses_objects() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/docs/"))
            .and(query_param("list-type", "2"))
            .and(query_param("prefix", "notes/"))
            .and(query_param_is_missing("continuation-token"))
            .respond_with(ResponseTemplate::new(200).set_body_string(listing(
                &[("notes/", 0), ("notes/a b.md", 9), ("notes/huge.txt", 999_999_999)],
                Some("tok/2=="),
            )))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/docs/"))
            .and(query_param("continuation-token", "tok/2=="))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(listing(&[("notes/table.csv", 12), ("notes/c.txt", 3)], None)),
            )
            .mount(&server)
            .await;
        object(&server, "notes/a%20b.md", "# A\n\ntext").await;
        object(&server, "notes/table.csv", "x,y\n1,2\n3,4\n").await;
        object(&server, "notes/c.txt", "ccc").await;
        let loader = S3DirectoryLoader::new(bucket(&server), "notes/").with_limits(
            langchain_community::document_loaders::Limits::default().with_max_bytes(1_000_000),
        );
        let documents = loader.load().await.unwrap();
        assert_eq!(
            sources(&documents),
            [
                "s3://docs/notes/a b.md",
                "s3://docs/notes/table.csv",
                "s3://docs/notes/table.csv",
                "s3://docs/notes/c.txt"
            ]
        );
        assert_eq!(documents[0].metadata["key"], "notes/a b.md");
        assert_eq!(documents[0].metadata["etag"], "\"e-9\"");
        assert_eq!(documents[0].metadata["bucket"], "docs");
        assert_eq!(documents[3].page_content, "ccc");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 5, "two pages and three objects, no folder or huge object");
        requests.iter().for_each(check_signed);
        let capped = S3DirectoryLoader::new(bucket(&server), "notes/").with_max_objects(1);
        assert_eq!(capped.load().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn loads_one_object_and_hides_the_secret() {
        let server = MockServer::start().await;
        object(&server, "report.txt", "quarterly").await;
        Mock::given(method("GET"))
            .and(path("/docs/missing.txt"))
            .respond_with(ResponseTemplate::new(403).set_body_string(format!(
                "<Error><Code>SignatureDoesNotMatch</Code><Message>{SECRET}</Message></Error>"
            )))
            .mount(&server)
            .await;
        let documents = S3Loader::new(bucket(&server), "report.txt").load().await.unwrap();
        assert_eq!(documents[0].page_content, "quarterly");
        assert_eq!(documents[0].metadata["source"], "s3://docs/report.txt");
        let error = S3Loader::new(bucket(&server), "missing.txt").load().await.unwrap_err();
        let shown = format!("{error} {error:?}");
        assert!(shown.contains("403") && !shown.contains(SECRET), "{shown}");
        assert!(S3Loader::new(bucket(&server), "a/../b").load().await.is_err());
        let debug = format!("{:?}", bucket(&server));
        assert!(!debug.contains(SECRET), "{debug}");
    }
}

#[cfg(feature = "gcs")]
mod gcs {
    use std::sync::Arc;

    use langchain_community::document_loaders::{GcsBucket, GcsDirectoryLoader, GcsLoader};
    use langchain_http::StaticToken;
    use serde_json::json;
    use wiremock::matchers::header;

    use super::*;

    const TOKEN: &str = "ya29.gcs-test-token";

    fn bucket(server: &MockServer) -> GcsBucket {
        let token = Arc::new(StaticToken::new(SecretString::new(TOKEN)));
        GcsBucket::with_config("my-bucket", config(server), Some(token)).unwrap()
    }

    #[tokio::test]
    async fn lists_pages_and_downloads_media() {
        let server = MockServer::start().await;
        let auth = format!("Bearer {TOKEN}");
        Mock::given(method("GET"))
            .and(path("/storage/v1/b/my-bucket/o"))
            .and(query_param("prefix", "dir/"))
            .and(query_param_is_missing("pageToken"))
            .and(header("authorization", auth.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "items": [
                    {"name": "dir/", "size": "0"},
                    {"name": "dir/a.md", "size": "5", "contentType": "text/markdown", "generation": "7"}
                ],
                "nextPageToken": "page2"
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/storage/v1/b/my-bucket/o"))
            .and(query_param("pageToken", "page2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "items": [{"name": "dir/b c.txt", "size": "3", "updated": "2024-02-02T00:00:00Z"}]
            })))
            .mount(&server)
            .await;
        for (encoded, body) in [("dir%2Fa.md", "# A"), ("dir%2Fb%20c.txt", "bcd")] {
            Mock::given(method("GET"))
                .and(path(format!("/storage/v1/b/my-bucket/o/{encoded}")))
                .and(query_param("alt", "media"))
                .and(header("authorization", auth.as_str()))
                .respond_with(ResponseTemplate::new(200).set_body_string(body))
                .mount(&server)
                .await;
        }
        let documents = GcsDirectoryLoader::new(bucket(&server), "dir/").load().await.unwrap();
        assert_eq!(sources(&documents), ["gs://my-bucket/dir/a.md", "gs://my-bucket/dir/b c.txt"]);
        assert_eq!(documents[0].metadata["content_type"], "text/markdown");
        assert_eq!(documents[0].metadata["generation"], "7");
        assert_eq!(documents[1].metadata["updated"], "2024-02-02T00:00:00Z");
        assert_eq!(documents[1].page_content, "bcd");
        let one = GcsLoader::new(bucket(&server), "dir/a.md").load().await.unwrap();
        assert_eq!(one[0].metadata["name"], "dir/a.md");
        assert!(GcsLoader::new(bucket(&server), "..").load().await.is_err());
        let error = GcsLoader::new(bucket(&server), "nope").load().await.unwrap_err();
        assert!(!format!("{error:?}").contains(TOKEN));
        assert!(GcsBucket::with_config("Bad/Name", config(&server), None).is_err());
    }
}

#[cfg(feature = "azure-blob")]
mod azure {
    use langchain_community::document_loaders::{
        AzureBlobAuth, AzureBlobContainer, AzureBlobStorageContainerLoader,
        AzureBlobStorageFileLoader,
    };
    use wiremock::matchers::header;

    use super::*;

    const SIG: &str = "c2lnbmF0dXJlLXNlY3JldA%3D%3D";

    fn sas() -> String {
        format!("sv=2022-11-02&sp=rl&sig={SIG}")
    }

    fn container(server: &MockServer) -> AzureBlobContainer {
        AzureBlobContainer::with_config(
            config(server),
            "docs",
            AzureBlobAuth::Sas(SecretString::new(sas())),
        )
        .unwrap()
    }

    fn listing(names: &[(&str, u64)], next: &str) -> String {
        let blobs: String = names
            .iter()
            .map(|(name, size)| {
                format!(
                    "<Blob><Name>{name}</Name><Properties><Content-Length>{size}</Content-Length>\
                     <Content-Type>text/plain</Content-Type><Etag>0x1</Etag></Properties></Blob>"
                )
            })
            .collect();
        format!(
            "\u{feff}<?xml version=\"1.0\" encoding=\"utf-8\"?><EnumerationResults ContainerName=\"docs\">\
             <Blobs>{blobs}</Blobs><NextMarker>{next}</NextMarker></EnumerationResults>"
        )
    }

    #[tokio::test]
    async fn lists_with_markers_and_never_leaks_the_sas() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/docs"))
            .and(query_param("comp", "list"))
            .and(query_param("restype", "container"))
            .and(query_param("sig", "c2lnbmF0dXJlLXNlY3JldA=="))
            .and(query_param_is_missing("marker"))
            .and(header("x-ms-version", "2021-08-06"))
            .respond_with(
                ResponseTemplate::new(200).set_body_string(listing(&[("a.txt", 1)], "m2")),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/docs"))
            .and(query_param("marker", "m2"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(listing(&[("dir/b.md", 3), ("dir/", 0)], "")),
            )
            .mount(&server)
            .await;
        for (route, body) in [("/docs/a.txt", "a"), ("/docs/dir/b.md", "# B")] {
            Mock::given(method("GET"))
                .and(path(route))
                .and(query_param("sp", "rl"))
                .respond_with(ResponseTemplate::new(200).set_body_string(body))
                .mount(&server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path("/docs/secret.txt"))
            .respond_with(ResponseTemplate::new(403).set_body_string(format!(
                "<Error><Code>AuthenticationFailed</Code><Message>bad {} and {SIG}</Message></Error>",
                sas()
            )))
            .mount(&server)
            .await;
        let documents =
            AzureBlobStorageContainerLoader::new(container(&server)).load().await.unwrap();
        let base = server.uri();
        assert_eq!(
            sources(&documents),
            [format!("{base}/docs/a.txt"), format!("{base}/docs/dir/b.md")]
        );
        assert_eq!(documents[0].metadata["container"], "docs");
        assert_eq!(documents[0].metadata["etag"], "0x1");
        assert_eq!(documents[1].metadata["name"], "dir/b.md");
        for document in &documents {
            assert!(!document.metadata.values().any(|v| v.to_string().contains("sig")));
        }
        let error = AzureBlobStorageFileLoader::new(container(&server), "secret.txt")
            .load()
            .await
            .unwrap_err();
        let shown = format!("{error} {error:?} {:?}", container(&server));
        assert!(shown.contains("403"), "{shown}");
        assert!(!shown.contains("c2lnbmF0dXJl"), "{shown}");
    }
}
