//! AWS Signature Version 4, for calling AWS APIs (DynamoDB, for example)
//! over [`HttpClient`](crate::HttpClient) without the AWS SDK.
//!
//! [`SigV4Signer`] signs each request in the `Authorization` header, as
//! described in the AWS documentation ("Create a signed AWS API request"),
//! with the services' path rules (path segments are encoded twice and
//! normalized), or with S3's after [`SigV4Signer::for_s3`] (segments encoded
//! once, the `x-amz-content-sha256` header sent, optionally
//! `UNSIGNED-PAYLOAD`). The body is hashed unless S3's unsigned payload is
//! chosen. Credentials come from
//! [`AwsCredentials`], usually [`AwsCredentials::from_env`]; the secret key
//! and session token are held as [`SecretString`]s and never logged.
//!
//! ```
//! # fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_core::SecretString;
//! use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
//! use langchain_http::{HttpClient, HttpConfig};
//!
//! let credentials = AwsCredentials::new("AKIDEXAMPLE", SecretString::new("secret"));
//! let signer = SigV4Signer::new(credentials, "eu-west-1", "dynamodb")?;
//! let config = HttpConfig::new("https://dynamodb.eu-west-1.amazonaws.com");
//! let client = HttpClient::new("dynamodb", config)?.with_signer(Arc::new(signer));
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use hmac::{Hmac, KeyInit, Mac};
use langchain_core::{Error, Result, SecretString};
use sha2::{Digest, Sha256};

use crate::signer::{RequestSigner, SignableRequest};

const ALGORITHM: &str = "AWS4-HMAC-SHA256";
/// The payload hash of S3 requests whose body is not signed.
const UNSIGNED_PAYLOAD: &str = "UNSIGNED-PAYLOAD";
/// Headers that proxies and clients may change, so they are never signed.
const UNSIGNED: [&str; 5] = ["authorization", "user-agent", "expect", "x-amzn-trace-id", "host"];

/// An access key, with its secret and an optional session token.
#[derive(Clone)]
pub struct AwsCredentials {
    access_key_id: String,
    secret_access_key: SecretString,
    session_token: Option<SecretString>,
}

impl AwsCredentials {
    /// Long-term credentials: an access key id and its secret.
    pub fn new(access_key_id: impl Into<String>, secret_access_key: SecretString) -> Self {
        Self { access_key_id: access_key_id.into(), secret_access_key, session_token: None }
    }

    /// Adds the session token of temporary credentials.
    #[must_use]
    pub fn with_session_token(mut self, token: SecretString) -> Self {
        self.session_token = Some(token);
        self
    }

    /// Reads `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and, if set,
    /// `AWS_SESSION_TOKEN`. Errors name the variables, never their values.
    pub fn from_env() -> Result<Self> {
        let read = |name: &str| {
            std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
        };
        let access_key_id = read("AWS_ACCESS_KEY_ID")
            .ok_or_else(|| Error::Config("AWS_ACCESS_KEY_ID is not set".into()))?;
        let secret = read("AWS_SECRET_ACCESS_KEY")
            .ok_or_else(|| Error::Config("AWS_SECRET_ACCESS_KEY is not set".into()))?;
        let mut credentials = Self::new(access_key_id, SecretString::new(secret));
        if let Some(token) = read("AWS_SESSION_TOKEN") {
            credentials = credentials.with_session_token(SecretString::new(token));
        }
        Ok(credentials)
    }

    /// The access key id, which is not secret.
    pub fn access_key_id(&self) -> &str {
        &self.access_key_id
    }

    /// The secret access key.
    pub fn secret_access_key(&self) -> &SecretString {
        &self.secret_access_key
    }

    /// The session token, for temporary credentials.
    pub fn session_token(&self) -> Option<&SecretString> {
        self.session_token.as_ref()
    }
}

impl fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"[REDACTED]")
            .field("session_token", &self.session_token.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

/// The region in `AWS_REGION`, else `AWS_DEFAULT_REGION`.
pub fn region_from_env() -> Result<String> {
    ["AWS_REGION", "AWS_DEFAULT_REGION"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .map(|value| value.trim().to_owned())
        .find(|value| !value.is_empty())
        .ok_or_else(|| Error::Config("AWS_REGION is not set".into()))
}

/// How S3 requests declare their payload in `x-amz-content-sha256`; see
/// [`SigV4Signer::for_s3`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S3Payload {
    /// The SHA-256 of the body (of the empty string for a GET), which S3
    /// checks against the body it receives.
    Signed,
    /// `UNSIGNED-PAYLOAD`: the body is not part of the signature.
    Unsigned,
}

/// Signs requests for one service in one region.
#[derive(Clone)]
pub struct SigV4Signer {
    credentials: AwsCredentials,
    region: String,
    service: String,
    s3: Option<S3Payload>,
}

impl fmt::Debug for SigV4Signer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigV4Signer")
            .field("credentials", &self.credentials)
            .field("region", &self.region)
            .field("service", &self.service)
            .field("s3", &self.s3)
            .finish()
    }
}

impl SigV4Signer {
    /// Creates a signer. `region` (such as `us-east-1`) and `service` (such
    /// as `dynamodb`) must be lowercase letters, digits and `-`.
    pub fn new(
        credentials: AwsCredentials,
        region: impl Into<String>,
        service: impl Into<String>,
    ) -> Result<Self> {
        let (region, service) = (region.into(), service.into());
        for (what, value) in [("region", &region), ("service", &service)] {
            let valid = (1..=64).contains(&value.len())
                && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
            if !valid {
                return Err(Error::Config(format!(
                    "the AWS {what} must be 1 to 64 lowercase letters, digits or `-`"
                )));
            }
        }
        if credentials.access_key_id.is_empty()
            || !credentials.access_key_id.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Err(Error::Config(
                "the AWS access key id must be ASCII letters and digits".into(),
            ));
        }
        Ok(Self { credentials, region, service, s3: None })
    }

    /// Signs with Amazon S3's rules instead of those of the other services:
    /// path segments are percent-encoded once and never normalized, and the
    /// `x-amz-content-sha256` header, which S3 requires, is added and signed
    /// with the hash of the body or `UNSIGNED-PAYLOAD`. Use the service name
    /// `s3`. Paths should already be encoded as S3 expects (every byte but
    /// `A-Z a-z 0-9 - _ . ~` and `/`).
    #[must_use]
    pub fn for_s3(mut self, payload: S3Payload) -> Self {
        self.s3 = Some(payload);
        self
    }

    /// The region.
    pub fn region(&self) -> &str {
        &self.region
    }

    /// The credentials.
    pub fn credentials(&self) -> &AwsCredentials {
        &self.credentials
    }

    /// The headers that sign `request` at `time`: `x-amz-date`,
    /// `x-amz-content-sha256` for S3, `x-amz-security-token` with temporary
    /// credentials, and `authorization`.
    pub fn sign_at(
        &self,
        request: &SignableRequest<'_>,
        time: SystemTime,
    ) -> Result<Vec<(String, String)>> {
        let stamp = Timestamp::from(time)?;
        let mut added = vec![("x-amz-date".to_owned(), stamp.date_time.clone())];
        let payload_hash = match self.s3 {
            Some(S3Payload::Unsigned) => UNSIGNED_PAYLOAD.to_owned(),
            _ => hex(&Sha256::digest(request.body)),
        };
        if self.s3.is_some() {
            added.push(("x-amz-content-sha256".to_owned(), payload_hash.clone()));
        }
        if let Some(token) = &self.credentials.session_token {
            added.push(("x-amz-security-token".to_owned(), token.expose().trim().to_owned()));
        }
        let rules = Rules { s3: self.s3.is_some(), payload_hash: &payload_hash };
        let (canonical, signed_headers) = canonical_request(request, &added, &rules)?;
        let scope = format!("{}/{}/{}/aws4_request", stamp.date, self.region, self.service);
        let string_to_sign = format!(
            "{ALGORITHM}\n{}\n{scope}\n{}",
            stamp.date_time,
            hex(&Sha256::digest(canonical.as_bytes()))
        );
        let key = signing_key(
            &self.credentials.secret_access_key,
            &stamp.date,
            &self.region,
            &self.service,
        )?;
        let signature = hex(&hmac(&key, string_to_sign.as_bytes())?);
        added.push((
            "authorization".to_owned(),
            format!(
                "{ALGORITHM} Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
                self.credentials.access_key_id
            ),
        ));
        Ok(added)
    }
}

#[async_trait]
impl RequestSigner for SigV4Signer {
    async fn sign(&self, request: &SignableRequest<'_>) -> Result<Vec<(String, String)>> {
        self.sign_at(request, SystemTime::now())
    }
}

/// `YYYYMMDD` and `YYYYMMDDTHHMMSSZ` in UTC.
struct Timestamp {
    date: String,
    date_time: String,
}

impl Timestamp {
    fn from(time: SystemTime) -> Result<Self> {
        let seconds = time
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::Config("the system clock is before 1970".into()))?
            .as_secs();
        let days = i64::try_from(seconds / 86_400)
            .map_err(|_| Error::Config("the system clock is out of range".into()))?;
        let (year, month, day) = civil_from_days(days);
        let rest = seconds % 86_400;
        let date = format!("{year:04}{month:02}{day:02}");
        let date_time = format!("{date}T{:02}{:02}{:02}Z", rest / 3600, rest / 60 % 60, rest % 60);
        Ok(Self { date, date_time })
    }
}

/// The proleptic Gregorian date of a day count since 1970-01-01, after
/// Howard Hinnant's `civil_from_days`.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    // `day` is 1..=31 and `month` 1..=12, so the casts cannot truncate.
    (year, u32::try_from(month).unwrap_or(1), u32::try_from(day).unwrap_or(1))
}

/// What differs between S3 and the other services.
struct Rules<'a> {
    /// S3's path encoding.
    s3: bool,
    /// The last line of the canonical request.
    payload_hash: &'a str,
}

/// The canonical request and the signed header names.
fn canonical_request(
    request: &SignableRequest<'_>,
    added: &[(String, String)],
    rules: &Rules<'_>,
) -> Result<(String, String)> {
    let url = request.url;
    let host =
        url.host_str().ok_or_else(|| Error::InvalidInput("the request URL has no host".into()))?;
    let host = match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    };
    let mut headers: Vec<(String, String)> = vec![("host".to_owned(), host)];
    // For S3 the signer's own payload hash replaces one the caller set.
    let own = |name: &str| rules.s3 && name.trim().eq_ignore_ascii_case("x-amz-content-sha256");
    for (name, value) in request.headers.iter().filter(|(name, _)| !own(name)).chain(added) {
        let name = name.trim().to_ascii_lowercase();
        if UNSIGNED.contains(&name.as_str()) {
            continue;
        }
        headers.push((name, value.split_whitespace().collect::<Vec<_>>().join(" ")));
    }
    // Sort by name, keeping the order of repeated headers, then join them.
    headers.sort_by(|a, b| a.0.cmp(&b.0));
    let mut merged: Vec<(String, String)> = Vec::with_capacity(headers.len());
    for (name, value) in headers {
        match merged.last_mut() {
            Some((last, joined)) if *last == name => {
                joined.push(',');
                joined.push_str(&value);
            }
            _ => merged.push((name, value)),
        }
    }
    let signed: Vec<&str> = merged.iter().map(|(name, _)| name.as_str()).collect();
    let signed = signed.join(";");
    let mut canonical = String::new();
    canonical.push_str(&request.method.to_ascii_uppercase());
    canonical.push('\n');
    if rules.s3 {
        canonical.push_str(&s3_canonical_path(url.path()));
    } else {
        canonical.push_str(&canonical_path(url.path()));
    }
    canonical.push('\n');
    canonical.push_str(&canonical_query(url.query().unwrap_or_default()));
    canonical.push('\n');
    for (name, value) in &merged {
        let _ = writeln!(canonical, "{name}:{value}");
    }
    canonical.push('\n');
    canonical.push_str(&signed);
    canonical.push('\n');
    canonical.push_str(rules.payload_hash);
    Ok((canonical, signed))
}

/// Each segment decoded, then encoded twice, as services other than S3
/// expect. The `url` crate has already removed `.` and `..` segments.
fn canonical_path(path: &str) -> String {
    if path.is_empty() {
        return "/".to_owned();
    }
    path.split('/')
        .map(|segment| uri_encode(uri_encode(&percent_decode(segment)).as_bytes()))
        .collect::<Vec<_>>()
        .join("/")
}

/// Each segment decoded and encoded once, as S3 expects; nothing is
/// normalized.
fn s3_canonical_path(path: &str) -> String {
    if path.is_empty() {
        return "/".to_owned();
    }
    path.split('/')
        .map(|segment| uri_encode(&percent_decode(segment)))
        .collect::<Vec<_>>()
        .join("/")
}

/// Parameters decoded, encoded once, and sorted by name, then value.
fn canonical_query(query: &str) -> String {
    let mut pairs: Vec<(String, String)> = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            (uri_encode(&percent_decode(name)), uri_encode(&percent_decode(value)))
        })
        .collect();
    pairs.sort();
    pairs.iter().map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join("&")
}

/// Encodes every byte except unreserved characters (`A-Z a-z 0-9 - _ . ~`).
fn uri_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &byte in bytes {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// Decodes `%XX` escapes; anything else, `+` included, stays as is.
fn percent_decode(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (bytes[i], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    out
}

fn hmac(key: &[u8], data: &[u8]) -> Result<[u8; 32]> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key)
        .map_err(|_| Error::Config("cannot key HMAC-SHA256".into()))?;
    mac.update(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&mac.finalize().into_bytes());
    Ok(out)
}

/// The key derived from the secret for one day, region and service.
fn signing_key(secret: &SecretString, date: &str, region: &str, service: &str) -> Result<[u8; 32]> {
    let secret = zeroize::Zeroizing::new(format!("AWS4{}", secret.expose().trim()));
    let key = hmac(secret.as_bytes(), date.as_bytes())?;
    let key = hmac(&key, region.as_bytes())?;
    let key = hmac(&key, service.as_bytes())?;
    hmac(&key, b"aws4_request")
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::time::Duration;

    use url::Url;

    use super::*;

    /// The credentials, region, service and time of the AWS SigV4 test
    /// suite (`aws4_testsuite`, as shipped with botocore and aws-c-auth).
    fn suite_signer() -> SigV4Signer {
        let credentials = AwsCredentials::new(
            "AKIDEXAMPLE",
            SecretString::new("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"),
        );
        SigV4Signer::new(credentials, "us-east-1", "service").unwrap()
    }

    /// 2015-08-30T12:36:00Z.
    fn suite_time() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_440_938_160)
    }

    fn authorization(method: &str, url: &str, headers: &[(&str, &str)], body: &[u8]) -> String {
        let url = Url::parse(url).unwrap();
        let headers: Vec<(String, String)> =
            headers.iter().map(|(n, v)| ((*n).to_owned(), (*v).to_owned())).collect();
        let request = SignableRequest { method, url: &url, headers: &headers, body };
        let signed = suite_signer().sign_at(&request, suite_time()).unwrap();
        assert_eq!(signed[0], ("x-amz-date".to_owned(), "20150830T123600Z".to_owned()));
        signed.into_iter().find(|(n, _)| n == "authorization").unwrap().1
    }

    fn expected(signed_headers: &str, signature: &str) -> String {
        format!(
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
             SignedHeaders={signed_headers}, Signature={signature}"
        )
    }

    #[test]
    fn suite_get_vanilla() {
        assert_eq!(
            authorization("GET", "https://example.amazonaws.com/", &[], b""),
            expected(
                "host;x-amz-date",
                "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
            )
        );
    }

    #[test]
    fn suite_post_vanilla() {
        assert_eq!(
            authorization("POST", "https://example.amazonaws.com/", &[], b""),
            expected(
                "host;x-amz-date",
                "5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b"
            )
        );
    }

    #[test]
    fn suite_get_vanilla_query_order_key_case() {
        assert_eq!(
            authorization(
                "GET",
                "https://example.amazonaws.com/?Param2=value2&Param1=value1",
                &[],
                b""
            ),
            expected(
                "host;x-amz-date",
                "b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500"
            )
        );
    }

    #[test]
    fn suite_get_vanilla_utf8_query() {
        assert_eq!(
            authorization("GET", "https://example.amazonaws.com/?\u{1234}=bar", &[], b""),
            expected(
                "host;x-amz-date",
                "2cdec8eed098649ff3a119c94853b13c643bcf08f8b0a1d91e12c9027818dd04"
            )
        );
    }

    #[test]
    fn suite_get_header_value_trim() {
        let headers = [("My-Header1", " value1"), ("My-Header2", " \"a   b   c\"")];
        assert_eq!(
            authorization("GET", "https://example.amazonaws.com/", &headers, b""),
            expected(
                "host;my-header1;my-header2;x-amz-date",
                "acc3ed3afb60bb290fc8d2dd0098b9911fcaa05412b367055dee359757a9c736"
            )
        );
    }

    #[test]
    fn suite_post_x_www_form_urlencoded() {
        let headers = [("Content-Type", "application/x-www-form-urlencoded")];
        assert_eq!(
            authorization("POST", "https://example.amazonaws.com/", &headers, b"Param1=value1"),
            expected(
                "content-type;host;x-amz-date",
                "ff11897932ad3f4e8b18135d722051e5ac45fc38421b1da7b9d196a0fe09473a"
            )
        );
    }

    /// The examples of "Signature Calculations for the Authorization Header"
    /// in the Amazon S3 API reference: bucket `examplebucket`, 2013-05-24.
    fn s3_example(path_and_query: &str, headers: &[(&str, &str)]) -> Vec<(String, String)> {
        let credentials = AwsCredentials::new(
            "AKIAIOSFODNN7EXAMPLE",
            SecretString::new("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        );
        let signer =
            SigV4Signer::new(credentials, "us-east-1", "s3").unwrap().for_s3(S3Payload::Signed);
        let url =
            Url::parse(&format!("https://examplebucket.s3.amazonaws.com{path_and_query}")).unwrap();
        let headers: Vec<(String, String)> =
            headers.iter().map(|(n, v)| ((*n).to_owned(), (*v).to_owned())).collect();
        let request = SignableRequest { method: "GET", url: &url, headers: &headers, body: b"" };
        signer.sign_at(&request, UNIX_EPOCH + Duration::from_secs(1_369_353_600)).unwrap()
    }

    fn s3_expected(signed_headers: &str, signature: &str) -> String {
        format!(
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, \
             SignedHeaders={signed_headers}, Signature={signature}"
        )
    }

    const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    #[test]
    fn s3_get_object_example() {
        let signed = s3_example("/test.txt", &[("Range", "bytes=0-9")]);
        assert_eq!(signed[0], ("x-amz-date".to_owned(), "20130524T000000Z".to_owned()));
        assert_eq!(signed[1], ("x-amz-content-sha256".to_owned(), EMPTY_SHA256.to_owned()));
        assert_eq!(
            signed[2].1,
            s3_expected(
                "host;range;x-amz-content-sha256;x-amz-date",
                "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
            )
        );
    }

    #[test]
    fn s3_list_objects_and_lifecycle_examples() {
        let signed = s3_example("/?max-keys=2&prefix=J", &[]);
        assert_eq!(
            signed[2].1,
            s3_expected(
                "host;x-amz-content-sha256;x-amz-date",
                "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
            )
        );
        // A caller's own payload hash header is replaced by the signer's.
        let signed = s3_example("/?lifecycle", &[("x-amz-content-sha256", "bogus")]);
        assert_eq!(
            signed[2].1,
            s3_expected(
                "host;x-amz-content-sha256;x-amz-date",
                "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"
            )
        );
    }

    #[test]
    fn s3_paths_are_encoded_once_and_unsigned_payloads_declared() {
        assert_eq!(s3_canonical_path("/a%20b/c%3Dd/%2E%2E/"), "/a%20b/c%3Dd/../");
        assert_eq!(s3_canonical_path(""), "/");
        let credentials = AwsCredentials::new("AKID", SecretString::new("s"));
        let signer =
            SigV4Signer::new(credentials, "us-east-1", "s3").unwrap().for_s3(S3Payload::Unsigned);
        let url = Url::parse("http://127.0.0.1:9000/bucket/key").unwrap();
        let request = SignableRequest { method: "PUT", url: &url, headers: &[], body: b"data" };
        let signed = signer.sign_at(&request, suite_time()).unwrap();
        assert_eq!(signed[1], ("x-amz-content-sha256".to_owned(), "UNSIGNED-PAYLOAD".to_owned()));
        // Other services send no payload header.
        let plain = suite_signer();
        let url = Url::parse("https://example.amazonaws.com/").unwrap();
        let request = SignableRequest { method: "GET", url: &url, headers: &[], body: b"" };
        let signed = plain.sign_at(&request, suite_time()).unwrap();
        assert!(signed.iter().all(|(name, _)| name != "x-amz-content-sha256"));
    }

    #[test]
    fn derives_the_documented_signing_key() {
        // "Derive a signing key" example of the AWS documentation (IAM).
        let secret = SecretString::new("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY");
        let key = signing_key(&secret, "20120215", "us-east-1", "iam").unwrap();
        assert_eq!(hex(&key), "f4780e2d9f65fa895f9c67b32ce1baf0b0d8a43505a000a1a9e090d414db404d");
    }

    #[test]
    fn session_tokens_are_signed_and_never_printed() {
        let credentials = AwsCredentials::new("AKID", SecretString::new("topsecret"))
            .with_session_token(SecretString::new("tok3n"));
        let debug = format!("{credentials:?}");
        assert!(!debug.contains("topsecret") && !debug.contains("tok3n"), "{debug}");
        let signer = SigV4Signer::new(credentials, "eu-west-1", "dynamodb").unwrap();
        assert!(!format!("{signer:?}").contains("topsecret"));
        let url = Url::parse("http://127.0.0.1:8000/").unwrap();
        let request = SignableRequest { method: "POST", url: &url, headers: &[], body: b"{}" };
        let signed = signer.sign_at(&request, suite_time()).unwrap();
        assert_eq!(signed[1], ("x-amz-security-token".to_owned(), "tok3n".to_owned()));
        assert!(signed[2].1.contains("SignedHeaders=host;x-amz-date;x-amz-security-token,"));
        assert!(!signed[2].1.contains("topsecret"));
    }

    #[test]
    fn canonical_parts() {
        assert_eq!(canonical_path(""), "/");
        assert_eq!(canonical_path("/a%20b/c=d"), "/a%2520b/c%253Dd");
        assert_eq!(canonical_query("b=2&a=x+y&a=1&c"), "a=1&a=x%2By&b=2&c=");
        let url = Url::parse("http://[::1]:9000/x").unwrap();
        let request = SignableRequest { method: "get", url: &url, headers: &[], body: b"" };
        let rules = Rules { s3: false, payload_hash: "" };
        let (canonical, signed) = canonical_request(&request, &[], &rules).unwrap();
        assert!(canonical.starts_with("GET\n/x\n\nhost:[::1]:9000\n\nhost\n"), "{canonical}");
        assert_eq!(signed, "host");
    }

    #[test]
    fn formats_dates() {
        let stamp = Timestamp::from(suite_time()).unwrap();
        assert_eq!(
            (stamp.date.as_str(), stamp.date_time.as_str()),
            ("20150830", "20150830T123600Z")
        );
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
    }

    #[test]
    fn rejects_bad_names() {
        let credentials = || AwsCredentials::new("AKID", SecretString::new("s"));
        assert!(SigV4Signer::new(credentials(), "US-EAST-1", "dynamodb").is_err());
        assert!(SigV4Signer::new(credentials(), "us-east-1", "").is_err());
        let bad = AwsCredentials::new("AK ID", SecretString::new("s"));
        assert!(SigV4Signer::new(bad, "us-east-1", "dynamodb").is_err());
    }
}
