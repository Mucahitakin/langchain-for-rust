//! Private keys and certificates as `cryptography` (OpenSSL) loads them for
//! `CertificateCredential`: PKCS#12 files through `PKCS12_parse`, and PEM
//! files whose keys may be PKCS#8, PKCS#1 or traditional OpenSSL-encrypted
//! PKCS#1 (`Proc-Type: 4,ENCRYPTED` with `DEK-Info`).

use aws_lc_rs::signature::{KeyPair as _, RsaKeyPair};
use cbc::cipher::block_padding::Pkcs7;
use cbc::cipher::{BlockDecryptMut, InnerIvInit, KeyInit, KeyIvInit};
use cms::content_info::ContentInfo;
use cms::encrypted_data::EncryptedData;
use der::asn1::{ContextSpecific, OctetString};
use der::{Any, Decode, Encode};
use hmac::Mac;
use pkcs12::cert_type::CertBag;
use pkcs12::kdf::{Pkcs12KeyType, derive_key};
use pkcs12::pbe_params::{EncryptedPrivateKeyInfo, Pkcs12PbeParams};
use pkcs12::pfx::Pfx;
use pkcs12::safe_bag::SafeContents;
use rc4::StreamCipher;
use x509_cert::spki::AlgorithmIdentifierOwned;

/// `ValueError` of `load_pkcs12_certificate` for data it cannot parse.
pub(super) const DESERIALIZE: &str = "Failed to deserialize certificate in PEM or PKCS12 format";
/// `ValueError` of `load_pkcs12_certificate` without a key.
pub(super) const NO_KEY: &str = "The certificate must include its private key";
/// `ValueError` of `get_client_credential` for a key that is not RSA.
pub(super) const NOT_RSA: &str =
    "The certificate must have an RSA private key because RS256 is used for signing";
const BAD_DECRYPT: &str = "Bad decrypt. Incorrect password?";
const COULD_NOT_DESERIALIZE: &str = "Could not deserialize key data. The data may be in an \
     incorrect format, the provided password may be incorrect, it may be encrypted with an \
     unsupported algorithm, or it may be an unsupported key type (e.g. EC curves with explicit \
     parameters).";

/// A PEM block: label, headers and DER.
pub(super) struct PemBlock {
    pub(super) label: String,
    pub(super) headers: Vec<(String, String)>,
    pub(super) der: Vec<u8>,
}

/// The PEM blocks of a file, with their RFC 1421 headers.
pub(super) fn pem_blocks(text: &str) -> Vec<PemBlock> {
    use base64::Engine as _;
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("-----BEGIN ") {
        let after = &rest[start + 11..];
        let Some(label_end) = after.find("-----") else { break };
        let label = after[..label_end].to_owned();
        let body_start = &after[label_end + 5..];
        let end_marker = format!("-----END {label}-----");
        let Some(end) = body_start.find(&end_marker) else { break };
        let mut headers = Vec::new();
        let mut b64 = String::new();
        for line in body_start[..end].lines() {
            match line.split_once(':') {
                Some((name, value)) if b64.is_empty() => {
                    headers.push((name.trim().to_owned(), value.trim().to_owned()));
                }
                _ => b64.extend(line.chars().filter(|c| !c.is_whitespace())),
            }
        }
        if let Ok(der) = base64::engine::general_purpose::STANDARD.decode(b64) {
            out.push(PemBlock { label, headers, der });
        }
        rest = &body_start[end + end_marker.len()..];
    }
    out
}

fn hex_decode(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok()).collect()
}

/// `EVP_BytesToKey` with MD5, one iteration and the first 8 bytes of the
/// IV as salt, as `PEM_do_header` derives the key.
fn bytes_to_key(password: &[u8], salt: &[u8], len: usize) -> Vec<u8> {
    use md5::Digest as _;
    let mut key = Vec::with_capacity(len + 16);
    let mut previous: Vec<u8> = Vec::new();
    while key.len() < len {
        let mut hasher = md5::Md5::new();
        hasher.update(&previous);
        hasher.update(password);
        hasher.update(salt);
        previous = hasher.finalize().to_vec();
        key.extend_from_slice(&previous);
    }
    key.truncate(len);
    key
}

fn cbc_decrypt<C>(key: &[u8], iv: &[u8], data: &[u8]) -> Option<Vec<u8>>
where
    C: cbc::cipher::BlockCipher + cbc::cipher::BlockDecrypt + KeyInit,
{
    cbc::Decryptor::<C>::new_from_slices(key, iv).ok()?.decrypt_padded_vec_mut::<Pkcs7>(data).ok()
}

/// The PKCS#1 DER of a traditional encrypted PEM key (`DEK-Info`).
pub(super) fn decrypt_traditional(
    block: &PemBlock,
    password: Option<&str>,
) -> Result<Vec<u8>, String> {
    let header = |name: &str| {
        block.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    };
    let encrypted = header("Proc-Type").is_some_and(|v| v.replace(' ', "") == "4,ENCRYPTED");
    if !encrypted {
        if password.is_some_and(|p| !p.is_empty()) {
            return Err("Password was given but private key is not encrypted.".into());
        }
        return Ok(block.der.clone());
    }
    let Some(password) = password.filter(|p| !p.is_empty()) else {
        return Err("Password was not given but private key is encrypted".into());
    };
    let (cipher, iv) = header("DEK-Info")
        .and_then(|v| v.split_once(','))
        .map(|(c, iv)| (c.trim().to_uppercase(), iv.trim().to_owned()))
        .ok_or_else(|| COULD_NOT_DESERIALIZE.to_owned())?;
    let iv = hex_decode(&iv).ok_or_else(|| COULD_NOT_DESERIALIZE.to_owned())?;
    let (key_len, iv_len) = match cipher.as_str() {
        "DES-CBC" => (8, 8),
        "DES-EDE3-CBC" => (24, 8),
        "AES-128-CBC" => (16, 16),
        "AES-192-CBC" => (24, 16),
        "AES-256-CBC" => (32, 16),
        _ => return Err(COULD_NOT_DESERIALIZE.into()),
    };
    if iv.len() != iv_len {
        return Err(COULD_NOT_DESERIALIZE.into());
    }
    let key = bytes_to_key(password.as_bytes(), &iv[..8], key_len);
    let plain = match cipher.as_str() {
        "DES-CBC" => cbc_decrypt::<des::Des>(&key, &iv, &block.der),
        "DES-EDE3-CBC" => cbc_decrypt::<des::TdesEde3>(&key, &iv, &block.der),
        "AES-128-CBC" => cbc_decrypt::<aes::Aes128>(&key, &iv, &block.der),
        "AES-192-CBC" => cbc_decrypt::<aes::Aes192>(&key, &iv, &block.der),
        _ => cbc_decrypt::<aes::Aes256>(&key, &iv, &block.der),
    };
    plain.ok_or_else(|| BAD_DECRYPT.to_owned())
}

/// The password of `PKCS12_parse`: none (`NULL`, an empty BMP string
/// without terminator) or a UTF-8 string.
#[derive(Clone, Copy)]
enum Pass<'a> {
    Null,
    Text(&'a str),
}

impl Pass<'_> {
    /// The PKCS#12 KDF input: big-endian UTF-16 and a 0 terminator.
    fn bmp(self) -> Vec<u8> {
        match self {
            Self::Null => Vec::new(),
            Self::Text(text) => {
                let mut out: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
                out.extend([0, 0]);
                out
            }
        }
    }

    /// The PBES2 (PBKDF2) input: the UTF-8 bytes.
    fn utf8(self) -> Vec<u8> {
        match self {
            Self::Null => Vec::new(),
            Self::Text(text) => text.as_bytes().to_vec(),
        }
    }
}

macro_rules! hmac_verify {
    ($digest:ty, $len:expr, $pass:expr, $mac:expr, $data:expr) => {{
        let key = derive_key::<$digest>(
            &$pass.bmp(),
            $mac.mac_salt.as_bytes(),
            Pkcs12KeyType::Mac,
            $mac.iterations,
            $len,
        );
        <hmac::Hmac<$digest> as Mac>::new_from_slice(&key).is_ok_and(|mut h| {
            h.update($data);
            h.verify_slice($mac.mac.digest.as_bytes()).is_ok()
        })
    }};
}

/// The HMAC of `data` under `key` with the digest of an `hmacWith*` OID
/// equals `expected`.
fn hmac_matches(hmac_oid: &str, key: &[u8], data: &[u8], expected: &[u8]) -> bool {
    macro_rules! check {
        ($digest:ty) => {
            <hmac::Hmac<$digest> as Mac>::new_from_slice(key).is_ok_and(|mut h| {
                h.update(data);
                h.verify_slice(expected).is_ok()
            })
        };
    }
    match hmac_oid {
        "1.2.840.113549.2.7" => check!(sha1::Sha1),
        "1.2.840.113549.2.8" => check!(sha2::Sha224),
        "1.2.840.113549.2.9" => check!(sha2::Sha256),
        "1.2.840.113549.2.10" => check!(sha2::Sha384),
        "1.2.840.113549.2.11" => check!(sha2::Sha512),
        _ => false,
    }
}

/// PBMAC1 (RFC 9579) as OpenSSL 3.4+ verifies it: the key is PBKDF2 of the
/// password's bytes with the salt, iterations, key length and PRF of the
/// PBKDF2 parameters (the `macSalt` and `iterations` of the MAC data are
/// not used), the MAC that of the `messageAuthScheme`.
fn verify_pbmac1(mac: &pkcs12::mac_data::MacData, pass: Pass<'_>, data: &[u8]) -> bool {
    use pkcs5::pbes2::{Pbkdf2Params, Pbkdf2Prf};
    let Some(params) = mac.mac.algorithm.parameters.as_ref().and_then(|p| p.to_der().ok()) else {
        return false;
    };
    let Ok(algorithms) = Vec::<AlgorithmIdentifierOwned>::from_der(&params) else {
        return false;
    };
    let [kdf, scheme] = algorithms.as_slice() else { return false };
    if kdf.oid.to_string() != "1.2.840.113549.1.5.12" {
        return false;
    }
    let Some(kdf_params) = kdf.parameters.as_ref().and_then(|p| p.to_der().ok()) else {
        return false;
    };
    let Ok(kdf_params) = Pbkdf2Params::from_der(&kdf_params) else { return false };
    if kdf_params.iteration_count == 0 {
        return false;
    }
    let password = pass.utf8();
    let mut key = vec![0u8; kdf_params.key_length.map_or(0, usize::from)];
    let (salt, rounds) = (kdf_params.salt, kdf_params.iteration_count);
    match kdf_params.prf {
        Pbkdf2Prf::HmacWithSha1 => {
            pbkdf2::pbkdf2_hmac::<sha1::Sha1>(&password, salt, rounds, &mut key)
        }
        Pbkdf2Prf::HmacWithSha224 => {
            pbkdf2::pbkdf2_hmac::<sha2::Sha224>(&password, salt, rounds, &mut key);
        }
        Pbkdf2Prf::HmacWithSha256 => {
            pbkdf2::pbkdf2_hmac::<sha2::Sha256>(&password, salt, rounds, &mut key);
        }
        Pbkdf2Prf::HmacWithSha384 => {
            pbkdf2::pbkdf2_hmac::<sha2::Sha384>(&password, salt, rounds, &mut key);
        }
        Pbkdf2Prf::HmacWithSha512 => {
            pbkdf2::pbkdf2_hmac::<sha2::Sha512>(&password, salt, rounds, &mut key);
        }
        _ => return false,
    }
    hmac_matches(&scheme.oid.to_string(), &key, data, mac.mac.digest.as_bytes())
}

/// `PKCS12_verify_mac`.
fn verify_mac(mac: &pkcs12::mac_data::MacData, pass: Pass<'_>, data: &[u8]) -> bool {
    match mac.mac.algorithm.oid.to_string().as_str() {
        "1.2.840.113549.1.5.14" => verify_pbmac1(mac, pass, data),
        "1.3.14.3.2.26" => hmac_verify!(sha1::Sha1, 20, pass, mac, data),
        "2.16.840.1.101.3.4.2.4" => hmac_verify!(sha2::Sha224, 28, pass, mac, data),
        "2.16.840.1.101.3.4.2.1" => hmac_verify!(sha2::Sha256, 32, pass, mac, data),
        "2.16.840.1.101.3.4.2.2" => hmac_verify!(sha2::Sha384, 48, pass, mac, data),
        "2.16.840.1.101.3.4.2.3" => hmac_verify!(sha2::Sha512, 64, pass, mac, data),
        _ => false,
    }
}

/// Whether `cryptography` loads OpenSSL's legacy provider (RC2, RC4):
/// unless `CRYPTOGRAPHY_OPENSSL_NO_LEGACY` is set to a non-empty value
/// other than `0`. Read once, as `cryptography` reads it when its bindings
/// load.
fn legacy_provider() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| legacy_from(std::env::var("CRYPTOGRAPHY_OPENSSL_NO_LEGACY").ok()))
}

/// `!env::var(..).is_ok_and(|v| !v.is_empty() && v != "0")`.
fn legacy_from(no_legacy: Option<String>) -> bool {
    !no_legacy.is_some_and(|v| !v.is_empty() && v != "0")
}

/// `PKCS12_pbe_crypt`: PBES2, or the PKCS#12 PBE schemes of RC4, 3DES and
/// RC2 (RC4 and RC2 only with the legacy provider, else the bag does not
/// decrypt and loading fails as OpenSSL's does).
fn pbe_decrypt(alg: &AlgorithmIdentifierOwned, pass: Pass<'_>, data: &[u8]) -> Option<Vec<u8>> {
    let params = alg.parameters.as_ref()?.to_der().ok()?;
    let oid = alg.oid.to_string();
    if oid == "1.2.840.113549.1.5.13" {
        let params = pkcs5::pbes2::Parameters::from_der(&params).ok()?;
        return params.decrypt(pass.utf8(), data).ok();
    }
    if let Some(rc4_key_len) = match oid.as_str() {
        "1.2.840.113549.1.12.1.1" => Some(16),
        "1.2.840.113549.1.12.1.2" => Some(5),
        _ => None,
    } {
        if !legacy_provider() {
            return None;
        }
        // A stream cipher: no IV and no padding.
        let params = Pkcs12PbeParams::from_der(&params).ok()?;
        let key = derive_key::<sha1::Sha1>(
            &pass.bmp(),
            params.salt.as_bytes(),
            Pkcs12KeyType::EncryptionKey,
            params.iterations,
            rc4_key_len,
        );
        let mut out = data.to_vec();
        if rc4_key_len == 16 {
            rc4::Rc4::<rc4::consts::U16>::new_from_slice(&key).ok()?.apply_keystream(&mut out);
        } else {
            rc4::Rc4::<rc4::consts::U5>::new_from_slice(&key).ok()?.apply_keystream(&mut out);
        }
        return Some(out);
    }
    let (key_len, rc2_bits) = match oid.as_str() {
        "1.2.840.113549.1.12.1.3" => (24, None),
        "1.2.840.113549.1.12.1.4" => (16, None),
        "1.2.840.113549.1.12.1.5" => (16, Some(128)),
        "1.2.840.113549.1.12.1.6" => (5, Some(40)),
        _ => return None,
    };
    if rc2_bits.is_some() && !legacy_provider() {
        return None;
    }
    let params = Pkcs12PbeParams::from_der(&params).ok()?;
    let derive = |id, len| {
        derive_key::<sha1::Sha1>(&pass.bmp(), params.salt.as_bytes(), id, params.iterations, len)
    };
    let key = derive(Pkcs12KeyType::EncryptionKey, key_len);
    let iv = derive(Pkcs12KeyType::Iv, 8);
    match rc2_bits {
        Some(bits) => {
            let cipher = rc2::Rc2::new_with_eff_key_len(&key, bits);
            cbc::Decryptor::<rc2::Rc2>::inner_iv_slice_init(cipher, &iv)
                .ok()?
                .decrypt_padded_vec_mut::<Pkcs7>(data)
                .ok()
        }
        None if key_len == 24 => cbc_decrypt::<des::TdesEde3>(&key, &iv, data),
        None => cbc_decrypt::<des::TdesEde2>(&key, &iv, data),
    }
}

/// The inner DER of a `[0] EXPLICIT` bag value.
fn explicit(value: &[u8]) -> Option<Vec<u8>> {
    ContextSpecific::<Any>::from_der(value).ok()?.value.to_der().ok()
}

/// `parse_bags`: the first key (PKCS#8 DER) and every X.509 certificate.
fn parse_bags(
    bags: SafeContents,
    pass: Pass<'_>,
    key: &mut Option<Vec<u8>>,
    certs: &mut Vec<Vec<u8>>,
) -> Option<()> {
    for bag in bags {
        match bag.bag_id.to_string().as_str() {
            // keyBag
            "1.2.840.113549.1.12.10.1.1" => {
                if key.is_none() {
                    *key = Some(explicit(&bag.bag_value)?);
                }
            }
            // pkcs8ShroudedKeyBag
            "1.2.840.113549.1.12.10.1.2" => {
                if key.is_none() {
                    let info = ContextSpecific::<EncryptedPrivateKeyInfo>::from_der(&bag.bag_value)
                        .ok()?;
                    *key = Some(pbe_decrypt(
                        &info.value.encryption_algorithm,
                        pass,
                        info.value.encrypted_data.as_bytes(),
                    )?);
                }
            }
            // certBag: only X.509 certificates.
            "1.2.840.113549.1.12.10.1.3" => {
                let cert = ContextSpecific::<CertBag>::from_der(&bag.bag_value).ok()?;
                if cert.value.cert_id.to_string() == "1.2.840.113549.1.9.22.1" {
                    certs.push(cert.value.cert_value.as_bytes().to_vec());
                }
            }
            // safeContentsBag
            "1.2.840.113549.1.12.10.1.6" => {
                let inner = SafeContents::from_der(&explicit(&bag.bag_value)?).ok()?;
                parse_bags(inner, pass, key, certs)?;
            }
            _ => {}
        }
    }
    Some(())
}

fn octets(info: &ContentInfo) -> Option<Vec<u8>> {
    Some(OctetString::from_der(&info.content.to_der().ok()?).ok()?.as_bytes().to_vec())
}

/// The key, the certificate of the key and the other certificates.
type Parsed = (Option<Vec<u8>>, Option<Vec<u8>>, Vec<Vec<u8>>);

/// `PKCS12_parse` as `pkcs12.load_key_and_certificates`: the PKCS#8 key,
/// then the certificate of the key followed by the others.
fn parse_pkcs12(data: &[u8], password: Option<&str>) -> Option<Parsed> {
    const DATA: &str = "1.2.840.113549.1.7.1";
    const ENCRYPTED_DATA: &str = "1.2.840.113549.1.7.6";
    let pfx = Pfx::from_der(data).ok()?;
    if pfx.auth_safe.content_type.to_string() != DATA {
        return None;
    }
    let auth_safe = octets(&pfx.auth_safe)?;
    // An empty password: NULL when there is no MAC or it verifies with
    // NULL, else "".
    let pass = match password.filter(|p| !p.is_empty()) {
        None => match &pfx.mac_data {
            None => Pass::Null,
            Some(mac) if verify_mac(mac, Pass::Null, &auth_safe) => Pass::Null,
            Some(mac) if verify_mac(mac, Pass::Text(""), &auth_safe) => Pass::Text(""),
            Some(_) => return None,
        },
        Some(text) => {
            if let Some(mac) = &pfx.mac_data
                && !verify_mac(mac, Pass::Text(text), &auth_safe)
            {
                return None;
            }
            Pass::Text(text)
        }
    };
    let safes: Vec<ContentInfo> = Vec::<ContentInfo>::from_der(&auth_safe).ok()?;
    let mut key = None;
    let mut certs = Vec::new();
    for safe in &safes {
        let bags = match safe.content_type.to_string().as_str() {
            DATA => octets(safe)?,
            ENCRYPTED_DATA => {
                let encrypted = EncryptedData::from_der(&safe.content.to_der().ok()?).ok()?;
                let info = &encrypted.enc_content_info;
                match &info.encrypted_content {
                    Some(content) => pbe_decrypt(&info.content_enc_alg, pass, content.as_bytes())?,
                    None => continue,
                }
            }
            _ => continue,
        };
        parse_bags(SafeContents::from_der(&bags).ok()?, pass, &mut key, &mut certs)?;
    }
    // The certificate whose public key is the key's; the rest are `ca`.
    let public = key
        .as_deref()
        .and_then(|k| RsaKeyPair::from_pkcs8(k).ok())
        .map(|k| k.public_key().as_ref().to_vec());
    let mut cert = None;
    let mut others = Vec::new();
    for candidate in certs {
        let matches = cert.is_none()
            && public.as_ref().is_some_and(|public| {
                x509_cert::Certificate::from_der(&candidate).is_ok_and(|c| {
                    c.tbs_certificate.subject_public_key_info.subject_public_key.raw_bytes()
                        == public.as_slice()
                })
            });
        if matches {
            cert = Some(candidate);
        } else {
            others.push(candidate);
        }
    }
    Some((key, cert, others))
}

/// `load_pkcs12_certificate` and the RSA check of `get_client_credential`:
/// the key and the certificates, the signing one first.
pub(super) fn load_pkcs12(
    data: &[u8],
    password: Option<&str>,
) -> Result<(RsaKeyPair, Vec<Vec<u8>>), &'static str> {
    let (key, cert, others) = parse_pkcs12(data, password).ok_or(DESERIALIZE)?;
    let key = key.ok_or(NO_KEY)?;
    let rsa = RsaKeyPair::from_pkcs8(&key);
    let cert = match cert {
        Some(cert) => cert,
        // A non-RSA key cannot be matched here; its error comes first.
        None if rsa.is_err() && !others.is_empty() => return Err(NOT_RSA),
        None => return Err(DESERIALIZE),
    };
    let key = rsa.map_err(|_| NOT_RSA)?;
    let mut certs = vec![cert];
    certs.extend(others);
    Ok((key, certs))
}

/// A known OID, for tests.
#[cfg(test)]
pub(super) fn oid(text: &str) -> der::asn1::ObjectIdentifier {
    der::asn1::ObjectIdentifier::new_unwrap(text)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn bytes_to_key_matches_openssl() {
        // `openssl enc -aes-128-cbc -k password -S 0102030405060708 -P -md md5`
        // key = EVP_BytesToKey: MD5(password || salt).
        let salt = [1, 2, 3, 4, 5, 6, 7, 8];
        let key = bytes_to_key(b"password", &salt, 16);
        use md5::Digest as _;
        let mut expected = md5::Md5::new();
        expected.update(b"password");
        expected.update(salt);
        assert_eq!(key, expected.finalize().to_vec());
        assert_eq!(bytes_to_key(b"pw", &salt, 24).len(), 24);
    }

    #[test]
    fn traditional_pem_headers_and_passwords() {
        use base64::Engine as _;
        use cbc::cipher::BlockEncryptMut;
        let plain = b"0123456789abcdefPKCS1".to_vec();
        let iv = [7u8; 16];
        let key = bytes_to_key(b"secret", &iv[..8], 32);
        let encrypted = cbc::Encryptor::<aes::Aes256>::new_from_slices(&key, &iv)
            .unwrap()
            .encrypt_padded_vec_mut::<Pkcs7>(&plain);
        let iv_hex: String = iv.iter().map(|b| format!("{b:02X}")).collect();
        let pem = format!(
            "-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-256-CBC,{iv_hex}\n\n{}\n-----END RSA PRIVATE KEY-----\n",
            base64::engine::general_purpose::STANDARD.encode(&encrypted)
        );
        let blocks = pem_blocks(&pem);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].headers.len(), 2);
        assert_eq!(decrypt_traditional(&blocks[0], Some("secret")).unwrap(), plain);
        assert_eq!(decrypt_traditional(&blocks[0], Some("wrong")).unwrap_err(), BAD_DECRYPT);
        assert!(decrypt_traditional(&blocks[0], None).unwrap_err().starts_with("Password was not"));
        let plain_pem = "-----BEGIN RSA PRIVATE KEY-----\nAAEC\n-----END RSA PRIVATE KEY-----\n";
        let blocks = pem_blocks(plain_pem);
        assert_eq!(decrypt_traditional(&blocks[0], None).unwrap(), vec![0, 1, 2]);
        assert!(decrypt_traditional(&blocks[0], Some("x")).is_err());
    }

    /// A self-signed-looking certificate of `public` (an RSAPublicKey).
    fn certificate(public: &[u8], serial: u8) -> Vec<u8> {
        use der::asn1::{BitString, UtcTime};
        use x509_cert::certificate::{TbsCertificate, Version};
        use x509_cert::serial_number::SerialNumber;
        use x509_cert::spki::SubjectPublicKeyInfoOwned;
        use x509_cert::time::{Time, Validity};
        let rsa = AlgorithmIdentifierOwned {
            oid: oid("1.2.840.113549.1.1.1"),
            parameters: Some(Any::from(der::asn1::Null)),
        };
        let signature_alg =
            AlgorithmIdentifierOwned { oid: oid("1.2.840.113549.1.1.11"), parameters: None };
        let time = |s| {
            Time::UtcTime(UtcTime::from_unix_duration(std::time::Duration::from_secs(s)).unwrap())
        };
        let tbs = TbsCertificate {
            version: Version::V3,
            serial_number: SerialNumber::new(&[serial]).unwrap(),
            signature: signature_alg.clone(),
            issuer: x509_cert::name::Name::default(),
            validity: Validity { not_before: time(1_000_000_000), not_after: time(2_000_000_000) },
            subject: x509_cert::name::Name::default(),
            subject_public_key_info: SubjectPublicKeyInfoOwned {
                algorithm: rsa,
                subject_public_key: BitString::from_bytes(public).unwrap(),
            },
            issuer_unique_id: None,
            subject_unique_id: None,
            extensions: None,
        };
        x509_cert::Certificate {
            tbs_certificate: tbs,
            signature_algorithm: signature_alg,
            signature: BitString::from_bytes(&[0; 8]).unwrap(),
        }
        .to_der()
        .unwrap()
    }

    #[test]
    fn pkcs12_without_password_matches_the_key_certificate() {
        use aws_lc_rs::encoding::AsDer as _;
        let generated =
            aws_lc_rs::rsa::KeyPair::generate(aws_lc_rs::rsa::KeySize::Rsa2048).unwrap();
        let pkcs8 = generated.as_der().unwrap();
        let rsa = RsaKeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let own = certificate(rsa.public_key().as_ref(), 1);
        let other = certificate(&[0x30, 0x03, 0x02, 0x01, 0x05], 2);
        let chain = vec![
            p12_keystore::Certificate::from_der(&other).unwrap(),
            p12_keystore::Certificate::from_der(&own).unwrap(),
        ];
        let mut store = p12_keystore::KeyStore::new();
        store.add_entry(
            "k",
            p12_keystore::KeyStoreEntry::PrivateKeyChain(p12_keystore::PrivateKeyChain::new(
                pkcs8.as_ref(),
                [1u8; 20],
                chain,
            )),
        );
        for (algorithm, password) in [
            (p12_keystore::EncryptionAlgorithm::PbeWithShaAnd3KeyTripleDesCbc, ""),
            (p12_keystore::EncryptionAlgorithm::PbeWithHmacSha256AndAes256, ""),
            (p12_keystore::EncryptionAlgorithm::PbeWithShaAnd40BitRc4Cbc, "pw"),
        ] {
            let data = store.writer(password).encryption_algorithm(algorithm).write().unwrap();
            let given = Some(password).filter(|p| !p.is_empty());
            let (_, certs) = load_pkcs12(&data, given).unwrap();
            assert_eq!(certs, vec![own.clone(), other.clone()]);
            if given.is_some() {
                assert_eq!(load_pkcs12(&data, Some("bad")).unwrap_err(), DESERIALIZE);
            } else {
                assert_eq!(load_pkcs12(&data, Some("bad")).unwrap_err(), DESERIALIZE);
                assert!(load_pkcs12(&data, Some("")).is_ok());
            }
        }
    }

    fn algorithm(oid_text: &str, params: &[u8]) -> AlgorithmIdentifierOwned {
        AlgorithmIdentifierOwned {
            oid: oid(oid_text),
            parameters: Some(Any::from_der(params).unwrap()),
        }
    }

    #[test]
    fn legacy_provider_switch() {
        assert!(legacy_from(None));
        assert!(legacy_from(Some(String::new())));
        assert!(legacy_from(Some("0".into())));
        assert!(!legacy_from(Some("1".into())));
        assert!(!legacy_from(Some("yes".into())));
    }

    #[test]
    fn pkcs12_rc4_schemes() {
        let params =
            Pkcs12PbeParams { salt: OctetString::new(vec![7u8; 8]).unwrap(), iterations: 2048 }
                .to_der()
                .unwrap();
        for (scheme, len) in [("1.2.840.113549.1.12.1.1", 16), ("1.2.840.113549.1.12.1.2", 5)] {
            let key = derive_key::<sha1::Sha1>(
                &Pass::Text("pw").bmp(),
                &[7u8; 8],
                Pkcs12KeyType::EncryptionKey,
                2048,
                len,
            );
            // RC4 is its own inverse.
            let plain = b"secret key bytes".to_vec();
            let mut encrypted = plain.clone();
            if len == 16 {
                rc4::Rc4::<rc4::consts::U16>::new_from_slice(&key)
                    .unwrap()
                    .apply_keystream(&mut encrypted);
            } else {
                rc4::Rc4::<rc4::consts::U5>::new_from_slice(&key)
                    .unwrap()
                    .apply_keystream(&mut encrypted);
            }
            assert_ne!(encrypted, plain);
            let alg = algorithm(scheme, &params);
            assert_eq!(pbe_decrypt(&alg, Pass::Text("pw"), &encrypted).unwrap(), plain);
            assert_ne!(pbe_decrypt(&alg, Pass::Text("no"), &encrypted).unwrap(), plain);
        }
        // RFC 6229 test vector of the cipher: key 0x0102030405.
        let mut zeros = [0u8; 8];
        rc4::Rc4::<rc4::consts::U5>::new_from_slice(&[1, 2, 3, 4, 5])
            .unwrap()
            .apply_keystream(&mut zeros);
        assert_eq!(zeros, [0xb2, 0x39, 0x63, 0x05, 0xf0, 0x3d, 0xc0, 0x27]);
    }

    #[test]
    fn pkcs12_pbmac1() {
        let salt = [3u8; 16];
        let kdf_params = pkcs5::pbes2::Pbkdf2Params {
            salt: &salt,
            iteration_count: 1000,
            key_length: Some(32),
            prf: pkcs5::pbes2::Pbkdf2Prf::HmacWithSha256,
        }
        .to_der()
        .unwrap();
        let kdf = algorithm("1.2.840.113549.1.5.12", &kdf_params);
        let hmac = AlgorithmIdentifierOwned { oid: oid("1.2.840.113549.2.11"), parameters: None };
        let params = vec![kdf, hmac].to_der().unwrap();
        let data = b"the authenticated safe";
        // The expected MAC from aws-lc: PBKDF2-HMAC-SHA256, then HMAC-SHA512.
        let mut key = [0u8; 32];
        aws_lc_rs::pbkdf2::derive(
            aws_lc_rs::pbkdf2::PBKDF2_HMAC_SHA256,
            std::num::NonZeroU32::new(1000).unwrap(),
            &salt,
            b"1234",
            &mut key,
        );
        let tag = aws_lc_rs::hmac::sign(
            &aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA512, &key),
            data,
        );
        let mac = pkcs12::mac_data::MacData {
            mac: pkcs12::digest_info::DigestInfo {
                algorithm: algorithm("1.2.840.113549.1.5.14", &params),
                digest: OctetString::new(tag.as_ref()).unwrap(),
            },
            // Not used by PBMAC1.
            mac_salt: OctetString::new(vec![0u8; 8]).unwrap(),
            iterations: 1,
        };
        assert!(verify_mac(&mac, Pass::Text("1234"), data));
        assert!(!verify_mac(&mac, Pass::Text("123"), data));
        assert!(!verify_mac(&mac, Pass::Text("1234"), b"other"));
        assert!(!verify_mac(&mac, Pass::Null, data));
    }

    #[test]
    fn pkcs12_passwords() {
        assert!(Pass::Null.bmp().is_empty());
        assert_eq!(Pass::Text("").bmp(), vec![0, 0]);
        assert_eq!(Pass::Text("a").bmp(), vec![0, 0x61, 0, 0]);
        assert_eq!(load_pkcs12(b"garbage", None).unwrap_err(), DESERIALIZE);
        assert_eq!(oid("1.2.840.113549.1.7.1").to_string(), "1.2.840.113549.1.7.1");
    }
}
