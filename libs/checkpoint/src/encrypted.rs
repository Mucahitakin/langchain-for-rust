//! Encrypted serialization. Mirrors Python's
//! `langgraph.checkpoint.serde.encrypted`.
//!
//! [`EncryptedSerializer`] serializes with another [`Serializer`], encrypts
//! the bytes with a [`Cipher`] and adds the cipher's name to the type:
//! `"msgpack+aes"`. Types without `+` are read as written by the inner
//! serializer, so data saved before encryption stays readable.
//!
//! [`EncryptedSerializer::from_pycryptodome_aes`] is Python's AES cipher in
//! EAX mode, with the same layout: a 16-byte nonce, the 16-byte tag, then
//! the ciphertext. Data encrypted by Python with the same key decrypts here
//! and the other way round.

use std::sync::Arc;

use aes::cipher::{BlockCipherEncrypt, KeyInit};
use aes::{Aes128, Aes192, Aes256};
use langchain_core::{Error, Result};
use serde_json::Value;

use crate::serializer::{JsonPlusSerializer, Serializer};

/// Encrypts and decrypts bytes. Python `CipherProtocol`.
pub trait Cipher: Send + Sync {
    /// The cipher's name and the encrypted bytes.
    fn encrypt(&self, plaintext: &[u8]) -> Result<(String, Vec<u8>)>;

    /// Decrypts bytes encrypted by [`Cipher::encrypt`] under `name`.
    fn decrypt(&self, name: &str, ciphertext: &[u8]) -> Result<Vec<u8>>;
}

/// A [`Serializer`] that encrypts what another one writes. Python
/// `EncryptedSerializer`.
#[derive(Clone)]
pub struct EncryptedSerializer {
    cipher: Arc<dyn Cipher>,
    serde: Arc<dyn Serializer>,
}

impl std::fmt::Debug for EncryptedSerializer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncryptedSerializer").finish_non_exhaustive()
    }
}

impl EncryptedSerializer {
    /// Encrypts what `serde` writes with `cipher`. Python
    /// `EncryptedSerializer(cipher, serde)`.
    pub fn new(cipher: Arc<dyn Cipher>, serde: Arc<dyn Serializer>) -> Self {
        Self { cipher, serde }
    }

    /// AES in EAX mode around `serde` ([`JsonPlusSerializer`] by default),
    /// Python's `from_pycryptodome_aes(serde, key=key)`. Without a key, the
    /// key is the text of the `LANGGRAPH_AES_KEY` environment variable,
    /// which must be 16, 24 or 32 bytes long. A given key of another length
    /// fails as AES fails in Python.
    pub fn from_pycryptodome_aes(
        serde: Option<Arc<dyn Serializer>>,
        key: Option<&[u8]>,
    ) -> Result<Self> {
        let key = match key {
            Some(key) => key.to_vec(),
            None => {
                let Ok(text) = std::env::var("LANGGRAPH_AES_KEY") else {
                    return Err(Error::Value(
                        "LANGGRAPH_AES_KEY environment variable is not set.".into(),
                    ));
                };
                let key = text.into_bytes();
                if ![16, 24, 32].contains(&key.len()) {
                    return Err(Error::Value(
                        "LANGGRAPH_AES_KEY must be 16, 24, or 32 bytes long.".into(),
                    ));
                }
                key
            }
        };
        let cipher = AesEaxCipher::new(&key)?;
        let serde = serde.unwrap_or_else(|| Arc::new(JsonPlusSerializer));
        Ok(Self::new(Arc::new(cipher), serde))
    }
}

impl Serializer for EncryptedSerializer {
    fn dumps_typed(&self, value: &Value) -> Result<(String, Vec<u8>)> {
        let (kind, data) = self.serde.dumps_typed(value)?;
        let (name, ciphertext) = self.cipher.encrypt(&data)?;
        Ok((format!("{kind}+{name}"), ciphertext))
    }

    fn loads_typed(&self, encoding: &str, data: &[u8]) -> Result<Value> {
        let Some((kind, name)) = encoding.split_once('+') else {
            return self.serde.loads_typed(encoding, data);
        };
        let plaintext = self.cipher.decrypt(name, data)?;
        self.serde.loads_typed(kind, &plaintext)
    }
}

/// AES in EAX mode with a random 16-byte nonce and a 16-byte tag, stored as
/// `nonce + tag + ciphertext`. The cipher of Python's
/// `from_pycryptodome_aes`, named `"aes"`.
#[derive(Clone)]
pub struct AesEaxCipher {
    key: AesKey,
}

impl std::fmt::Debug for AesEaxCipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AesEaxCipher").finish_non_exhaustive()
    }
}

#[derive(Clone)]
enum AesKey {
    A128(Aes128),
    A192(Aes192),
    A256(Aes256),
}

type Block = [u8; 16];

impl AesKey {
    fn encrypt(&self, block: &mut Block) {
        let mut array = aes::Block::from(*block);
        match self {
            Self::A128(cipher) => cipher.encrypt_block(&mut array),
            Self::A192(cipher) => cipher.encrypt_block(&mut array),
            Self::A256(cipher) => cipher.encrypt_block(&mut array),
        }
        block.copy_from_slice(&array);
    }
}

impl AesEaxCipher {
    /// A cipher with a key of 16, 24 or 32 bytes.
    pub fn new(key: &[u8]) -> Result<Self> {
        let invalid = |_| Error::Value(format!("Incorrect AES key length ({} bytes)", key.len()));
        let key = match key.len() {
            16 => AesKey::A128(Aes128::new_from_slice(key).map_err(invalid)?),
            24 => AesKey::A192(Aes192::new_from_slice(key).map_err(invalid)?),
            32 => AesKey::A256(Aes256::new_from_slice(key).map_err(invalid)?),
            n => return Err(Error::Value(format!("Incorrect AES key length ({n} bytes)"))),
        };
        Ok(Self { key })
    }

    /// EAX encryption: the ciphertext and the tag.
    fn seal(&self, nonce: &[u8], header: &[u8], plaintext: &[u8]) -> (Vec<u8>, Block) {
        let n = self.omac(0, nonce);
        let h = self.omac(1, header);
        let mut data = plaintext.to_vec();
        self.ctr(n, &mut data);
        let c = self.omac(2, &data);
        (data, xor3(&n, &h, &c))
    }

    /// EAX decryption, checking the tag. Python's `MAC check failed`.
    fn open(&self, nonce: &[u8], header: &[u8], ciphertext: &[u8], tag: &[u8]) -> Result<Vec<u8>> {
        let n = self.omac(0, nonce);
        let h = self.omac(1, header);
        let c = self.omac(2, ciphertext);
        let expected = xor3(&n, &h, &c);
        // Compared in constant time.
        let diff = expected.iter().zip(tag).fold(0u8, |acc, (a, b)| acc | (a ^ b));
        if tag.len() != 16 || diff != 0 {
            return Err(Error::Value("MAC check failed".into()));
        }
        let mut data = ciphertext.to_vec();
        self.ctr(n, &mut data);
        Ok(data)
    }

    /// CTR mode with a 128-bit big-endian counter starting at `start`.
    fn ctr(&self, start: Block, data: &mut [u8]) {
        let mut counter = u128::from_be_bytes(start);
        for chunk in data.chunks_mut(16) {
            let mut stream = counter.to_be_bytes();
            self.key.encrypt(&mut stream);
            for (byte, key) in chunk.iter_mut().zip(stream) {
                *byte ^= key;
            }
            counter = counter.wrapping_add(1);
        }
    }

    /// EAX's OMAC with tweak `t`: CMAC of `[0; 15] + [t] + data`.
    fn omac(&self, t: u8, data: &[u8]) -> Block {
        let mut message = Vec::with_capacity(16 + data.len());
        message.extend_from_slice(&[0; 15]);
        message.push(t);
        message.extend_from_slice(data);
        self.cmac(&message)
    }

    fn cmac(&self, message: &[u8]) -> Block {
        let mut l = [0u8; 16];
        self.key.encrypt(&mut l);
        let k1 = double(&l);
        let k2 = double(&k1);
        let blocks = message.len().div_ceil(16).max(1);
        let mut state = [0u8; 16];
        for index in 0..blocks {
            let start = index * 16;
            let end = (start + 16).min(message.len());
            let mut block = [0u8; 16];
            block[..end - start].copy_from_slice(&message[start..end]);
            if index + 1 == blocks {
                if end - start == 16 {
                    xor_into(&mut block, &k1);
                } else {
                    block[end - start] = 0x80;
                    xor_into(&mut block, &k2);
                }
            }
            xor_into(&mut state, &block);
            self.key.encrypt(&mut state);
        }
        state
    }
}

fn double(block: &Block) -> Block {
    let value = u128::from_be_bytes(*block);
    let mut doubled = value << 1;
    if value >> 127 == 1 {
        doubled ^= 0x87;
    }
    doubled.to_be_bytes()
}

fn xor_into(target: &mut Block, other: &Block) {
    for (a, b) in target.iter_mut().zip(other) {
        *a ^= b;
    }
}

fn xor3(a: &Block, b: &Block, c: &Block) -> Block {
    let mut out = *a;
    xor_into(&mut out, b);
    xor_into(&mut out, c);
    out
}

impl Cipher for AesEaxCipher {
    fn encrypt(&self, plaintext: &[u8]) -> Result<(String, Vec<u8>)> {
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce)
            .map_err(|e| Error::Value(format!("no random bytes for the nonce: {e}")))?;
        let (ciphertext, tag) = self.seal(&nonce, &[], plaintext);
        let mut out = Vec::with_capacity(32 + ciphertext.len());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&tag);
        out.extend_from_slice(&ciphertext);
        Ok(("aes".into(), out))
    }

    fn decrypt(&self, name: &str, ciphertext: &[u8]) -> Result<Vec<u8>> {
        if name != "aes" {
            return Err(Error::Value(format!("Unsupported cipher: {name}")));
        }
        let nonce = ciphertext.get(..16).unwrap_or_default();
        let tag = ciphertext.get(16..32).unwrap_or_default();
        let data = ciphertext.get(32..).unwrap_or_default();
        self.open(nonce, &[], data, tag)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn eax_matches_the_paper_vectors() {
        // pycryptodome's `test_EAX.py`, from the EAX paper:
        // (header, plaintext, ciphertext, tag, key, nonce).
        let vectors = [
            (
                "6bfb914fd07eae6b",
                "",
                "",
                "e037830e8389f27b025a2d6527e79d01",
                "233952dee4d5ed5f9b9c6d6ff80ff478",
                "62EC67F9C3A4A407FCB2A8C49031A8B3",
            ),
            (
                "fa3bfd4806eb53fa",
                "f7fb",
                "19dd",
                "5c4c9331049d0bdab0277408f67967e5",
                "91945d3f4dcbee0bf45ef52255f095a4",
                "BECAF043B0A23D843194BA972C66DEBD",
            ),
            (
                "234a3463c1264ac6",
                "1a47cb4933",
                "d851d5bae0",
                "3a59f238a23e39199dc9266626c40f80",
                "01f74ad64077f2e704c0f60ada3dd523",
                "70C3DB4F0D26368400A10ED05D2BFF5E",
            ),
        ];
        for (header, plaintext, ciphertext, tag, key, nonce) in vectors {
            let cipher = AesEaxCipher::new(&hex(key)).unwrap();
            let (sealed, mac) = cipher.seal(&hex(nonce), &hex(header), &hex(plaintext));
            assert_eq!(sealed, hex(ciphertext));
            assert_eq!(mac.to_vec(), hex(tag));
            let opened =
                cipher.open(&hex(nonce), &hex(header), &hex(ciphertext), &hex(tag)).unwrap();
            assert_eq!(opened, hex(plaintext));
        }
    }

    #[test]
    fn values_round_trip_and_plain_types_still_read() {
        let serde =
            EncryptedSerializer::from_pycryptodome_aes(None, Some(b"1234567890abcdef")).unwrap();
        let value = json!({"a": [1, "x"], "b": null});
        let (kind, data) = serde.dumps_typed(&value).unwrap();
        assert_eq!(kind, "msgpack+aes");
        assert_eq!(data.len(), 32 + crate::serializer::to_msgpack(&value).unwrap().len());
        assert_eq!(serde.loads_typed(&kind, &data).unwrap(), value);
        let (kind, data) = serde.dumps_typed(&Value::Null).unwrap();
        assert_eq!((kind.as_str(), data.len()), ("null+aes", 32));
        assert_eq!(serde.loads_typed(&kind, &data).unwrap(), Value::Null);
        // Unencrypted data written before.
        let (kind, data) = JsonPlusSerializer.dumps_typed(&value).unwrap();
        assert_eq!(serde.loads_typed(&kind, &data).unwrap(), value);
        // A wrong key or changed bytes fail the check.
        let (kind, mut data) = serde.dumps_typed(&value).unwrap();
        let other =
            EncryptedSerializer::from_pycryptodome_aes(None, Some(b"fedcba0987654321")).unwrap();
        assert_eq!(other.loads_typed(&kind, &data).unwrap_err().to_string(), "MAC check failed");
        if let Some(last) = data.last_mut() {
            *last ^= 1;
        }
        assert!(serde.loads_typed(&kind, &data).is_err());
        assert!(serde.loads_typed("msgpack+rot13", &data).is_err());
        assert!(AesEaxCipher::new(b"short").is_err());
    }

    #[test]
    fn decrypts_python_layout() {
        // `nonce + tag + ciphertext` for EAX with no header, as pycryptodome's
        // `encrypt_and_digest` gives them: built here from the paper's first
        // key and nonce, with what `seal` makes for "hello".
        let key = hex("233952dee4d5ed5f9b9c6d6ff80ff478");
        let cipher = AesEaxCipher::new(&key).unwrap();
        let nonce = hex("62EC67F9C3A4A407FCB2A8C49031A8B3");
        let (ciphertext, tag) = cipher.seal(&nonce, &[], b"hello");
        let mut stored = nonce.clone();
        stored.extend_from_slice(&tag);
        stored.extend_from_slice(&ciphertext);
        assert_eq!(cipher.decrypt("aes", &stored).unwrap(), b"hello");
    }
}
