//! Credential wrapper that cannot be printed by accident.

use std::fmt;

use zeroize::Zeroizing;

use crate::{Error, Result};

/// A secret whose `Debug` output is redacted and whose memory is wiped on drop.
///
/// It deliberately implements neither `Display` nor `Serialize`.
#[derive(Clone)]
pub struct SecretString(Zeroizing<String>);

impl SecretString {
    /// Wraps a secret value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(Zeroizing::new(value.into()))
    }

    /// Reads a secret from an environment variable; unset or blank is an error.
    pub fn from_env(name: &str) -> Result<Self> {
        match std::env::var(name) {
            Ok(value) if !value.trim().is_empty() => Ok(Self::new(value)),
            _ => Err(Error::Config(format!("environment variable {name} is not set"))),
        }
    }

    /// Returns the secret. Call this only where the value is actually sent.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

impl From<String> for SecretString {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<&str> for SecretString {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_never_shows_the_value() {
        assert!(!format!("{:?}", SecretString::new("sk-very-secret")).contains("very"));
    }
}
