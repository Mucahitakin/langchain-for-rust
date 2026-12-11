//! Connections shared by the history, the caches and the retrievers.

use langchain_core::{Result, SecretString};
use mongodb::Client;

use crate::store::convert_error;

/// A client for `uri`, and the secrets to remove from its errors.
pub(crate) async fn connect(uri: &SecretString) -> Result<(Client, Vec<SecretString>)> {
    let mut secrets = vec![SecretString::new(uri.expose().trim())];
    secrets.extend(uri_password(uri.expose()).map(SecretString::new));
    match Client::with_uri_str(uri.expose().trim()).await {
        Ok(client) => Ok((client, secrets)),
        Err(error) => Err(convert_error(error, &secrets)),
    }
}

fn uri_password(uri: &str) -> Option<String> {
    let rest = uri.trim().split_once("://")?.1;
    let authority = rest.split(['/', '?']).next()?;
    let userinfo = authority.rsplit_once('@')?.0;
    let password = userinfo.split_once(':')?.1;
    (!password.is_empty()).then(|| password.to_owned())
}
