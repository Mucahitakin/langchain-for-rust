//! `copy_thread`, `delete_for_runs` and `prune` of the in-memory saver, with
//! Python's conformance checks.

#![allow(clippy::unwrap_used)]

use langgraph_checkpoint::*;

include!("common/saver_checks.rs");
include!("common/maintenance_checks.rs");

#[tokio::test]
async fn in_memory_saver_copies_deletes_and_prunes() {
    check_maintenance(&InMemorySaver::new(), "").await;
}

#[tokio::test]
async fn encrypted_values_round_trip_through_a_saver() {
    use std::sync::Arc;
    let serde =
        EncryptedSerializer::from_pycryptodome_aes(None, Some(b"0123456789abcdef0123456789abcdef"))
            .unwrap();
    let saver = InMemorySaver::new().with_serde(Arc::new(serde));
    check_saver(&saver, "").await;
    check_maintenance(&saver, "").await;
}
