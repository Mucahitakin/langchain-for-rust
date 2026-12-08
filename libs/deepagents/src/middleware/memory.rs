//! Notes that are always in the prompt.

use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::{AiMessage, Result};

use crate::VirtualPath;
use crate::backends::{Backend, Run};

const MAX_BYTES: usize = 50_000;

/// Puts files such as `AGENTS.md` into the system prompt.
///
/// If the agent may write them, text it read somewhere can end up in the prompt
/// of later conversations. Deny or ask for writes unless you want that.
#[derive(Clone)]
pub struct Memory {
    backend: Arc<dyn Backend>,
    files: Vec<VirtualPath>,
}

impl Memory {
    /// Creates the middleware. Files that do not exist are skipped.
    pub fn new<'a>(
        backend: Arc<dyn Backend>,
        files: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self> {
        let files = files.into_iter().map(VirtualPath::parse).collect::<Result<_>>()?;
        Ok(Self { backend, files })
    }
}

#[async_trait]
impl Middleware for Memory {
    fn name(&self) -> String {
        "MemoryMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_before_agent()
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        for path in &self.files {
            let run = Run { state: &request.state, context: &request.context };
            if let Some(mut text) = self.backend.read(path, run).await? {
                text.truncate(text.floor_char_boundary(MAX_BYTES));
                request.system.push(format!("Notes from {path}:\n\n{}", text.trim()));
            }
        }
        next.run(request).await
    }
}
