//! Refusal handling shared by structured output parsers. Python's
//! `langchain_core.output_parsers._refusal`.

use serde_json::Value;

use crate::messages::{AiMessage, ContentBlock};
use crate::utils::python::truthy;
use crate::{Error, Result};

/// Fails with [`Error::ModelRefusal`] if the model refused instead of
/// answering, Python's `raise_if_refused`: when the reply's standard content
/// holds a refusal block. A reply has one when its content holds a
/// [`ContentBlock::Refusal`], or it carries OpenAI's
/// `refusal` (in `additional_kwargs`) or Anthropic's `refusal` stop reason
/// (in `response_metadata`, with the explanation and category of its
/// `stop_details`). The error's message is built as
/// [`Error::from_refusal`] builds it.
pub fn raise_if_refused(message: &AiMessage) -> Result<()> {
    for block in &message.content {
        if let ContentBlock::Refusal(refusal) = block {
            let category = refusal.extras.get("category").and_then(Value::as_str);
            return Err(Error::from_refusal(Some(&refusal.refusal), category, message.clone()));
        }
    }
    if let Some(refusal) = message.additional_kwargs.get("refusal").filter(|v| truthy(v)) {
        let text = refusal.as_str();
        return Err(Error::from_refusal(text, None, message.clone()));
    }
    if message.response_metadata.get("stop_reason").and_then(Value::as_str) == Some("refusal") {
        let details = message.response_metadata.get("stop_details").and_then(Value::as_object);
        let field = |name: &str| details.and_then(|d| d.get(name)).and_then(Value::as_str);
        return Err(Error::from_refusal(field("explanation"), field("category"), message.clone()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn finds_openai_and_anthropic_refusals() {
        assert!(raise_if_refused(&AiMessage::new("hi")).is_ok());
        let mut openai = AiMessage::default();
        openai.additional_kwargs.insert("refusal".into(), json!("I can't help with that."));
        let error = raise_if_refused(&openai).err().map(|e| e.to_string());
        assert_eq!(
            error.as_deref(),
            Some("Model refused to produce the requested output: I can't help with that.")
        );
        let mut anthropic = AiMessage::default();
        anthropic.response_metadata.insert("stop_reason".into(), json!("refusal"));
        anthropic.response_metadata.insert(
            "stop_details".into(),
            json!({"category": "cyber", "explanation": "Not allowed."}),
        );
        let error = raise_if_refused(&anthropic).err().map(|e| e.to_string());
        assert_eq!(
            error.as_deref(),
            Some("Model refused to produce the requested output (category='cyber'): Not allowed.")
        );
        let mut block = AiMessage::default();
        let mut refusal = crate::messages::RefusalContent::new("No.");
        refusal.extras.insert("category".into(), json!("bio"));
        block.content.push(ContentBlock::Refusal(refusal));
        assert_eq!(
            raise_if_refused(&block).err().map(|e| e.to_string()).as_deref(),
            Some("Model refused to produce the requested output (category='bio'): No.")
        );
        let mut empty = AiMessage::default();
        empty.additional_kwargs.insert("refusal".into(), json!(""));
        assert!(raise_if_refused(&empty).is_ok());
        let mut bare = AiMessage::default();
        bare.response_metadata.insert("stop_reason".into(), json!("refusal"));
        assert_eq!(
            raise_if_refused(&bare).err().map(|e| e.to_string()).as_deref(),
            Some("Model refused to produce the requested output")
        );
    }
}
