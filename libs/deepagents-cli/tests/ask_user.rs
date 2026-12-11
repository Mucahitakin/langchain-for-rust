//! Tests of the `ask_user` tool: Python's pydantic validation texts, the
//! answer parsing and the authorization receipt.
#![allow(clippy::unwrap_used)]

use deepagents_cli::ask_user::{
    ASK_USER_AUTHORIZATION_METADATA_KEY, decode_multi_select_answer, encode_multi_select_answer,
    format_ask_user_transcript, parse_answers, validate_questions,
};
use langchain_core::Error;
use serde_json::{Value, json};

/// Generated with pydantic 2.14 from Python's `_ask_user_types.py`.
const PYDANTIC_CASES: &str = r#"[
 {
  "args": {},
  "error": "1 validation error for _ask_user\nquestions\n  Field required [type=missing, input_value={}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/missing"
 },
 {
  "args": {
   "questions": []
  },
  "error": "1 validation error for _ask_user\nquestions\n  Value error, ask_user requires at least one question [type=value_error, input_value=[], input_type=list]\n    For further information visit https://errors.pydantic.dev/2.14/v/value_error"
 },
 {
  "args": {
   "questions": "x"
  },
  "error": "1 validation error for _ask_user\nquestions\n  Input should be a valid list [type=list_type, input_value='x', input_type=str]\n    For further information visit https://errors.pydantic.dev/2.14/v/list_type"
 },
 {
  "args": {
   "questions": [
    1
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0\n  Input should be a valid dictionary [type=dict_type, input_value=1, input_type=int]\n    For further information visit https://errors.pydantic.dev/2.14/v/dict_type"
 },
 {
  "args": {
   "questions": [
    {
     "question": "  ",
     "type": "text"
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0.question\n  Value error, question text must not be blank [type=value_error, input_value='  ', input_type=str]\n    For further information visit https://errors.pydantic.dev/2.14/v/value_error"
 },
 {
  "args": {
   "questions": [
    {
     "question": "Q",
     "type": "bad"
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0.type\n  Input should be 'text', 'multiple_choice' or 'multi_select' [type=literal_error, input_value='bad', input_type=str]\n    For further information visit https://errors.pydantic.dev/2.14/v/literal_error"
 },
 {
  "args": {
   "questions": [
    {
     "question": "Q",
     "type": "multiple_choice"
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0\n  Value error, multiple_choice question 'Q' requires a non-empty 'choices' list [type=value_error, input_value={'question': 'Q', 'type': 'multiple_choice'}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/value_error"
 },
 {
  "args": {
   "questions": [
    {
     "question": "Q",
     "type": "text",
     "choices": [
      {
       "value": "a"
      }
     ]
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0\n  Value error, text question 'Q' must not define 'choices' [type=value_error, input_value={'question': 'Q', 'type':...ices': [{'value': 'a'}]}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/value_error"
 },
 {
  "args": {
   "questions": [
    {
     "question": "Q",
     "type": "multi_select",
     "choices": [
      {
       "value": " "
      }
     ]
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0.choices.0\n  Value error, choice has a blank 'value': {'value': ' '} [type=value_error, input_value={'value': ' '}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/value_error"
 },
 {
  "args": {
   "questions": [
    {
     "question": "Q",
     "type": "text",
     "required": "false"
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0.required\n  Input should be a valid boolean [type=bool_type, input_value='false', input_type=str]\n    For further information visit https://errors.pydantic.dev/2.14/v/bool_type"
 },
 {
  "args": {
   "questions": [
    {
     "type": "text"
    },
    {
     "question": 3,
     "type": "text",
     "choices": "x"
    }
   ]
  },
  "error": "3 validation errors for _ask_user\nquestions.0.question\n  Field required [type=missing, input_value={'type': 'text'}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/missing\nquestions.1.question\n  Input should be a valid string [type=string_type, input_value=3, input_type=int]\n    For further information visit https://errors.pydantic.dev/2.14/v/string_type\nquestions.1.choices\n  Input should be a valid list [type=list_type, input_value='x', input_type=str]\n    For further information visit https://errors.pydantic.dev/2.14/v/list_type"
 },
 {
  "args": {
   "questions": [
    {
     "question": "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ",
     "type": "multiple_choice",
     "choices": [
      {}
     ]
    }
   ]
  },
  "error": "1 validation error for _ask_user\nquestions.0.choices.0.value\n  Field required [type=missing, input_value={}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/missing"
 }
]"#;

#[test]
fn validation_errors_match_pydantic() {
    let cases: Vec<Value> = serde_json::from_str(PYDANTIC_CASES).unwrap();
    for case in cases {
        let Err(Error::InvalidInput(message)) = validate_questions(&case["args"]) else {
            panic!("accepted {}", case["args"]);
        };
        let expected =
            format!("arguments do not match the schema: {}", case["error"].as_str().unwrap());
        assert_eq!(message, expected, "for {}", case["args"]);
    }
}

#[test]
fn valid_questions_pass() {
    let args = json!({"questions": [
        {"question": "Name?", "type": "text"},
        {"question": "Pick", "type": "multiple_choice", "choices": [{"value": "a"}, {"value": "b"}]},
    ]});
    assert_eq!(validate_questions(&args).unwrap().len(), 2);
}

fn questions() -> Vec<Value> {
    vec![json!({"question": "A?", "type": "text"}), json!({"question": "B?", "type": "text"})]
}

#[test]
fn answered_with_trusted_ids_carries_a_receipt() {
    let out = parse_answers(
        &json!({"status": "answered", "answers": ["x", "y"]}),
        &questions(),
        "call-1",
        Some("thread"),
        Some("turn"),
    );
    assert!(!out.is_error);
    assert_eq!(out.content, "Q: A?\nA: x\n\nQ: B?\nA: y");
    assert_eq!(
        out.additional_kwargs[ASK_USER_AUTHORIZATION_METADATA_KEY],
        json!({"version": 1, "thread_id": "thread", "turn_id": "turn",
               "tool_call_id": "call-1", "answers": ["x", "y"]})
    );
}

#[test]
fn receipts_need_trusted_ids_and_string_answers() {
    let out =
        parse_answers(&json!({"answers": ["x", "y"]}), &questions(), "c", Some("thread"), None);
    assert!(out.additional_kwargs.is_empty());
    let out = parse_answers(
        &json!({"answers": ["x", 3]}),
        &questions(),
        "c",
        Some("thread"),
        Some("turn"),
    );
    assert!(out.additional_kwargs.is_empty());
    assert_eq!(out.content, "Q: A?\nA: x\n\nQ: B?\nA: 3");
}

#[test]
fn failures_become_error_answers() {
    let qs = questions();
    let out = parse_answers(&json!("nope"), &qs, "c", None, None);
    assert!(out.is_error);
    assert_eq!(
        out.content,
        "Q: A?\nA: (error: invalid ask_user response payload)\n\n\
         Q: B?\nA: (error: invalid ask_user response payload)"
    );
    let out = parse_answers(&json!({"answers": ["x"]}), &qs, "c", None, None);
    assert!(out.content.contains("(error: ask_user answer count mismatch (expected 2, got 1))"));
    let out = parse_answers(&json!({"status": "error", "error": "boom"}), &qs, "c", None, None);
    assert!(out.is_error);
    assert!(out.content.contains("A: (error: boom)"));
    let out = parse_answers(&json!({"status": "weird", "answers": []}), &qs, "c", None, None);
    assert!(out.content.contains("(error: invalid ask_user response status)"));
    let out = parse_answers(&json!({}), &qs, "c", None, None);
    assert!(out.content.contains("(error: missing ask_user answers payload)"));
}

#[test]
fn cancelled_is_not_an_error() {
    let out =
        parse_answers(&json!({"status": "cancelled"}), &questions(), "c", Some("t"), Some("u"));
    assert!(!out.is_error);
    assert!(out.additional_kwargs.is_empty());
    assert_eq!(out.content, "Q: A?\nA: (cancelled)\n\nQ: B?\nA: (cancelled)");
}

#[test]
fn multi_select_answers_round_trip() {
    let encoded = encode_multi_select_answer(&["ä".into(), "b".into()]);
    assert_eq!(encoded, "[\"ä\", \"b\"]");
    assert_eq!(decode_multi_select_answer(&encoded).unwrap(), vec!["ä", "b"]);
    assert_eq!(decode_multi_select_answer("[1]"), None);
    assert_eq!(
        format_ask_user_transcript(&[json!({"question": "Q"})], &[]),
        "Q: Q\nA: (no answer)"
    );
}
