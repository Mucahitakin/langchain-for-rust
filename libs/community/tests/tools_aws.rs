//! The AWS Lambda and Step Functions tools against local mocks, checking
//! the request shape and that every request carries a well-formed
//! Signature Version 4 (the signer itself is tested in `langchain-http`).

#![cfg(any(feature = "aws-lambda", feature = "aws-sfn"))]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, SecretString, Tool};
use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use serde_json::{Value, json};
use wiremock::{MockServer, Request};

const SECRET: &str = "aws-secret-access-key-0123";
const SESSION: &str = "aws-session-token-4567";

#[allow(dead_code)]
fn signer(service: &str) -> SigV4Signer {
    let credentials = AwsCredentials::new("AKIDTEST", SecretString::new(SECRET))
        .with_session_token(SecretString::new(SESSION));
    SigV4Signer::new(credentials, "us-east-1", service).unwrap()
}

#[allow(dead_code)]
fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

/// Checks the Signature Version 4 headers of `request`.
#[allow(dead_code)]
fn check_signed(request: &Request, service: &str) {
    let text = |name: &str| request.headers.get(name).unwrap().to_str().unwrap().to_owned();
    let date = text("x-amz-date");
    assert_eq!(date.len(), 16, "{date}");
    let authorization = text("authorization");
    let prefix = format!(
        "AWS4-HMAC-SHA256 Credential=AKIDTEST/{}/us-east-1/{service}/aws4_request, SignedHeaders=",
        &date[..8]
    );
    assert!(authorization.starts_with(&prefix), "{authorization}");
    let (headers, signature) = authorization[prefix.len()..].split_once(", Signature=").unwrap();
    assert!(headers.split(';').any(|h| h == "x-amz-date"), "{headers}");
    assert!(headers.split(';').any(|h| h == "content-type"), "{headers}");
    assert_eq!(signature.len(), 64);
    assert!(signature.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    assert_eq!(text("x-amz-security-token"), SESSION);
}

/// Checks that an error is for the model and hides the secrets.
#[allow(dead_code)]
fn check_hidden(error: &Error, status: &str) {
    let shown = format!("{error} {error:?}");
    assert!(matches!(error, Error::Tool(_)) && shown.contains(status), "{shown}");
    assert!(!shown.contains(SECRET) && !shown.contains(SESSION), "{shown}");
}

#[cfg(feature = "aws-lambda")]
mod lambda {
    use langchain_community::tools::AwsLambdaInvoke;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn invokes_with_a_signed_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/2015-03-31/functions/report-fn/invocations"))
            .and(header("x-amz-invocation-type", "RequestResponse"))
            .and(header("content-type", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_string("{\"sent\":true}"))
            .expect(1)
            .mount(&server)
            .await;
        let tool =
            AwsLambdaInvoke::with_config("report-fn", signer("lambda"), config(&server)).unwrap();
        assert!(tool.requires_approval());
        assert_eq!(tool.definition().name, "aws-lambda");
        let text = tool.call(json!({"payload": {"week": 3}})).await.unwrap();
        assert_eq!(text, "{\"sent\":true}");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].body_json::<Value>().unwrap(), json!({"week": 3}));
        check_signed(&requests[0], "lambda");
        assert!(!format!("{tool:?}").contains(SECRET));
    }

    #[tokio::test]
    async fn reports_function_errors() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-amz-function-error", "Unhandled")
                    .set_body_string(r#"{"errorMessage":"boom","errorType":"Error"}"#),
            )
            .mount(&server)
            .await;
        let tool = AwsLambdaInvoke::with_config("f", signer("lambda"), config(&server)).unwrap();
        let error = tool.call(json!({"payload": null})).await.unwrap_err();
        assert!(
            matches!(&error, Error::Tool(m) if m.contains("Unhandled") && m.contains("boom")),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn encodes_arns_and_refuses_bad_names() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string("null"))
            .mount(&server)
            .await;
        let arn = "arn:aws:lambda:us-east-1:123456789012:function:f:live";
        let tool = AwsLambdaInvoke::with_config(arn, signer("lambda"), config(&server)).unwrap();
        tool.call(json!({})).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        assert_eq!(
            requests[0].url.path(),
            "/2015-03-31/functions/arn%3Aaws%3Alambda%3Aus-east-1%3A123456789012%3Afunction%3Af%3Alive/invocations"
        );
        for bad in ["../x", "a/b", "", "f?x=1", "f%2F"] {
            assert!(AwsLambdaInvoke::with_config(bad, signer("lambda"), config(&server)).is_err());
        }
    }

    #[tokio::test]
    async fn hides_secrets_and_never_retries() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "Type": "Service", "message": format!("leak {SECRET} {SESSION}")
            })))
            .expect(1)
            .mount(&server)
            .await;
        // A configuration that would retry a 500: invocations still run once.
        let mut retrying = config(&server);
        retrying.retry = RetryPolicy::default();
        let tool = AwsLambdaInvoke::with_config("f", signer("lambda"), retrying).unwrap();
        check_hidden(&tool.call(json!({"payload": 1})).await.unwrap_err(), "500");
    }
}

#[cfg(feature = "aws-sfn")]
mod sfn {
    use langchain_community::tools::{
        StepFunctionsClient, StepFunctionsDescribeExecution, StepFunctionsSendTaskSuccess,
        StepFunctionsStartExecution,
    };
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, ResponseTemplate};

    use super::*;

    const MACHINE: &str = "arn:aws:states:us-east-1:123456789012:stateMachine:orders";

    fn client(server: &MockServer) -> StepFunctionsClient {
        StepFunctionsClient::with_config(signer("states"), config(server)).unwrap()
    }

    fn target(action: &str) -> String {
        format!("AWSStepFunctions.{action}")
    }

    #[tokio::test]
    async fn starts_executions() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/"))
            .and(header("x-amz-target", target("StartExecution").as_str()))
            .and(header("content-type", "application/x-amz-json-1.0"))
            .and(body_json(json!({
                "stateMachineArn": MACHINE,
                "input": "{\"order\":7}",
                "name": "run-1",
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "executionArn": "arn:exec", "startDate": 1.7e9
            })))
            .expect(1)
            .mount(&server)
            .await;
        let tool = StepFunctionsStartExecution::new(&client(&server), MACHINE).unwrap();
        assert!(tool.requires_approval());
        let text = tool.call(json!({"input": {"order": 7}, "name": "run-1"})).await.unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["executionArn"], "arn:exec");
        check_signed(&server.received_requests().await.unwrap()[0], "states");
        let bad = tool.call(json!({"input": {}, "name": "bad name/../"})).await.unwrap_err();
        assert!(matches!(bad, Error::InvalidInput(_)));
        assert!(StepFunctionsStartExecution::new(&client(&server), "orders").is_err());
    }

    #[tokio::test]
    async fn describes_executions_and_sends_task_success() {
        let server = MockServer::start().await;
        Mock::given(header("x-amz-target", target("DescribeExecution").as_str()))
            .and(body_json(json!({"executionArn": "arn:aws:states:us-east-1:1:execution:o:r"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status": "SUCCEEDED", "output": "{\"ok\":true}"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(header("x-amz-target", target("SendTaskSuccess").as_str()))
            .and(body_json(json!({"taskToken": "tok-1", "output": "{\"approved\":true}"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server);
        let describe = StepFunctionsDescribeExecution::new(&client);
        assert!(!describe.requires_approval());
        let text = describe
            .call(json!({"execution_arn": "arn:aws:states:us-east-1:1:execution:o:r"}))
            .await
            .unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["status"], "SUCCEEDED");
        let success = StepFunctionsSendTaskSuccess::new(&client);
        assert!(success.requires_approval());
        let text = success
            .call(json!({"task_token": "tok-1", "output": {"approved": true}}))
            .await
            .unwrap();
        assert_eq!(text, "Task success sent.");
        for request in server.received_requests().await.unwrap() {
            check_signed(&request, "states");
        }
        assert!(describe.call(json!({"execution_arn": "a\r\nb"})).await.is_err());
    }

    #[tokio::test]
    async fn maps_errors_without_secrets() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "__type": "ExecutionDoesNotExist", "message": format!("no {SECRET}")
            })))
            .mount(&server)
            .await;
        let describe = StepFunctionsDescribeExecution::new(&client(&server));
        let error = describe.call(json!({"execution_arn": "arn:x"})).await.unwrap_err();
        check_hidden(&error, "400");
        assert!(!format!("{:?}", client(&server)).contains(SECRET));
    }
}
