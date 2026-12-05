//! The AssemblyAI and OpenAI transcription loaders against local mocks of
//! their APIs.

#![cfg(any(feature = "assemblyai", feature = "openai-whisper"))]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_core::utils::RetryPolicy;
#[allow(unused_imports)]
use langchain_core::{BaseLoader, Error, SecretString};
#[allow(unused_imports)]
use serde_json::json;
#[allow(unused_imports)]
use wiremock::matchers::{body_partial_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

#[cfg(feature = "assemblyai")]
mod assemblyai {
    use std::time::Duration;

    use langchain_community::document_loaders::{
        AudioSource, AudioSubtitleLoader, AudioTranscriptLoader, AudioTranscriptParagraphsLoader,
        AudioTranscriptSentencesLoader, SubtitleFormat,
    };

    use super::*;

    const KEY: &str = "aai-secret-key";
    const ID: &str = "tr_123abc";

    fn key() -> SecretString {
        SecretString::new(KEY)
    }

    fn transcript(status: &str) -> serde_json::Value {
        json!({"id": ID, "status": status, "text": "Hello world. Second.", "audio_url": "https://cdn.test/a",
            "language_code": "en_us", "audio_duration": 12, "confidence": 0.9})
    }

    /// Mocks a transcript that is queued, processing and then `last`.
    async fn mount_transcript(server: &MockServer, last: serde_json::Value) {
        Mock::given(method("POST"))
            .and(path("/v2/transcript"))
            .and(header("authorization", KEY))
            .respond_with(ResponseTemplate::new(200).set_body_json(transcript("queued")))
            .mount(server)
            .await;
        for status in ["queued", "processing"] {
            Mock::given(method("GET"))
                .and(path(format!("/v2/transcript/{ID}")))
                .respond_with(ResponseTemplate::new(200).set_body_json(transcript(status)))
                .up_to_n_times(1)
                .mount(server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path(format!("/v2/transcript/{ID}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(last))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn uploads_audio_and_waits_for_the_transcript() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v2/upload"))
            .and(header("authorization", KEY))
            .and(header("content-type", "application/octet-stream"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"upload_url": "https://cdn.test/up/1"})),
            )
            .expect(1)
            .mount(&server)
            .await;
        mount_transcript(&server, transcript("completed")).await;
        let loader = AudioTranscriptLoader::with_config(
            AudioSource::Bytes(b"RIFF....WAVE".to_vec()),
            config(&server),
            &key(),
        )
        .unwrap()
        .with_params(json!({"speaker_labels": true}))
        .unwrap()
        .with_poll_interval(Duration::from_millis(1));
        let documents = loader.load().await.unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].page_content, "Hello world. Second.");
        let metadata = &documents[0].metadata;
        assert_eq!(metadata["transcript_id"], ID);
        assert_eq!(metadata["language_code"], "en_us");
        assert_eq!(metadata["source"], "bytes");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].body, b"RIFF....WAVE");
        let created: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
        assert_eq!(created, json!({"audio_url": "https://cdn.test/up/1", "speaker_labels": true}));
        // Two checks before it was completed.
        assert_eq!(requests.len(), 2 + 3);
        assert!(!format!("{loader:?}").contains(KEY));
        assert!(!format!("{loader:?}").contains("RIFF"));
    }

    #[tokio::test]
    async fn loads_paragraphs_sentences_and_subtitles() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v2/transcript"))
            .and(body_partial_json(json!({"audio_url": "https://example.com/a.mp3"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(transcript("queued")))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v2/transcript/{ID}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(transcript("completed")))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v2/transcript/{ID}/paragraphs")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"paragraphs": [
                {"text": "Hello world.", "start": 0, "end": 900, "confidence": 0.9, "words": []},
                {"text": "Second.", "start": 1000, "end": 1500, "confidence": 0.8, "words": []}
            ]})))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v2/transcript/{ID}/sentences")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"sentences": [
                {"text": "Hello world.", "start": 0, "end": 900}
            ]})))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path(format!("/v2/transcript/{ID}/vtt")))
            .and(query_param("chars_per_caption", "32"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string("WEBVTT\n\n00:00.000 --> 00:00.900\nHello world.\n"),
            )
            .mount(&server)
            .await;
        let audio = AudioSource::Url("https://example.com/a.mp3".into());
        let paragraphs =
            AudioTranscriptParagraphsLoader::with_config(audio.clone(), config(&server), &key())
                .unwrap()
                .load()
                .await
                .unwrap();
        assert_eq!(paragraphs.len(), 2);
        assert_eq!(paragraphs[1].page_content, "Second.");
        assert_eq!(paragraphs[1].metadata["start"], 1000);
        assert_eq!(paragraphs[1].metadata["source"], "https://example.com/a.mp3");
        assert!(paragraphs[0].metadata.get("words").is_none());
        let sentences =
            AudioTranscriptSentencesLoader::with_config(audio.clone(), config(&server), &key())
                .unwrap()
                .load()
                .await
                .unwrap();
        assert_eq!(sentences.len(), 1);
        let subtitles = AudioSubtitleLoader::with_config(audio.clone(), config(&server), &key())
            .unwrap()
            .with_format(SubtitleFormat::Vtt)
            .with_chars_per_caption(32)
            .load()
            .await
            .unwrap();
        assert!(subtitles[0].page_content.starts_with("WEBVTT"));
        assert_eq!(subtitles[0].metadata["format"], "vtt");
        let first_only =
            AudioTranscriptParagraphsLoader::with_config(audio, config(&server), &key())
                .unwrap()
                .with_max_documents(1)
                .load()
                .await
                .unwrap();
        assert_eq!(first_only.len(), 1);
    }

    #[tokio::test]
    async fn reports_failed_and_slow_transcripts() {
        let server = MockServer::start().await;
        let failed =
            json!({"id": ID, "status": "error", "error": "Download error, unable to download"});
        mount_transcript(&server, failed).await;
        let audio = AudioSource::Url("https://example.com/a.mp3".into());
        let loader = AudioTranscriptLoader::with_config(audio.clone(), config(&server), &key())
            .unwrap()
            .with_poll_interval(Duration::from_millis(1));
        let error = loader.load().await.unwrap_err();
        assert!(
            matches!(&error, Error::Provider { message, .. } if message.contains("Download error")),
            "{error:?}"
        );

        let server = MockServer::start().await;
        mount_transcript(&server, transcript("processing")).await;
        let slow = AudioTranscriptLoader::with_config(audio.clone(), config(&server), &key())
            .unwrap()
            .with_poll_interval(Duration::from_millis(5))
            .with_timeout(Duration::from_millis(40));
        assert!(matches!(slow.load().await, Err(Error::Timeout(_))));
        let limited = slow.with_timeout(Duration::from_secs(60)).with_max_polls(2);
        assert!(matches!(limited.load().await, Err(Error::LimitExceeded(_))));
    }

    #[tokio::test]
    async fn refuses_bad_ids_large_uploads_and_hides_the_key() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v2/transcript"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"id": "../../v2/upload", "status": "queued"})),
            )
            .mount(&server)
            .await;
        let audio = AudioSource::Url("https://example.com/a.mp3".into());
        let loader = AudioTranscriptLoader::with_config(audio, config(&server), &key()).unwrap();
        assert!(matches!(loader.load().await, Err(Error::Parse(_))));

        let big = AudioTranscriptLoader::with_config(
            AudioSource::Bytes(vec![0; 100]),
            config(&server),
            &key(),
        )
        .unwrap()
        .with_max_upload_bytes(10);
        assert!(matches!(big.load().await, Err(Error::LimitExceeded(_))));
        assert!(
            AudioTranscriptLoader::with_config(
                AudioSource::Url("file:///etc/passwd".into()),
                config(&server),
                &key()
            )
            .is_err()
        );

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(401).set_body_string(format!("invalid key {KEY}")))
            .mount(&server)
            .await;
        let audio = AudioSource::Url("https://example.com/a.mp3".into());
        let loader = AudioTranscriptLoader::with_config(audio, config(&server), &key()).unwrap();
        let error = loader.load().await.unwrap_err();
        assert!(!error.to_string().contains(KEY) && !format!("{error:?}").contains(KEY), "{error}");
    }
}

#[cfg(feature = "openai-whisper")]
mod whisper {
    use langchain_community::document_loaders::OpenAIWhisperAudio;

    use super::*;

    const KEY: &str = "sk-whisper-secret";

    #[tokio::test]
    async fn uploads_the_file_as_multipart() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .and(header("authorization", format!("Bearer {KEY}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"text": "Hello there."})))
            .expect(1)
            .mount(&server)
            .await;
        let dir = std::env::temp_dir().join(format!("lc-whisper-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("talk.mp3");
        std::fs::write(&file, b"ID3\x00audio").unwrap();
        let loader =
            OpenAIWhisperAudio::with_config(&file, config(&server), &SecretString::new(KEY))
                .unwrap()
                .with_model("gpt-4o-transcribe")
                .with_language("en");
        let documents = loader.load().await.unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(documents[0].page_content, "Hello there.");
        assert_eq!(documents[0].metadata["source"], file.display().to_string());
        assert_eq!(documents[0].metadata["model"], "gpt-4o-transcribe");
        let request = &server.received_requests().await.unwrap()[0];
        let content_type = request.headers.get("content-type").unwrap().to_str().unwrap();
        assert!(content_type.starts_with("multipart/form-data; boundary="), "{content_type}");
        let body = String::from_utf8_lossy(&request.body);
        assert!(
            body.contains("name=\"file\"; filename=\"talk.mp3\"\r\ncontent-type: audio/mpeg\r\n\r\nID3\u{0}audio\r\n"),
            "{body}"
        );
        assert!(body.contains("name=\"model\"\r\n\r\ngpt-4o-transcribe\r\n"), "{body}");
        assert!(body.contains("name=\"language\"\r\n\r\nen\r\n"), "{body}");
        assert!(!format!("{loader:?}").contains(KEY));
    }

    #[tokio::test]
    async fn bounds_the_size_sanitizes_names_and_hides_the_key() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(401).set_body_string(format!("Incorrect API key {KEY}")),
            )
            .mount(&server)
            .await;
        let key = SecretString::new(KEY);
        let too_big = vec![0u8; 25 * 1024 * 1024 + 1];
        assert!(matches!(
            OpenAIWhisperAudio::from_bytes("a.mp3", too_big, config(&server), &key),
            Err(Error::LimitExceeded(_))
        ));
        let loader = OpenAIWhisperAudio::from_bytes(
            "evil\"\r\nx: y.mp3",
            b"abc".to_vec(),
            config(&server),
            &key,
        )
        .unwrap();
        let error = loader.load().await.unwrap_err();
        assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{error:?}");
        assert!(!error.to_string().contains(KEY) && !format!("{error:?}").contains(KEY));
        let body = server.received_requests().await.unwrap()[0].body.clone();
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains("filename=\"evil___x: y.mp3\""), "{body}");
        let missing =
            OpenAIWhisperAudio::with_config("/no/such/file.mp3", config(&server), &key).unwrap();
        assert!(matches!(missing.load().await, Err(Error::InvalidInput(_))));
    }
}
