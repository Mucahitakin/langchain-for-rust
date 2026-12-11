//! Frames of videos for `read_file`, Python's `deepagents.middleware._video`.
//!
//! Python decodes videos with PyAV, which wraps FFmpeg's C libraries, and
//! encodes frames with Pillow; both come with its optional `[video]` extra.
//! Here decoding is done by a [`VideoDecoder`]: by default
//! [`FfmpegDecoder`](super::FfmpegDecoder), which runs the `ffmpeg` and
//! `ffprobe` programs when they are installed, or one given with
//! [`FileTools::with_video_decoder`](super::FileTools::with_video_decoder).
//! Without one, `read_file` behaves as Python does without the extra: a
//! video is returned whole as a `video` block (`.mkv` as a `file` block).
//! With one, the sampling, the limits, and the messages are Python's.

use std::time::{Duration, Instant};

use base64::Engine;
use langchain::agents::{AgentUpdate, ToolOutput};
use langchain::{ContentBlock, Message};
use serde_json::{Value, json};

use super::add_notification_metadata;

/// Python's `MAX_VIDEO_SAMPLED_FRAMES`.
pub const MAX_VIDEO_SAMPLED_FRAMES: usize = 64;
/// Python's `MAX_VIDEO_EMITTED_BYTES`.
pub const MAX_VIDEO_EMITTED_BYTES: usize = 4 * 1024 * 1024;
/// Python's `MAX_VIDEO_DECODE_SECONDS`.
pub const MAX_VIDEO_DECODE_SECONDS: f64 = 10.0;
/// Python's `MAX_VIDEO_FRAME_SIDE`: frames with a longer side are refused.
pub const MAX_VIDEO_FRAME_SIDE: u32 = 4096;
/// Python's `MAX_VIDEO_OUTPUT_WIDTH`: wider frames are scaled down.
pub const MAX_VIDEO_OUTPUT_WIDTH: u32 = 1920;
/// Python's `MAX_VIDEO_OUTPUT_HEIGHT`: higher frames are scaled down.
pub const MAX_VIDEO_OUTPUT_HEIGHT: u32 = 1080;
/// Python's `_VIDEO_SAMPLING_RATE`, frames per second.
pub(crate) const VIDEO_SAMPLING_RATE: f64 = 0.5;
/// Python's `_READ_FILE_MEDIA_RESULT`.
pub(crate) const READ_FILE_MEDIA_RESULT: &str = "read_file_media_result";
/// Python's `_READ_FILE_MEDIA_SOURCE`.
const READ_FILE_MEDIA_SOURCE: &str = "read_file_media";

/// A decoded frame.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoFrame {
    /// Its time in seconds from the start of the stream, or `None` when the
    /// container gives none (such frames are skipped, as in Python).
    pub seconds: Option<f64>,
    /// Its width and height as decoded, if known: frames with a side longer
    /// than [`MAX_VIDEO_FRAME_SIDE`] are refused, as Python's `_encode_jpeg`
    /// does, and need no JPEG.
    pub size: Option<(u32, u32)>,
    /// The frame as JPEG, at most [`MAX_VIDEO_OUTPUT_WIDTH`] by
    /// [`MAX_VIDEO_OUTPUT_HEIGHT`] pixels, as Python's `_encode_jpeg` makes it.
    /// It may be empty for a frame at or after the end of the window, which
    /// is not shown.
    pub jpeg: Vec<u8>,
}

/// The part of a video `read_file` samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoWindow {
    /// Seconds into the video where sampling starts.
    pub offset_seconds: f64,
    /// Seconds of the video to sample.
    pub duration_seconds: f64,
    /// Frames per second to show.
    pub sampling_rate: f64,
}

/// Decodes videos, the part of Python's `extract_video_frames` done by PyAV
/// and Pillow.
pub trait VideoDecoder: Send + Sync {
    /// The frames of the first video stream in order, starting at or
    /// shortly before the window's offset. The sampling of Python is applied
    /// to them, so a decoder may leave out frames it would not pick, but
    /// should give the first frame at or after the end of the window, which
    /// ends the reading. The iterator is read only as far as needed. Errors
    /// are shown to the model.
    fn frames<'a>(
        &'a self,
        video: &'a [u8],
        window: VideoWindow,
    ) -> Result<Box<dyn Iterator<Item = Result<VideoFrame, String>> + 'a>, String>;
}

/// Python's `_format_timestamp`.
pub(crate) fn format_timestamp(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round_ties_even() as u64;
    let (hours, rest) = (total_ms / 3_600_000, total_ms % 3_600_000);
    let (minutes, rest) = (rest / 60_000, rest % 60_000);
    let (secs, ms) = (rest / 1000, rest % 1000);
    format!("{hours:02}:{minutes:02}:{secs:02}.{ms:03}")
}

/// Python's `_video_window_header`.
pub(crate) fn video_window_header(path: &str, offset: f64, duration: f64, rate: f64) -> String {
    if offset <= 0.0 {
        return format!("Reading first {}s of {path} at {rate} fps.", duration.trunc() as i64);
    }
    format!("Reading [{offset:.3}s, {:.3}s) of {path} at {rate} fps.", offset + duration)
}

/// Python's `extract_video_frames` with `_sample_frames_in_window`: text
/// and JPEG blocks of the frames in the window.
pub(crate) fn extract_video_frames(
    decoder: &dyn VideoDecoder,
    video: &[u8],
    offset_seconds: f64,
    duration_seconds: f64,
    sampling_rate: f64,
) -> Result<Vec<ContentBlock>, String> {
    if offset_seconds < 0.0 {
        return Err(format!("offset_seconds must be >= 0, got {offset_seconds:?}"));
    }
    if sampling_rate <= 0.0 {
        return Err(format!("sampling_rate must be > 0, got {sampling_rate:?}"));
    }
    if duration_seconds <= 0.0 {
        return Err(format!("duration_seconds must be > 0, got {duration_seconds:?}"));
    }
    let deadline = Instant::now() + Duration::from_secs_f64(MAX_VIDEO_DECODE_SECONDS);
    let window = VideoWindow { offset_seconds, duration_seconds, sampling_rate };
    let frames = decoder.frames(video, window)?;
    let interval = 1.0 / sampling_rate;
    let end = offset_seconds + duration_seconds;
    let mut next_emit = offset_seconds;
    let mut blocks = Vec::new();
    let (mut emitted_frames, mut emitted_bytes) = (0, 0);
    let mut last_emitted: Option<f64> = None;
    let mut truncated = false;
    for frame in frames {
        if Instant::now() > deadline {
            return Err(format!(
                "Video decoding exceeded the {MAX_VIDEO_DECODE_SECONDS:.1}s safety budget"
            ));
        }
        let frame = frame.map_err(|e| format!("Failed to decode video frames: {e}"))?;
        let Some(seconds) = frame.seconds else { continue };
        if seconds >= end {
            break;
        }
        if seconds + 1e-6 < next_emit {
            continue;
        }
        if emitted_frames >= MAX_VIDEO_SAMPLED_FRAMES {
            truncated = true;
            break;
        }
        if let Some((width, height)) = frame.size
            && width > 0
            && height > 0
            && (width > MAX_VIDEO_FRAME_SIDE || height > MAX_VIDEO_FRAME_SIDE)
        {
            return Err(format!(
                "Video frame dimensions {width}x{height} exceed the maximum \
                 {MAX_VIDEO_FRAME_SIDE}px side"
            ));
        }
        let image = base64::engine::general_purpose::STANDARD.encode(&frame.jpeg);
        let text = format!("Frame at t={}", format_timestamp(seconds));
        let size = text.len() + image.len();
        if emitted_bytes + size > MAX_VIDEO_EMITTED_BYTES {
            if emitted_frames == 0 {
                return Err(format!(
                    "Video frame output exceeded the {MAX_VIDEO_EMITTED_BYTES} byte safety \
                     budget before emitting a frame"
                ));
            }
            truncated = true;
            break;
        }
        blocks.push(ContentBlock::text(text));
        blocks.push(ContentBlock::image_base64("image/jpeg", image));
        emitted_frames += 1;
        emitted_bytes += size;
        last_emitted = Some(seconds);
        let index = ((seconds - offset_seconds) / interval).floor() + 1.0;
        next_emit = (next_emit + interval).max(offset_seconds + interval * index);
    }
    if truncated && let Some(last) = last_emitted {
        blocks.push(ContentBlock::text(format!(
            "Coverage truncated at t={}: the output or frame cap was reached before the full \
             window was decoded. Continue from offset={last:.3} to see the remaining frames.",
            format_timestamp(last)
        )));
    }
    if blocks.is_empty() {
        return Err(format!("No frames decoded for window [{offset_seconds:.3}s, {end:.3}s)"));
    }
    Ok(blocks)
}

/// Python's `_handle_video_read`: the tool's answer, and the frames in a
/// user message after it.
pub(crate) fn handle_video_read(
    decoder: &dyn VideoDecoder,
    content: &str,
    path: &str,
    call_id: &str,
    offset: i64,
    limit: i64,
) -> ToolOutput {
    if limit <= 0 {
        return ToolOutput::error(format!(
            "Error reading video {path}: limit must be > 0, got {limit}"
        ));
    }
    let rate = VIDEO_SAMPLING_RATE;
    let offset_seconds = (offset as f64).max(0.0);
    let duration_seconds = limit as f64;
    let header = video_window_header(path, offset_seconds, duration_seconds, rate);
    let error = |message: String| {
        ToolOutput::error(format!("Error reading video {path}: {message}\n{header}"))
    };
    let bytes = match base64::engine::general_purpose::STANDARD.decode(content) {
        Ok(bytes) => bytes,
        Err(e) => return error(format!("video bytes are not valid base64 ({e})")),
    };
    if bytes.len() as u64 > crate::backends::utils::MAX_VIDEO_INPUT_BYTES {
        return error(format!(
            "video payload exceeds maximum input size of {} bytes",
            crate::backends::utils::MAX_VIDEO_INPUT_BYTES
        ));
    }
    let mut blocks =
        match extract_video_frames(decoder, &bytes, offset_seconds, duration_seconds, rate) {
            Ok(blocks) => blocks,
            Err(message) => return error(message),
        };
    blocks.insert(0, ContentBlock::text(header.clone()));
    let frames = blocks.iter().filter(|block| matches!(block, ContentBlock::Image(_))).count();
    let label = if frames == 1 { "frame" } else { "frames" };
    let mut output = ToolOutput::from(format!(
        "Read video {path}: sampled {frames} {label}. The sampled frames are attached in the \
         following message."
    ));
    output.additional_kwargs.insert("read_file_path".into(), path.into());
    output.additional_kwargs.insert("read_file_frame_count".into(), frames.into());
    let mut media = Message::human_blocks(blocks);
    if let Message::Human { additional_kwargs, .. } = &mut media {
        additional_kwargs.insert(READ_FILE_MEDIA_RESULT.into(), Value::Bool(true));
        additional_kwargs.insert("read_file_path".into(), path.into());
        additional_kwargs.insert("read_file_tool_call_id".into(), call_id.into());
    }
    let media = add_notification_metadata(
        media,
        READ_FILE_MEDIA_SOURCE,
        Some(json!({ "path": path, "tool_call_id": call_id })),
    );
    let update = AgentUpdate { messages: vec![media], ..AgentUpdate::default() };
    output.with_update(update)
}

/// Python's `_is_read_file_media_result`.
pub(crate) fn is_read_file_media_result(message: &Message) -> bool {
    matches!(message, Message::Human { additional_kwargs, .. }
        if additional_kwargs.get(READ_FILE_MEDIA_RESULT) == Some(&Value::Bool(true)))
}

/// Python's `_move_media_results_after_tool_results`: frames of videos read
/// by tools follow all results of the tool calls they belong to.
pub(crate) fn move_media_results_after_tool_results(messages: Vec<Message>) -> Vec<Message> {
    let mut reordered = Vec::with_capacity(messages.len());
    let mut rest = messages.into_iter().peekable();
    while let Some(message) = rest.next() {
        let calls = matches!(&message, Message::Ai(reply) if reply.tool_calls().next().is_some());
        reordered.push(message);
        if !calls {
            continue;
        }
        let mut tools = Vec::new();
        let mut media = Vec::new();
        while let Some(next) = rest.peek() {
            if matches!(next, Message::Tool(_)) {
                tools.extend(rest.next());
            } else if is_read_file_media_result(next) {
                media.extend(rest.next());
            } else {
                break;
            }
        }
        reordered.extend(tools);
        reordered.extend(media);
    }
    reordered
}

/// Python's `_MULTIMODAL_BLOCK_TYPES`.
fn is_media(block: &ContentBlock) -> bool {
    matches!(
        block,
        ContentBlock::Image(_)
            | ContentBlock::Audio(_)
            | ContentBlock::Video(_)
            | ContentBlock::File(_)
    )
}

/// The notice of Python's `_without_media`.
const UNSUPPORTED_NOTICE: &str =
    "Unsupported content. The file may be invalid, too large, or of an unsupported mime-type.";

/// Python's `_replace_rejected_file_content`: media read since the last
/// model reply, replaced with a notice. `None` if there is none.
pub(crate) fn replace_rejected_file_content(messages: &[Message]) -> Option<Vec<Message>> {
    let last_reply = messages.iter().rposition(|message| matches!(message, Message::Ai(_)));
    let mut changed = false;
    let replaced = messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            if last_reply.is_some_and(|last| index <= last) {
                return message.clone();
            }
            match message {
                Message::Tool(result) if result.content_blocks.iter().any(is_media) => {
                    changed = true;
                    let mut result = result.clone();
                    let mut kept: Vec<ContentBlock> =
                        result.content_blocks.iter().filter(|b| !is_media(b)).cloned().collect();
                    if kept.is_empty() {
                        result.content_blocks = Vec::new();
                        result.content = UNSUPPORTED_NOTICE.into();
                    } else {
                        kept.push(ContentBlock::text(UNSUPPORTED_NOTICE));
                        result.content = langchain::messages::text_of(&kept);
                        result.content_blocks = kept;
                    }
                    Message::Tool(result)
                }
                Message::Human { content, .. }
                    if is_read_file_media_result(message) && content.iter().any(is_media) =>
                {
                    changed = true;
                    let mut message = message.clone();
                    if let Message::Human { content, .. } = &mut message {
                        *content = vec![ContentBlock::text(UNSUPPORTED_NOTICE)];
                    }
                    message
                }
                _ => message.clone(),
            }
        })
        .collect();
    changed.then_some(replaced)
}

#[cfg(test)]
mod tests {
    //! Python's `test_video.py`, with a decoder that gives frames at given
    //! times (the part PyAV and Pillow do is tested in `ffmpeg.rs`).

    #![allow(clippy::unwrap_used)]

    use super::*;

    /// Frames at these seconds, as Python's `_FakeFrame`s.
    struct Stub(Vec<Option<f64>>, (u32, u32));

    impl VideoDecoder for Stub {
        fn frames<'a>(
            &'a self,
            _: &'a [u8],
            _: VideoWindow,
        ) -> Result<Box<dyn Iterator<Item = Result<VideoFrame, String>> + 'a>, String> {
            Ok(Box::new(self.0.iter().map(|seconds| {
                Ok(VideoFrame { seconds: *seconds, size: Some(self.1), jpeg: b"jpeg".to_vec() })
            })))
        }
    }

    fn texts(blocks: &[ContentBlock]) -> Vec<String> {
        blocks
            .iter()
            .filter(|block| !matches!(block, ContentBlock::Image(_)))
            .map(|block| block.as_text().unwrap_or_default().to_owned())
            .collect()
    }

    fn sample(times: &[f64], offset: f64, duration: f64, rate: f64) -> Result<Vec<String>, String> {
        let stub = Stub(times.iter().map(|t| Some(*t)).collect(), (32, 32));
        extract_video_frames(&stub, b"", offset, duration, rate).map(|blocks| texts(&blocks))
    }

    #[test]
    fn the_window_is_checked() {
        assert_eq!(
            sample(&[0.0], -1.0, 1.0, 1.0).unwrap_err(),
            "offset_seconds must be >= 0, got -1.0"
        );
        assert_eq!(
            sample(&[0.0], 0.0, 0.0, 1.0).unwrap_err(),
            "duration_seconds must be > 0, got 0.0"
        );
        assert_eq!(
            sample(&[0.0], 0.0, 1.0, 0.0).unwrap_err(),
            "sampling_rate must be > 0, got 0.0"
        );
        assert_eq!(
            sample(&[0.0, 1.0], 10.0, 5.0, 0.5).unwrap_err(),
            "No frames decoded for window [10.000s, 15.000s)"
        );
    }

    #[test]
    fn frames_are_sampled_as_in_python() {
        // test_sample_frames_keeps_next_target_after_late_frame
        assert_eq!(
            sample(&[1.0, 2.0, 3.0], 0.4, 4.0, 1.0).unwrap(),
            ["Frame at t=00:00:01.000", "Frame at t=00:00:02.000", "Frame at t=00:00:03.000"]
        );
        // Five frames a second over three seconds, at 0.5 fps.
        let clip: Vec<f64> = (0..15).map(|i| f64::from(i) / 5.0).collect();
        assert_eq!(
            sample(&clip, 0.0, 30.0, 0.5).unwrap(),
            ["Frame at t=00:00:00.000", "Frame at t=00:00:02.000"]
        );
        assert_eq!(
            sample(&clip, 1.0, 1.5, 1.0).unwrap(),
            ["Frame at t=00:00:01.000", "Frame at t=00:00:02.000"]
        );
        // Frames without a time are skipped.
        let stub = Stub(vec![None, Some(0.0)], (32, 32));
        assert_eq!(texts(&extract_video_frames(&stub, b"", 0.0, 1.0, 1.0).unwrap()).len(), 1);
    }

    #[test]
    fn the_frame_cap_truncates_unless_the_window_ends() {
        let times: Vec<f64> = (0..=MAX_VIDEO_SAMPLED_FRAMES).map(|i| i as f64).collect();
        let found = sample(&times, 0.0, 999.0, 1.0).unwrap();
        assert_eq!(found.len(), MAX_VIDEO_SAMPLED_FRAMES + 1);
        assert_eq!(found[1], "Frame at t=00:00:01.000");
        assert!(
            found[MAX_VIDEO_SAMPLED_FRAMES].starts_with("Coverage truncated at t=00:01:03.000")
        );
        assert!(
            found[MAX_VIDEO_SAMPLED_FRAMES]
                .ends_with("Continue from offset=63.000 to see the remaining frames.")
        );
        // Exactly the cap over the whole window is not truncated.
        let found = sample(&times, 0.0, MAX_VIDEO_SAMPLED_FRAMES as f64, 1.0).unwrap();
        assert_eq!(found.len(), MAX_VIDEO_SAMPLED_FRAMES);
    }

    #[test]
    fn oversized_frames_and_output_are_refused() {
        let stub = Stub(vec![Some(0.0)], (4097, 10));
        assert_eq!(
            extract_video_frames(&stub, b"", 0.0, 1.0, 1.0).unwrap_err(),
            "Video frame dimensions 4097x10 exceed the maximum 4096px side"
        );
        struct Big;
        impl VideoDecoder for Big {
            fn frames<'a>(
                &'a self,
                _: &'a [u8],
                _: VideoWindow,
            ) -> Result<Box<dyn Iterator<Item = Result<VideoFrame, String>> + 'a>, String>
            {
                let jpeg = vec![0; MAX_VIDEO_EMITTED_BYTES];
                Ok(Box::new(std::iter::once(Ok(VideoFrame {
                    seconds: Some(0.0),
                    size: None,
                    jpeg,
                }))))
            }
        }
        let error = extract_video_frames(&Big, b"", 0.0, 1.0, 1.0).unwrap_err();
        assert!(error.contains("safety budget before emitting a frame"), "{error}");
    }
}
