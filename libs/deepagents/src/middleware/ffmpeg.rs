//! A [`VideoDecoder`] that runs the `ffmpeg` and `ffprobe` programs, in
//! place of Python's PyAV (FFmpeg's libraries) and Pillow.
//!
//! The frames Python's sampling would pick are chosen by FFmpeg's `select`
//! filter with the same rule, so that only they are decoded to pictures;
//! the sampling of [`extract_video_frames`](super::video) then sees the same
//! frames as Python's would.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::time::Duration;

use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use serde_json::Value;

use super::video::{
    MAX_VIDEO_DECODE_SECONDS, MAX_VIDEO_FRAME_SIDE, MAX_VIDEO_OUTPUT_HEIGHT,
    MAX_VIDEO_OUTPUT_WIDTH, MAX_VIDEO_SAMPLED_FRAMES, VideoDecoder, VideoFrame, VideoWindow,
};

/// Python's `_JPEG_QUALITY`.
const JPEG_QUALITY: u8 = 85;

/// Decodes videos with the `ffmpeg` and `ffprobe` programs.
#[derive(Debug, Clone)]
pub struct FfmpegDecoder {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
}

impl FfmpegDecoder {
    /// Uses these programs.
    pub fn new(ffmpeg: impl Into<PathBuf>, ffprobe: impl Into<PathBuf>) -> Self {
        Self { ffmpeg: ffmpeg.into(), ffprobe: ffprobe.into() }
    }

    /// `ffmpeg` and `ffprobe` from `PATH`, if both run; checked once, as
    /// Python's `video_dependencies_available` is.
    pub fn detect() -> Option<Self> {
        static FOUND: OnceLock<Option<FfmpegDecoder>> = OnceLock::new();
        FOUND
            .get_or_init(|| {
                let decoder = Self::new("ffmpeg", "ffprobe");
                let runs = |program: &Path| {
                    Command::new(program)
                        .arg("-version")
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .is_ok_and(|status| status.success())
                };
                (runs(&decoder.ffmpeg) && runs(&decoder.ffprobe)).then_some(decoder)
            })
            .clone()
    }

    /// Python's `_find_video_stream` and the stream's start, by `ffprobe`.
    fn probe(&self, file: &Path) -> Result<Stream, String> {
        let output = Command::new(&self.ffprobe)
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
            .arg("stream=width,height,start_time")
            .args(["-of", "json"])
            .arg(file)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("Failed to open video payload: {e}"))?;
        if !output.status.success() {
            let error = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            return Err(format!("Failed to open video payload: {error}"));
        }
        let found: Value = serde_json::from_slice(&output.stdout)
            .map_err(|e| format!("Failed to open video payload: {e}"))?;
        let Some(stream) = found["streams"].as_array().and_then(|streams| streams.first()) else {
            return Err("Video payload contains no video stream".into());
        };
        let number = |key: &str| stream[key].as_u64().and_then(|n| u32::try_from(n).ok());
        Ok(Stream {
            width: number("width").unwrap_or(0),
            height: number("height").unwrap_or(0),
            start: stream["start_time"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0.0),
        })
    }
}

/// What `ffprobe` tells of the first video stream.
struct Stream {
    width: u32,
    height: u32,
    /// Python's `_stream_start_seconds`.
    start: f64,
}

/// The size Pillow's `Image.thumbnail` gives a picture that must fit in
/// `max_width` by `max_height`.
pub(crate) fn thumbnail_size(
    width: u32,
    height: u32,
    max_width: u32,
    max_height: u32,
) -> (u32, u32) {
    if width == 0 || height == 0 || (max_width >= width && max_height >= height) {
        return (width, height);
    }
    let (x, y) = (f64::from(max_width), f64::from(max_height));
    let aspect = f64::from(width) / f64::from(height);
    // Pillow's `round_aspect`: floor or ceil, whichever keeps the aspect
    // closer, at least 1.
    let round = |number: f64, error: &dyn Fn(f64) -> f64| {
        let (low, high) = (number.floor(), number.ceil());
        let best = if error(high) < error(low) { high } else { low };
        best.max(1.0) as u32
    };
    if x / y >= aspect {
        let width = round(y * aspect, &|n| (aspect - n / y).abs());
        (width, max_height)
    } else {
        let height = round(x / aspect, &|n| if n == 0.0 { 0.0 } else { (aspect - x / n).abs() });
        (max_width, height)
    }
}

/// FFmpeg's `select` expression for Python's `_sample_frames_in_window`:
/// a frame at `F` seconds from the stream's start is picked when it is at or
/// after the end of the window (so that reading ends there), or when it is
/// not before the next time to show; variable 0 holds that time, from the
/// offset.
fn select_expression(window: VideoWindow, start: f64) -> String {
    let VideoWindow { offset_seconds: o, duration_seconds: d, sampling_rate: rate } = window;
    let interval = 1.0 / rate;
    let end = o + d;
    let f = format!("max(t-({start}),0)");
    format!(
        "if(isnan(t),0,if(gte({f},{end}),1,if(lt({f}-({o})+0.000001,ld(0)),0,\
         st(0,max(ld(0)+{interval},{interval}*(floor(({f}-({o}))/{interval})+1))))))"
    )
}

impl VideoDecoder for FfmpegDecoder {
    fn frames<'a>(
        &'a self,
        video: &'a [u8],
        window: VideoWindow,
    ) -> Result<Box<dyn Iterator<Item = Result<VideoFrame, String>> + 'a>, String> {
        // PyAV reads from memory; `ffmpeg` needs a file it can seek in.
        let file =
            TempFile::write(video).map_err(|e| format!("Failed to open video payload: {e}"))?;
        let stream = self.probe(&file.0)?;
        let too_big = stream.width > MAX_VIDEO_FRAME_SIDE || stream.height > MAX_VIDEO_FRAME_SIDE;
        let (width, height) = thumbnail_size(
            stream.width,
            stream.height,
            MAX_VIDEO_OUTPUT_WIDTH,
            MAX_VIDEO_OUTPUT_HEIGHT,
        );
        // Frames too big to show are not turned into pictures; the first
        // one picked is refused by the sampling, as in Python.
        let (width, height) =
            if too_big || width == 0 || height == 0 { (1, 1) } else { (width, height) };
        let mut command = Command::new(&self.ffmpeg);
        command.args(["-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]);
        // As PyAV: no rotation, timestamps as stored.
        command.args(["-noautorotate", "-copyts"]);
        if window.offset_seconds > 0.0 {
            // Python seeks back to the key frame before the offset and skips
            // the frames before it.
            command.args(["-noaccurate_seek", "-ss", &window.offset_seconds.to_string()]);
        }
        command.arg("-i").arg(&file.0);
        command.args(["-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough"]);
        // The frames to show, one to tell that more were left, and the one
        // that ends the window.
        command.args(["-frames:v", &(MAX_VIDEO_SAMPLED_FRAMES + 2).to_string()]);
        command.arg("-vf").arg(format!(
            "select='{}',showinfo,scale={width}:{height}:flags=lanczos",
            select_expression(window, stream.start)
        ));
        command.args(["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]);
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child =
            command.spawn().map_err(|e| format!("Failed to open video payload: {e}"))?;
        let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Failed to open video payload: no output".into());
        };
        let child = Arc::new(Mutex::new(child));
        let (times_in, times) = mpsc::channel();
        let errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let log = Arc::clone(&errors);
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(std::result::Result::ok) {
                if line.contains("Parsed_showinfo") {
                    if let Some(time) = pts_time(&line) {
                        let _ = times_in.send(time);
                    }
                    continue;
                }
                let mut log = log.lock().unwrap_or_else(PoisonError::into_inner);
                log.push(line);
                if log.len() > 20 {
                    log.remove(0);
                }
            }
        });
        // A decoder that hangs is stopped a little after Python's budget,
        // which the sampling checks between frames.
        let (stop, stopped) = mpsc::channel::<()>();
        let watched = Arc::clone(&child);
        std::thread::spawn(move || {
            let budget = Duration::from_secs_f64(MAX_VIDEO_DECODE_SECONDS + 1.0);
            if let Err(mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(budget) {
                let _ = watched.lock().unwrap_or_else(PoisonError::into_inner).kill();
            }
        });
        Ok(Box::new(Frames {
            child,
            stdout,
            times,
            errors,
            _stop: stop,
            _file: file,
            source: (stream.width, stream.height),
            size: (width, height),
            start: stream.start,
            end: window.offset_seconds + window.duration_seconds,
            too_big,
            done: false,
        }))
    }
}

/// The time after `pts_time:` in a line of FFmpeg's `showinfo`.
fn pts_time(line: &str) -> Option<f64> {
    let rest = &line[line.find("pts_time:")? + "pts_time:".len()..];
    rest.split_whitespace().next()?.parse().ok()
}

/// Frames as `ffmpeg` writes them.
struct Frames {
    child: Arc<Mutex<Child>>,
    stdout: ChildStdout,
    times: mpsc::Receiver<f64>,
    errors: Arc<Mutex<Vec<String>>>,
    /// Dropped with the frames, which ends the watch of the decoder.
    _stop: mpsc::Sender<()>,
    _file: TempFile,
    source: (u32, u32),
    size: (u32, u32),
    start: f64,
    end: f64,
    too_big: bool,
    done: bool,
}

impl Frames {
    fn failure(&mut self) -> Option<Result<VideoFrame, String>> {
        self.done = true;
        let status = self.child.lock().unwrap_or_else(PoisonError::into_inner).wait();
        if status.is_ok_and(|status| status.success()) {
            return None;
        }
        let errors = self.errors.lock().unwrap_or_else(PoisonError::into_inner).join("\n");
        Some(Err(errors.trim().to_owned()))
    }
}

impl Iterator for Frames {
    type Item = Result<VideoFrame, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let (width, height) = self.size;
        let mut pixels = vec![0; width as usize * height as usize * 3];
        if self.stdout.read_exact(&mut pixels).is_err() {
            return self.failure();
        }
        let Ok(time) = self.times.recv_timeout(Duration::from_secs(5)) else {
            return self.failure();
        };
        let seconds = (time - self.start).max(0.0);
        let jpeg = if self.too_big || seconds >= self.end {
            Vec::new()
        } else {
            match encode_jpeg(&pixels, width, height) {
                Ok(jpeg) => jpeg,
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            }
        };
        Some(Ok(VideoFrame { seconds: Some(seconds), size: Some(self.source), jpeg }))
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        let mut child = self.child.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Python's `img.save(buf, format="JPEG", quality=85)`: 4:2:0 chroma, as
/// Pillow's default.
fn encode_jpeg(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
        return Err(format!("frame of {width}x{height} pixels is too large"));
    };
    let mut jpeg = Vec::new();
    let mut encoder = Encoder::new(&mut jpeg, JPEG_QUALITY);
    encoder.set_sampling_factor(SamplingFactor::R_4_2_0);
    encoder.encode(pixels, w, h, ColorType::Rgb).map_err(|e| e.to_string())?;
    Ok(jpeg)
}

/// A file removed when dropped.
struct TempFile(PathBuf);

impl TempFile {
    fn write(bytes: &[u8]) -> std::io::Result<Self> {
        let name = format!("deepagents-video-{:016x}", fastrand::u64(..));
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use super::*;

    #[test]
    fn pictures_are_made_smaller_as_pillow_does() {
        assert_eq!(thumbnail_size(32, 32, 1920, 1080), (32, 32));
        assert_eq!(thumbnail_size(3840, 2160, 1920, 1080), (1920, 1080));
        assert_eq!(thumbnail_size(4000, 1000, 1920, 1080), (1920, 480));
        assert_eq!(thumbnail_size(1000, 3000, 1920, 1080), (360, 1080));
        assert_eq!(thumbnail_size(2001, 1333, 1920, 1080), (1621, 1080));
    }

    /// A three-second clip of 32 by 32 pixels at five frames a second, as
    /// Python's `synthetic_video_bytes`, made by `ffmpeg`.
    fn clip(decoder: &FfmpegDecoder) -> Vec<u8> {
        let file =
            std::env::temp_dir().join(format!("deepagents-clip-{:x}.mp4", fastrand::u64(..)));
        let made = Command::new(&decoder.ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=5"])
            .args(["-t", "3", "-pix_fmt", "yuv420p"])
            .arg(&file)
            .status()
            .unwrap();
        assert!(made.success());
        let bytes = std::fs::read(&file).unwrap();
        let _ = std::fs::remove_file(&file);
        bytes
    }

    /// Python's `test_video.py` against the real decoder; skipped without
    /// `ffmpeg`, as Python's is without PyAV.
    #[test]
    fn frames_of_a_real_clip_are_sampled_as_in_python() {
        let Some(decoder) = FfmpegDecoder::detect() else {
            eprintln!("skipped: ffmpeg and ffprobe are not installed");
            return;
        };
        let video = clip(&decoder);
        let extract = |offset, duration, rate| {
            super::super::video::extract_video_frames(&decoder, &video, offset, duration, rate)
        };
        let blocks = extract(0.0, 30.0, 0.5).unwrap();
        let texts: Vec<_> = blocks.iter().filter_map(|b| b.as_text()).collect();
        assert_eq!(texts, ["Frame at t=00:00:00.000", "Frame at t=00:00:02.000"]);
        let langchain::ContentBlock::Image(image) = &blocks[1] else { panic!("{blocks:?}") };
        let jpeg = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            image.base64.as_deref().unwrap(),
        )
        .unwrap();
        assert_eq!(&jpeg[..3], b"\xff\xd8\xff");

        let blocks = extract(1.0, 1.5, 1.0).unwrap();
        let texts: Vec<_> = blocks.iter().filter_map(|b| b.as_text()).collect();
        assert_eq!(texts, ["Frame at t=00:00:01.000", "Frame at t=00:00:02.000"]);

        assert_eq!(
            extract(10.0, 5.0, 0.5).unwrap_err(),
            "No frames decoded for window [10.000s, 15.000s)"
        );
        let error = extract(0.0, 1.0, 1.0).map(|_| ());
        assert!(error.is_ok());
        let garbage =
            super::super::video::extract_video_frames(&decoder, b"not a video", 0.0, 1.0, 1.0);
        assert!(garbage.unwrap_err().starts_with("Failed to open video payload"));
    }

    #[test]
    fn showinfo_times_are_read() {
        let line = "[Parsed_showinfo_1 @ 0000] n:   0 pts:  10240 pts_time:0.8     duration:512";
        assert_eq!(pts_time(line), Some(0.8));
    }
}
