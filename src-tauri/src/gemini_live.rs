//! Gemini Live API (BidiGenerateContent WebSocket) adapter for native-audio live models
//! such as `gemini-3.1-flash-live-preview`.
//!
//! Unlike standard Gemini models, `*-live-*` / `*-native-audio*` models do NOT support REST
//! `generateContent` or `/openai/chat/completions`. They require a bidirectional WebSocket
//! session (`v1beta` `BidiGenerateContent`) with:
//! - Initial `setup` frame declaring `responseModalities: ["AUDIO"]` (TEXT-only is rejected by
//!   `gemini-3.1-flash-live-preview` with WS 1011) and `inputAudioTranscription: {}`.
//! - 16 kHz, 16-bit signed little-endian mono PCM audio chunks via `realtimeInput.audio`.
//! - `realtimeInput.audioStreamEnd: true` when audio stops.
//! - Live transcription read from `serverContent.inputTranscription.text`.

use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::Message;

use crate::audio;
use crate::cloud::{ChatMsg, ProviderError};
use crate::i18n::tr;
use crate::settings::ProviderSettings;

const WS_BASE: &str =
    "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

/// 100 ms of 16 kHz mono 16-bit PCM = 1,600 samples = 3,200 bytes.
const CHUNK_SAMPLES: usize = (audio::SAMPLE_RATE as usize) / 10;
const CHUNK_BYTES: usize = CHUNK_SAMPLES * 2;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const SETUP_TIMEOUT: Duration = Duration::from_secs(10);
const IDLE_AFTER_AUDIO_END: Duration = Duration::from_millis(2000);
const BATCH_FIRST_FRAME_WAIT: Duration = Duration::from_secs(8);
const BATCH_MAX_WAIT: Duration = Duration::from_secs(25);
/// Pacing between 100 ms PCM chunks during batch upload (~6.5x real time) so Gemini Live's
/// server-side VAD does not drop burst frames.
const BATCH_CHUNK_PACE: Duration = Duration::from_millis(15);
/// Trailing silence appended before `audioStreamEnd` (10 × 100 ms = 1.0 s) so server VAD
/// detects end-of-speech even after `audio::trim_silence` stripped trailing pauses.
const TRAILING_SILENCE_CHUNKS: usize = 10;

/// Active/finished live preview sessions keyed by a monotonic `u64` id,
/// allowing `pipeline::process_recording` to reuse the already-open Gemini Live session
/// without losing trailing mic samples or leaking entries on cancel/timeout.
struct LiveSlot {
    done: bool,
    text: String,
    final_samples: Option<Vec<f32>>,
}

static NEXT_LIVE_ID: AtomicU64 = AtomicU64::new(1);
static LIVE_SESSIONS: Lazy<Mutex<HashMap<u64, LiveSlot>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static LIVE_NOTIFY: Lazy<Notify> = Lazy::new(Notify::new);

pub fn next_live_id() -> u64 {
    NEXT_LIVE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Supplies the complete recorded buffer to an active Gemini Live preview right before
/// `stop_flag` is set, because `Recording::finish()` drains the shared live sample vec.
pub fn supply_final_samples(live_id: u64, samples: &[f32]) {
    let mut map = LIVE_SESSIONS.lock();
    if let Some(slot) = map.get_mut(&live_id) {
        slot.final_samples = Some(samples.to_vec());
    }
}

/// Drops a cancelled recording's live slot so `stream_preview` exits without flushing or leaking.
pub fn cancel_live_session(live_id: u64) {
    LIVE_SESSIONS.lock().remove(&live_id);
    LIVE_NOTIFY.notify_waiters();
}

/// Waits briefly for an active `stream_preview` session (if any) to flush its final words
/// after `stop` was set, and returns its transcript.
pub async fn take_live_transcript(live_id: u64) -> Option<String> {
    if !LIVE_SESSIONS.lock().contains_key(&live_id) {
        return None;
    }
    let deadline = Instant::now() + Duration::from_millis(3000);
    loop {
        {
            let mut map = LIVE_SESSIONS.lock();
            match map.get(&live_id) {
                Some(slot) if slot.done => {
                    let slot = map.remove(&live_id)?;
                    let trimmed = slot.text.trim().to_string();
                    return (!trimmed.is_empty()).then_some(trimmed);
                }
                Some(_) => {}
                None => return None,
            }
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            let slot = LIVE_SESSIONS.lock().remove(&live_id);
            return slot.and_then(|s| {
                let trimmed = s.text.trim().to_string();
                (!trimmed.is_empty()).then_some(trimmed)
            });
        }
        let _ = tokio::time::timeout(left.min(Duration::from_millis(200)), LIVE_NOTIFY.notified()).await;
    }
}

/// True when `model` is a Gemini Live / native-audio model that must use BidiGenerateContent.
pub fn is_live_model(model: &str) -> bool {
    let m = model.trim().to_lowercase();
    m.contains("-live") || m.contains("native-audio")
}

fn qualified_model(model: &str) -> String {
    let m = model.trim();
    if m.starts_with("models/") {
        m.to_string()
    } else {
        format!("models/{m}")
    }
}

fn ws_url(key: &str) -> String {
    format!("{WS_BASE}?key={key}")
}

fn ws_error(detail: String) -> ProviderError {
    let lower = detail.to_lowercase();
    let key_problem = lower.contains("api key")
        || lower.contains("api_key")
        || lower.contains("401")
        || lower.contains("403")
        || lower.contains("permission")
        || lower.contains("unauthorized")
        || lower.contains("quota")
        || lower.contains("rate limit")
        || lower.contains("429");
    let model_gone = (lower.contains("not found")
        || lower.contains("does not exist")
        || lower.contains("not supported")
        || lower.contains("unknown model")
        || lower.contains("invalid model"))
        && lower.contains("model");
    let message = if model_gone {
        tr("modelo descontinuado ou indisponível")
    } else if lower.contains("401") || lower.contains("403") || lower.contains("api key") || lower.contains("api_key") {
        tr("chave inválida, expirada ou sem permissão")
    } else if lower.contains("429") || lower.contains("quota") || lower.contains("rate limit") {
        tr(crate::cloud::RATE_LIMITED)
    } else {
        tr("falha na conexão Gemini Live")
    };
    ProviderError {
        provider: "gemini".into(),
        message,
        detail,
        key_problem,
        model_gone,
        retry_after: None,
    }
}

/// Parses a WebSocket frame from Gemini Live (the server sends JSON as either Text or Binary).
fn parse_frame(msg: Message) -> Result<Option<Value>, ProviderError> {
    match msg {
        Message::Text(t) => serde_json::from_str::<Value>(t.as_str())
            .map(Some)
            .map_err(|e| ws_error(format!("JSON inválido do Gemini Live: {e}"))),
        Message::Binary(b) => serde_json::from_slice::<Value>(b.as_ref())
            .map(Some)
            .map_err(|e| ws_error(format!("JSON binário inválido do Gemini Live: {e}"))),
        Message::Close(frame) => {
            let detail = match frame {
                Some(f) => format!("WS close {}: {}", f.code, f.reason),
                None => "WS closed by server".into(),
            };
            Err(ws_error(detail))
        }
        Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => Ok(None),
    }
}

/// Extracts 16-bit signed little-endian PCM bytes from a 16 kHz mono WAV buffer.
fn wav_to_pcm16_le(wav: &[u8]) -> Vec<u8> {
    if let Ok(mut reader) = hound::WavReader::new(std::io::Cursor::new(wav)) {
        let mut out = Vec::with_capacity(wav.len());
        for sample in reader.samples::<i16>().flatten() {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        if !out.is_empty() {
            return out;
        }
    }
    // Fallback: strip standard 44-byte WAV header if present.
    if wav.len() > 44 && &wav[..4] == b"RIFF" {
        wav[44..].to_vec()
    } else {
        wav.to_vec()
    }
}

/// Converts f32 mono samples (-1.0..1.0) to 16-bit signed little-endian PCM bytes.
fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Appends a streaming transcription chunk without duplicating whitespace.
fn append_transcript(acc: &mut String, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if acc.is_empty() {
        acc.push_str(piece.trim_start());
    } else {
        acc.push_str(piece);
    }
}

fn stt_setup_payload(model: &str, lang: &str, prompt: &str) -> Value {
    let mut instruction = String::from(
        "You are a passive speech transcription listener. Do not speak or respond unless required; keep any response minimal.",
    );
    if lang != "auto" && !lang.trim().is_empty() {
        instruction.push_str(&format!(" Primary spoken language: {lang}."));
    }
    if !prompt.trim().is_empty() {
        instruction.push_str(&format!(" Domain terms: {}", prompt.trim()));
    }
    json!({
        "setup": {
            "model": qualified_model(model),
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "thinkingConfig": {
                    "thinkingLevel": "MINIMAL"
                }
            },
            "systemInstruction": {
                "parts": [{ "text": instruction }]
            },
            "inputAudioTranscription": {}
        }
    })
}

fn audio_chunk_payload(pcm_le: &[u8]) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD.encode(pcm_le);
    json!({
        "realtimeInput": {
            "audio": {
                "mimeType": "audio/pcm;rate=16000",
                "data": b64
            }
        }
    })
}

fn audio_stream_end_payload() -> Value {
    json!({
        "realtimeInput": {
            "audioStreamEnd": true
        }
    })
}

/// Batch speech-to-text over Gemini Live WebSocket.
/// Used for final transcription and provider testing when `cfg.stt_model` is a Live model.
pub async fn transcribe_live(
    cfg: &ProviderSettings,
    key: &str,
    wav: &[u8],
    lang: &str,
    prompt: &str,
) -> Result<String, ProviderError> {
    let url = ws_url(key);
    let (mut ws, _) = tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(&url))
        .await
        .map_err(|_| ws_error("timeout conectando ao Gemini Live".into()))?
        .map_err(|e| ws_error(format!("WS connect: {e}")))?;

    // 1. Send setup handshake and wait for setupComplete.
    let setup = stt_setup_payload(&cfg.stt_model, lang, prompt);
    ws.send(Message::Text(setup.to_string().into()))
        .await
        .map_err(|e| ws_error(format!("WS send setup: {e}")))?;

    let setup_deadline = Instant::now() + SETUP_TIMEOUT;
    loop {
        let left = setup_deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ws_error("timeout aguardando setupComplete do Gemini Live".into()));
        }
        let next = tokio::time::timeout(left, ws.next())
            .await
            .map_err(|_| ws_error("timeout aguardando setupComplete do Gemini Live".into()))?;
        let Some(frame) = next else {
            return Err(ws_error("conexão encerrada antes de setupComplete".into()));
        };
        let msg = frame.map_err(|e| ws_error(format!("WS recv setup: {e}")))?;
        if let Some(v) = parse_frame(msg)? {
            if v.get("setupComplete").is_some() {
                break;
            }
        }
    }

    // 2. Stream PCM audio in paced 100 ms chunks, append trailing silence for server VAD,
    //    then signal audioStreamEnd.
    let pcm = wav_to_pcm16_le(wav);
    let pcm_bytes = pcm.len();
    let (mut write, mut read) = ws.split();

    let send_task = tokio::spawn(async move {
        for chunk in pcm.chunks(CHUNK_BYTES) {
            let frame = audio_chunk_payload(chunk).to_string();
            write.send(Message::Text(frame.into())).await.map_err(|e| e.to_string())?;
            tokio::time::sleep(BATCH_CHUNK_PACE).await;
        }
        let silence = vec![0u8; CHUNK_BYTES];
        let silence_frame = audio_chunk_payload(&silence).to_string();
        for _ in 0..TRAILING_SILENCE_CHUNKS {
            write.send(Message::Text(silence_frame.clone().into())).await.map_err(|e| e.to_string())?;
            tokio::time::sleep(BATCH_CHUNK_PACE).await;
        }
        let end = audio_stream_end_payload().to_string();
        write.send(Message::Text(end.into())).await.map_err(|e| e.to_string())?;
        Ok::<_, String>(write)
    });

    // 3. Collect serverContent.inputTranscription.text until turnComplete or idle timeout.
    //    Scale max_wait with recording length so long batch uploads never time out mid-send.
    let mut transcript = String::new();
    let send_est_ms = ((pcm_bytes / CHUNK_BYTES) + TRAILING_SILENCE_CHUNKS) as u64 * (BATCH_CHUNK_PACE.as_millis() as u64 + 5);
    let max_wait = (BATCH_MAX_WAIT + Duration::from_millis(send_est_ms)).min(Duration::from_secs(55));
    let deadline = Instant::now() + max_wait;
    let mut saw_any_content = false;

    loop {
        let max_left = deadline.saturating_duration_since(Instant::now());
        if max_left.is_zero() {
            break;
        }
        let wait = if saw_any_content {
            IDLE_AFTER_AUDIO_END.min(max_left)
        } else {
            BATCH_FIRST_FRAME_WAIT.min(max_left)
        };
        match tokio::time::timeout(wait, read.next()).await {
            Ok(Some(Ok(msg))) => match parse_frame(msg) {
                Ok(Some(v)) => {
                    if let Some(sc) = v.get("serverContent") {
                        saw_any_content = true;
                        if let Some(t) = sc.pointer("/inputTranscription/text").and_then(|x| x.as_str()) {
                            append_transcript(&mut transcript, t);
                        }
                        if sc.get("turnComplete").and_then(|x| x.as_bool()).unwrap_or(false)
                            || sc.get("generationComplete").and_then(|x| x.as_bool()).unwrap_or(false)
                        {
                            break;
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    if !transcript.trim().is_empty() {
                        break;
                    }
                    return Err(e);
                }
            },
            Ok(Some(Err(e))) => {
                if !transcript.trim().is_empty() {
                    break;
                }
                return Err(ws_error(format!("WS recv: {e}")));
            }
            Ok(None) | Err(_) => break,
        }
    }

    match tokio::time::timeout(Duration::from_secs(2), send_task).await {
        Ok(Ok(Ok(mut write))) => {
            let _ = write.send(Message::Close(None)).await;
        }
        _ => {}
    }

    let out = transcript.trim().to_string();
    log::info!(
        "gemini live batch ({}): sent {} PCM bytes, got {} chars",
        cfg.stt_model,
        pcm_bytes,
        out.chars().count()
    );
    Ok(out)
}

/// Text chat over Gemini Live WebSocket (via `outputAudioTranscription`, since
/// `gemini-3.1-flash-live-preview` requires `responseModalities: ["AUDIO"]`).
pub async fn chat_live(
    cfg: &ProviderSettings,
    key: &str,
    messages: &[ChatMsg],
    temperature: f32,
) -> Result<String, ProviderError> {
    let url = ws_url(key);
    let (mut ws, _) = tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(&url))
        .await
        .map_err(|_| ws_error("timeout conectando ao Gemini Live".into()))?
        .map_err(|e| ws_error(format!("WS connect: {e}")))?;

    let system_text: String = messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let mut setup_obj = json!({
        "model": qualified_model(&cfg.model),
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "temperature": temperature,
            "thinkingConfig": {
                "thinkingLevel": "MINIMAL"
            }
        },
        "outputAudioTranscription": {}
    });
    if !system_text.trim().is_empty() {
        setup_obj["systemInstruction"] = json!({ "parts": [{ "text": system_text }] });
    }

    ws.send(Message::Text(json!({ "setup": setup_obj }).to_string().into()))
        .await
        .map_err(|e| ws_error(format!("WS send setup: {e}")))?;

    let setup_deadline = Instant::now() + SETUP_TIMEOUT;
    loop {
        let left = setup_deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(ws_error("timeout aguardando setupComplete do Gemini Live".into()));
        }
        let next = tokio::time::timeout(left, ws.next())
            .await
            .map_err(|_| ws_error("timeout aguardando setupComplete do Gemini Live".into()))?;
        let Some(frame) = next else {
            return Err(ws_error("conexão encerrada antes de setupComplete".into()));
        };
        let msg = frame.map_err(|e| ws_error(format!("WS recv setup: {e}")))?;
        if let Some(v) = parse_frame(msg)? {
            if v.get("setupComplete").is_some() {
                break;
            }
        }
    }

    let prompt_text: String = messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    let turn = json!({
        "realtimeInput": {
            "text": prompt_text
        }
    });
    ws.send(Message::Text(turn.to_string().into()))
        .await
        .map_err(|e| ws_error(format!("WS send text: {e}")))?;

    let mut out = String::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        match tokio::time::timeout(left, ws.next()).await {
            Ok(Some(Ok(msg))) => match parse_frame(msg) {
                Ok(Some(v)) => {
                    if let Some(sc) = v.get("serverContent") {
                        if let Some(t) = sc.pointer("/outputTranscription/text").and_then(|x| x.as_str()) {
                            append_transcript(&mut out, t);
                        } else if let Some(parts) = sc.pointer("/modelTurn/parts").and_then(|x| x.as_array()) {
                            for p in parts {
                                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                                    append_transcript(&mut out, t);
                                }
                            }
                        }
                        if sc.get("turnComplete").and_then(|x| x.as_bool()).unwrap_or(false) {
                            break;
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    if !out.trim().is_empty() {
                        break;
                    }
                    return Err(e);
                }
            },
            Ok(Some(Err(e))) => {
                if !out.trim().is_empty() {
                    break;
                }
                return Err(ws_error(format!("WS recv: {e}")));
            }
            Ok(None) | Err(_) => break,
        }
    }

    let _ = ws.send(Message::Close(None)).await;
    let out = out.trim().to_string();
    if out.is_empty() {
        return Err(ProviderError {
            provider: "gemini".into(),
            message: tr("a IA devolveu uma resposta vazia"),
            detail: "gemini-live: empty outputTranscription".into(),
            key_problem: false,
            model_gone: false,
            retry_after: None,
        });
    }
    Ok(out)
}

/// Real-time streaming live preview over a single persistent Gemini Live WebSocket.
/// Streams 100 ms PCM chunks from the live mic buffer and emits `overlay-partial`
/// immediately as `serverContent.inputTranscription.text` arrives.
pub async fn stream_preview(
    app: AppHandle,
    cfg: ProviderSettings,
    key: String,
    lang: String,
    prompt: String,
    samples: Arc<Mutex<Vec<f32>>>,
    stop: Arc<AtomicBool>,
    live_id: u64,
) {
    let url = ws_url(&key);
    let (mut ws, _) = match tokio::time::timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(&url)).await {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => {
            log::warn!("gemini live preview connect failed: {e}");
            return;
        }
        Err(_) => {
            log::warn!("gemini live preview connect timeout");
            return;
        }
    };

    let setup = stt_setup_payload(&cfg.stt_model, &lang, &prompt);
    if let Err(e) = ws.send(Message::Text(setup.to_string().into())).await {
        log::warn!("gemini live preview send setup failed: {e}");
        return;
    }

    // Wait for setupComplete before streaming audio.
    let setup_deadline = Instant::now() + SETUP_TIMEOUT;
    loop {
        if stop.load(Ordering::Relaxed) {
            let _ = ws.send(Message::Close(None)).await;
            return;
        }
        let left = setup_deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            log::warn!("gemini live preview setupComplete timeout");
            return;
        }
        match tokio::time::timeout(Duration::from_millis(200).min(left), ws.next()).await {
            Ok(Some(Ok(msg))) => match parse_frame(msg) {
                Ok(Some(v)) if v.get("setupComplete").is_some() => break,
                Ok(_) => {}
                Err(e) => {
                    log::warn!("gemini live preview setup error: {}", e.detail);
                    return;
                }
            },
            Ok(Some(Err(e))) => {
                log::warn!("gemini live preview recv error: {e}");
                return;
            }
            Ok(None) => return,
            Err(_) => continue,
        }
    }

    log::info!("gemini live preview connected ({})", cfg.stt_model);
    LIVE_SESSIONS.lock().insert(live_id, LiveSlot { done: false, text: String::new(), final_samples: None });

    let (mut write, mut read) = ws.split();
    let stop_send = stop.clone();
    let samples_send = samples.clone();

    let sender = tokio::spawn(async move {
        let mut cursor = 0usize;
        while !stop_send.load(Ordering::Relaxed) {
            let chunk: Vec<f32> = {
                let all = samples_send.lock();
                if all.len() >= cursor + CHUNK_SAMPLES {
                    let end = (cursor + CHUNK_SAMPLES * 4).min(all.len());
                    let slice = all[cursor..end].to_vec();
                    cursor = end;
                    slice
                } else {
                    Vec::new()
                }
            };
            if chunk.is_empty() {
                tokio::time::sleep(Duration::from_millis(40)).await;
                continue;
            }
            let pcm = f32_to_pcm16_le(&chunk);
            for part in pcm.chunks(CHUNK_BYTES) {
                let frame = audio_chunk_payload(part).to_string();
                if write.send(Message::Text(frame.into())).await.is_err() {
                    return write;
                }
            }
        }
        // Flush any remaining mic samples captured right before Stop. Prefer the complete buffer
        // supplied by `stop()` (since `Recording::finish()` drains `samples_send`).
        let tail: Vec<f32> = {
            let supplied = LIVE_SESSIONS.lock().get_mut(&live_id).and_then(|s| s.final_samples.take());
            if let Some(all) = supplied {
                if all.len() > cursor { all[cursor..].to_vec() } else { Vec::new() }
            } else {
                let all = samples_send.lock();
                if all.len() > cursor { all[cursor..].to_vec() } else { Vec::new() }
            }
        };
        if !tail.is_empty() {
            let pcm = f32_to_pcm16_le(&tail);
            for part in pcm.chunks(CHUNK_BYTES) {
                let frame = audio_chunk_payload(part).to_string();
                if write.send(Message::Text(frame.into())).await.is_err() {
                    return write;
                }
            }
        }
        // Send 600 ms of trailing silence + audioStreamEnd so server VAD flushes the final word.
        let silence = vec![0u8; CHUNK_BYTES];
        let silence_frame = audio_chunk_payload(&silence).to_string();
        for _ in 0..6 {
            if write.send(Message::Text(silence_frame.clone().into())).await.is_err() {
                return write;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let _ = write.send(Message::Text(audio_stream_end_payload().to_string().into())).await;
        write
    });

    let mut transcript = String::new();
    let mut flush_deadline: Option<Instant> = None;
    let mut last_chunk_at = Instant::now();

    loop {
        if stop.load(Ordering::Relaxed) && flush_deadline.is_none() {
            // If cancelled (slot removed), skip flushing and close immediately.
            if !LIVE_SESSIONS.lock().contains_key(&live_id) {
                break;
            }
            flush_deadline = Some(Instant::now() + Duration::from_millis(2200));
            last_chunk_at = Instant::now();
        }
        if let Some(dl) = flush_deadline {
            let now = Instant::now();
            if now >= dl || (!transcript.trim().is_empty() && now.duration_since(last_chunk_at) >= Duration::from_millis(900)) {
                break;
            }
        }
        match tokio::time::timeout(Duration::from_millis(150), read.next()).await {
            Ok(Some(Ok(msg))) => match parse_frame(msg) {
                Ok(Some(v)) => {
                    if let Some(sc) = v.get("serverContent") {
                        if let Some(t) = sc.pointer("/inputTranscription/text").and_then(|x| x.as_str()) {
                            append_transcript(&mut transcript, t);
                            last_chunk_at = Instant::now();
                            let text = transcript.trim();
                            if !text.is_empty() {
                                let stable = text.chars().count();
                                crate::pipeline::note_live_text(&app, &stop, text);
                                let _ = app.emit_to("overlay", "overlay-partial", json!({ "text": text, "stable": stable }));
                            }
                        }
                        if flush_deadline.is_some()
                            && (sc.get("turnComplete").and_then(|x| x.as_bool()).unwrap_or(false)
                                || sc.get("generationComplete").and_then(|x| x.as_bool()).unwrap_or(false))
                        {
                            break;
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    log::warn!("gemini live preview closed: {}", e.detail);
                    break;
                }
            },
            Ok(Some(Err(e))) => {
                log::warn!("gemini live preview stream error: {e}");
                break;
            }
            Ok(None) => break,
            Err(_) => continue,
        }
    }

    let final_text = transcript.trim().to_string();
    log::info!(
        "gemini live preview finished ({}): {} chars",
        cfg.stt_model,
        final_text.chars().count()
    );
    {
        let mut map = LIVE_SESSIONS.lock();
        // Only write back if the session wasn't cancelled or already timed out (prevents leaks).
        if let Some(slot) = map.get_mut(&live_id) {
            slot.done = true;
            slot.text = final_text;
            slot.final_samples = None;
        }
    }
    LIVE_NOTIFY.notify_waiters();

    if let Ok(Ok(mut write)) = tokio::time::timeout(Duration::from_secs(2), sender).await {
        let _ = write.send(Message::Close(None)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_live_models() {
        assert!(is_live_model("gemini-3.1-flash-live-preview"));
        assert!(is_live_model("models/gemini-3.1-flash-live-preview"));
        assert!(is_live_model("gemini-3.8-live"));
        assert!(is_live_model("gemini-2.5-flash-native-audio-preview-12-2025"));
        assert!(!is_live_model("gemini-3.1-flash-lite"));
        assert!(!is_live_model("gemini-3.8-flash"));
    }

    #[test]
    fn builds_valid_setup_payload() {
        let p = stt_setup_payload("gemini-3.1-flash-live-preview", "vi", "FlowVoice");
        assert_eq!(p["setup"]["model"], "models/gemini-3.1-flash-live-preview");
        assert_eq!(p["setup"]["generationConfig"]["responseModalities"], json!(["AUDIO"]));
        assert_eq!(p["setup"]["generationConfig"]["thinkingConfig"]["thinkingLevel"], "MINIMAL");
        assert!(p["setup"]["inputAudioTranscription"].is_object());
    }
}
