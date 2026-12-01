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
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};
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
const IDLE_AFTER_AUDIO_END: Duration = Duration::from_millis(2500);
const BATCH_MAX_WAIT: Duration = Duration::from_secs(20);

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

    // 2. Stream PCM audio in 100 ms chunks, then signal audioStreamEnd.
    let pcm = wav_to_pcm16_le(wav);
    let (mut write, mut read) = ws.split();

    let send_task = tokio::spawn(async move {
        for chunk in pcm.chunks(CHUNK_BYTES) {
            let frame = audio_chunk_payload(chunk).to_string();
            write.send(Message::Text(frame.into())).await.map_err(|e| e.to_string())?;
        }
        let end = audio_stream_end_payload().to_string();
        write.send(Message::Text(end.into())).await.map_err(|e| e.to_string())?;
        Ok::<_, String>(write)
    });

    // 3. Collect serverContent.inputTranscription.text until turnComplete or idle timeout.
    let mut transcript = String::new();
    let deadline = Instant::now() + BATCH_MAX_WAIT;
    let mut saw_any_content = false;

    loop {
        let max_left = deadline.saturating_duration_since(Instant::now());
        if max_left.is_zero() {
            break;
        }
        let wait = if saw_any_content {
            IDLE_AFTER_AUDIO_END.min(max_left)
        } else {
            Duration::from_secs(4).min(max_left)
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

    if let Ok(Ok(mut write)) = send_task.await {
        let _ = write.send(Message::Close(None)).await;
    }

    Ok(transcript.trim().to_string())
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
                    return;
                }
            }
        }
        let _ = write.send(Message::Text(audio_stream_end_payload().to_string().into())).await;
        let _ = write.send(Message::Close(None)).await;
    });

    let mut transcript = String::new();
    while !stop.load(Ordering::Relaxed) {
        match tokio::time::timeout(Duration::from_millis(150), read.next()).await {
            Ok(Some(Ok(msg))) => match parse_frame(msg) {
                Ok(Some(v)) => {
                    if let Some(t) = v.pointer("/serverContent/inputTranscription/text").and_then(|x| x.as_str()) {
                        append_transcript(&mut transcript, t);
                        let text = transcript.trim();
                        if !text.is_empty() {
                            let stable = text.chars().count();
                            crate::pipeline::note_live_text(&app, &stop, text);
                            let _ = app.emit_to("overlay", "overlay-partial", json!({ "text": text, "stable": stable }));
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

    let _ = sender.await;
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
