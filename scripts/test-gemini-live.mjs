#!/usr/bin/env node
/**
 * Standalone smoke test for `gemini-3.1-flash-live-preview` over the Gemini Live API
 * (v1beta BidiGenerateContent WebSocket), using the exact same protocol as
 * `src-tauri/src/gemini_live.rs`.
 *
 * Usage:
 *   $env:GEMINI_API_KEY="AIza..."
 *   node scripts/test-gemini-live.mjs                  # handshake + silent PCM + text prompt test
 *   node scripts/test-gemini-live.mjs path/to/16k.wav  # also test real speech transcription
 */

import fs from "node:fs";

const API_KEY = process.env.GEMINI_API_KEY?.trim();
const MODEL = process.env.GEMINI_LIVE_MODEL?.trim() || "gemini-3.1-flash-live-preview";
const WAV_PATH = process.argv[2];

if (!API_KEY) {
  console.error("Missing GEMINI_API_KEY environment variable.");
  console.error('Example (PowerShell): $env:GEMINI_API_KEY="AIza..."; node scripts/test-gemini-live.mjs');
  process.exit(1);
}

const WS_URL =
  `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${encodeURIComponent(API_KEY)}`;

function readPcm16(wavPath) {
  if (!wavPath) {
    // 1.2s of quiet 16 kHz mono 16-bit PCM (matches FlowVoice test_provider)
    const samples = 19_200;
    const buf = Buffer.alloc(samples * 2);
    for (let i = 0; i < samples; i++) {
      const s = Math.round(Math.sin(i * 0.37) * 0.002 * 32767);
      buf.writeInt16LE(s, i * 2);
    }
    return buf;
  }
  const raw = fs.readFileSync(wavPath);
  if (raw.length > 44 && raw.subarray(0, 4).toString("ascii") === "RIFF") {
    return raw.subarray(44);
  }
  return raw;
}

async function decodeMessage(data) {
  if (typeof data === "string") return JSON.parse(data);
  if (data instanceof Blob) return JSON.parse(await data.text());
  if (data instanceof ArrayBuffer) return JSON.parse(Buffer.from(data).toString("utf8"));
  return JSON.parse(Buffer.from(data).toString("utf8"));
}

async function run() {
  console.log(`Connecting to Gemini Live API with model: models/${MODEL}`);
  const t0 = Date.now();
  const ws = new WebSocket(WS_URL);

  const pcm = readPcm16(WAV_PATH);
  let inputTranscript = "";
  let outputTranscript = "";
  let setupDone = false;

  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      ws.close();
      reject(new Error("Timed out after 20s"));
    }, 20_000);

    ws.addEventListener("open", () => {
      console.log(`WebSocket opened in ${Date.now() - t0} ms. Sending setup...`);
      ws.send(
        JSON.stringify({
          setup: {
            model: MODEL.startsWith("models/") ? MODEL : `models/${MODEL}`,
            generationConfig: {
              responseModalities: ["AUDIO"],
              thinkingConfig: { thinkingLevel: "MINIMAL" },
            },
            inputAudioTranscription: {},
            outputAudioTranscription: {},
          },
        }),
      );
    });

    ws.addEventListener("message", async (ev) => {
      const msg = await decodeMessage(ev.data);

      if (msg.setupComplete && !setupDone) {
        setupDone = true;
        console.log(`setupComplete received in ${Date.now() - t0} ms!`);

        // Stream 100ms chunks (3200 bytes = 1600 samples @ 16kHz 16-bit mono) with 15ms pacing
        // + 1.0s trailing silence so server-side VAD flushes inputTranscription reliably.
        const CHUNK = 3200;
        const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
        (async () => {
          for (let off = 0; off < pcm.length; off += CHUNK) {
            const slice = pcm.subarray(off, Math.min(off + CHUNK, pcm.length));
            ws.send(
              JSON.stringify({
                realtimeInput: {
                  audio: {
                    mimeType: "audio/pcm;rate=16000",
                    data: slice.toString("base64"),
                  },
                },
              }),
            );
            await sleep(15);
          }
          const silenceB64 = Buffer.alloc(CHUNK).toString("base64");
          for (let i = 0; i < 10; i++) {
            ws.send(
              JSON.stringify({
                realtimeInput: {
                  audio: { mimeType: "audio/pcm;rate=16000", data: silenceB64 },
                },
              }),
            );
            await sleep(15);
          }
          ws.send(JSON.stringify({ realtimeInput: { audioStreamEnd: true } }));

          if (!WAV_PATH) {
            // Also verify text turn -> outputAudioTranscription works
            ws.send(JSON.stringify({ realtimeInput: { text: "Say OK in one word." } }));
          }
        })();
        return;
      }

      const sc = msg.serverContent;
      if (sc?.inputTranscription?.text) {
        inputTranscript += sc.inputTranscription.text;
        process.stdout.write(`[inputTranscription] ${sc.inputTranscription.text}\n`);
      }
      if (sc?.outputTranscription?.text) {
        outputTranscript += sc.outputTranscription.text;
        process.stdout.write(`[outputTranscription] ${sc.outputTranscription.text}\n`);
      }
      if (sc?.turnComplete) {
        clearTimeout(timer);
        ws.close();
        resolve();
      }
    });

    ws.addEventListener("close", (ev) => {
      clearTimeout(timer);
      if (!setupDone) {
        reject(new Error(`Closed before setupComplete (code ${ev.code}): ${ev.reason || "no reason"}`));
      } else {
        resolve();
      }
    });

    ws.addEventListener("error", (err) => {
      clearTimeout(timer);
      reject(new Error(`WebSocket error: ${err?.message || err}`));
    });
  });

  console.log("\n=== Result ===");
  console.log("Model:", MODEL);
  console.log("Total time:", `${Date.now() - t0} ms`);
  console.log("Input transcription:", JSON.stringify(inputTranscript.trim()));
  console.log("Output transcription:", JSON.stringify(outputTranscript.trim()));
}

run().catch((err) => {
  console.error("Test failed:", err.message);
  process.exit(1);
});
