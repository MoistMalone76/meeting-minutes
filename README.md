# Meeting Minutes projects

Two things live here:

1. **`1376 Eyewear`** (`com.caitun.outeyeai`) - the commercial glasses app,
   decompiled from the phone. Uses cloud AI behind a paywall.
2. **`local-web/`** - your local Meeting Minutes Recorder PWA, recovered
   from the running WebAPK on the phone on 2026-12-16 after the original
   folder was lost.

## Benchmark

`benchmark/` scores Manglish ASR quality (WER/CER) on Malaysian audio:

- `make_manifest.py` - 15 clips from Synth-Manglish (TTS, CC-BY-4.0)
- `make_manifest_real.py` - real podcast speech from Malaysian-Emilia-v2
  (CC-BY-NC-4.0, needs one 1.6 GB shard)
- `run_benchmark.py --backend gemini|fast|local` - score our MCP backends
- `run_benchmark.py --command "my-stt {audio}"` - score any external CLI

Measured so far: Synth-Manglish 5.2% WER (Gemini) vs 20.8% (local Malaysian
Whisper); real podcast speech 30.8% vs 62.2%. See `benchmark/README.md`.
The audio clips and reports are generated locally and not committed.

## 1. 1376 Eyewear (com.caitun.outeyeai)

Ported from the Xiaomi 17 Ultra on 2026-12-16.

## What it is

React Native app for the "1376 Eyewear" smart glasses / AI headset:
Bluetooth pairing, live translation, real-time transcription, a recorder
tab, and meeting minutes ("Actas de reuniones") with mind map + PDF
export. Multilingual UI (English, Malay, Chinese, Spanish, Italian,
German...). Talks to the Caitun backend (`aibt.caitun.com`) and uses
Azure/Microsoft speech + TTS endpoints. Has in-app purchase/membership.

It also contains the recorder/transcription tab that feeds the
`Documents/AI/meetings` folder used by Phone AI - so this is the
"meeting minutes" side of your phone setup.

## Contents

- `apk/1376-eyewear-1.0.14.apk` - original APK (version 1.0.14)
- `assets/` - files extracted verbatim from the APK (real source files):
  - `mind.html` - the mind-map export page
  - `jsmind.js`, `jsmind.css`, `jsmind.screenshot.js` - mind map library
  - `jspdf.js` - PDF generation
  - `dom-to-image.js` - DOM screenshot/export
  - `index.android.bundle` - Hermes bytecode of the RN app (3.1 MB)
- `js/index.decompiled.js` - best-effort Hermes decompilation of the bundle
  (~46 MB). Register-level pseudocode: faithful logic and all strings, but
  not the original JSX/TS source layout.
- `source/` - jadx decompilation of the native side (24k+ Java files;
  189 classes failed - normal for a large obfuscated/newer dex).
- `js/decompile-errors.log` - Hermes decompiler warnings (bytecode v98 is
  newer than the tool officially supports).

## Review notes / caveats

- The JS bundle was compiled with Hermes, so the *original* React Native
  source cannot be perfectly recovered. The decompiled JS is readable and
  searchable (e.g. `RecorderTranscriptionTab`, `ai-headset` API routes)
  but is register-machine style, not idiomatic components.
- `mind.html` + the jsmind/jspdf/dom-to-image assets are real, editable
  source and are probably the most useful part for porting.
- The **Eyewear Recorder WebAPK** is only a shell - its web app source lives
  in Chrome's private app data, which is not accessible over ADB without
  root. If you have the web app source elsewhere (PC, git), that should be
  added separately.
- No app data (databases, recordings, tokens) was copied - only the APK
  and its source-like contents.

## 2. local-web - MP3 Recorder PWA (recovered, then simplified)

Source recovered over Chrome DevTools Protocol from the running WebAPK's
offline cache, then rebuilt as a plain recorder (2026-12-16):

- `index.html` - recorder UI: mic picker, record/pause/stop, level
  meter, playback, MP3 download (auto-saves on stop), optional
  Gemini transcript (plain or speaker-labelled, key stored on the phone),
  optional live-transcription panel for the PC server
- `sw.js` - service worker (offline shell, cache `eyewear-v8`)
- `vendor/lamejs.min.js` - MP3 encoder (codec, ~150 KB)
- `manifest.webmanifest`, `icon-192.png`, `icon-512.png`

Recording is `MediaRecorder` (webm/opus), then decoded and re-encoded to
**MP3 64 kbps mono** via lamejs. No AI runs in the app anymore: the Whisper
engine, ONNX runtime and model weights were removed from the phone.

Earlier state (for reference): the app was the Meeting Minutes Recorder
with offline Whisper (`app-whisper.js`, `vendor/browser-whisper.js`,
`vendor/ort/*`). Those files are gone from the phone cache; the original
APK-side copies remain in `assets/` and `js/` above.

To run it: serve `local-web/localhost_8081` over HTTP (service workers
need http://localhost), e.g. `python -m http.server 8081`.

Note: the service worker only updates when `sw.js` is fetched from a real
server. Files patched into the browser cache directly (as done here over
CDP) don't reinstall it, so the cache name can drift from `sw.js`.
