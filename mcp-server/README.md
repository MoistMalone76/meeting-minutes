# Malaysian STT MCP server

Local speech-to-text for OpenCode using
[`mesolitica/Malaysian-whisper-large-v3-turbo-v3`](https://huggingface.co/mesolitica/Malaysian-whisper-large-v3-turbo-v3)
(fine-tuned Whisper large-v3-turbo for Malay, English, Mandarin, Tamil and
Manglish).

## Setup

```sh
python -m pip install -r requirements.txt
```

Runs on CPU (no CUDA needed). First use downloads the model (~1.6 GB) into
the Hugging Face cache.

Measured on the laptop (Ryzen AI MAX+ 395): after the model is loaded,
about **1.8x faster than real time** (30 s of audio in ~16 s), so a 1-hour
meeting takes roughly 30 minutes.

Note: `mcp<2` is required - the MCP Python SDK 2.x serves a newer protocol
than the OpenCode client accepts.

## Tools

- `transcribe(path, language="ms", timestamps=true, context="", vad=true, precise=false, backend="auto", diarize=true)`
  - audio file (mp3, m4a, wav, flac, ogg...) to text with segment timestamps
  - `backend`: `auto` (Gemini if a key is configured, else `fast` if the
    CT2 model exists, else `local`), `gemini` (cloud), `fast`
    (CTranslate2 int8, ~4x faster than `local`) or `local` (Mesolitica
    Whisper in transformers, supports `precise`)
  - `diarize` (Gemini only): speaker-labelled turns with `[mm:ss]`
    timestamps via `gemini-3.5-flash`; `false` = fastest plain text via
    `gemini-transcribe-1`
  - `speakers` (local/fast only): label segments via local pyannote
    diarization (slower, needs `HF_TOKEN`)
  - `context`: comma-separated names/terms to bias spelling
  - `vad`: Silero VAD - transcribes speech regions only
  - `precise`: the model's `<|transcribeprecise|>` word-level task
  - output ends with a **Review** section flagging rare words (possible
    mishearings) with suggested corrections (local backend only)- `pull_recordings(source="/sdcard/Download", dest="", pattern="*.mp3")`
  - pulls recordings from the connected Android phone over ADB into the
    project's `recordings` folder (or `dest`)
  - returns the pulled file paths, ready to feed to `transcribe`
- `make_minutes(transcript, title="", participants="", language="auto")`
  - Gemini-generated Markdown minutes (summary, key points, decisions,
    action items, open questions)
  - `participants="Speaker 1=Ali, Speaker 2=Siti"` relabels speakers first
- `save_meeting(title, transcript, minutes="", date="", tags="")`
  - stores a meeting in the local `library/` and indexes it (SQLite/BM25)
- `search_meetings(query, k=5)` - ranked passages from the library
- `ask_meetings(question, k=5)` - Gemini answer over the best passages,
  with sources; retries in Malay if an English query finds nothing
- `export_transcript(text, format="srt", out="")` - SRT / VTT / Markdown
  export (parses both local and Gemini timestamp lines)
- `make_mindmap(title, minutes, out="")` - interactive HTML mind map from
  minutes (open in a browser, print to PDF)
- `redact(text)` - masks emails, phone numbers, IC numbers, card and
  account numbers before sharing
- `diarize(path, num_speakers=0)` - who spoke when (local pyannote)

## Real-time streaming (prototype)

`realtime_server.py` transcribes live audio:

```sh
python realtime_server.py            # ws://0.0.0.0:8765
```

The recorder's **Live transcription** panel connects to it, streams mic
PCM while recording, and shows transcript lines as utterances end. On the
phone, set the URL to the PC's LAN address, e.g. `ws://192.168.1.20:8765`
(`localhost` would be the phone itself).

## Gemini key

`backend="gemini"` reads `GEMINI_API_KEY` from the environment or from
`mcp-server/.env`:

```
GEMINI_API_KEY=...
```

Without a key, `backend="auto"` stays local and `backend="gemini"` falls
back to local with a note.

## Registered in OpenCode

Global config `~/.config/opencode/opencode.json`:

```jsonc
"mcp": {
  "servers": {
    "malaysian-stt": {
      "type": "local",
      "command": ["python", "C:\\Projects\\meeting-minutes\\mcp-server\\server.py"],
      "cwd": "C:\\Projects\\meeting-minutes\\mcp-server"
    }
  }
}
```
