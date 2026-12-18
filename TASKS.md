# Task list - local meeting minutes pipeline

Updated 2026-12-17. Ordered by priority.

## P0 - Accuracy (the thing that decides if this is usable)

1. **Gemini Transcribe backend in the MCP** (`gemini-transcribe-1`)
   - Why: speaker diarization, 1,000-term vocabulary, context-aware correction,
     fast. Free tier available; ~$0.19/hour paid.
   - This is the only path that fixes ungrammatical output like
     "Encik nak keberapa?" -> "Encik anak ke berapa?".
   - Keep Mesolitica as the offline fallback.
   - Status: done and tested. Diarization works via `gemini-3.5-flash`
     (`diarize=true`, Speaker N [mm:ss] lines); `gemini-transcribe-1` is
     the fast plain-text option. Key in `mcp-server/.env`.

2. **LLM post-pass on local transcripts** (context + grammar repair)
   - Why: Whisper has no grammar reasoning. Feed the transcript + participant
     names + surrounding lines to an LLM and ask it to fix only clear
     mishearings, keeping timestamps.
   - Works with Gemini or a local LLM; do after (1) if (1) is adopted.

## P1 - Speed and friction

3. **CTranslate2 int8 conversion of the Mesolitica model** (faster-whisper)
   - Why: CPU fp32 is ~0.5x realtime; int8 usually gives a 4-8x speedup.
   - Status: done - `models/malaysian-turbo-ct2` (814 MB int8), used by
     `backend="fast"`: ~4x faster than transformers on the same audio,
     same text. faster-whisper's bundled VAD is disabled (it ate the whole
     noisy slice); our own Silero regions stay available for `local`.

4. **Auto-ingest from phone** (`pull_recordings`)
   - Why: the phone recorder is intentionally dumb. One tool call should pull
     new MP3s over ADB, name them by date, and queue them for transcription.
   - Status: done - `pull_recordings(source, dest, pattern)` pulls matching
     files into `recordings/`.

5. **Benchmark harness** on real recordings
   - Why: decides Mesolitica vs stock turbo vs Gemini with data instead of
     guessing; tracks WER and speed after each change.

## P2 - Meeting assistant features

6. **Speaker-name correction loop**
   - Why: relabel speakers after the fact ("Speaker 2 is Ah Chan"); this was
     the step that made the Gemini session feel magic.
   - Status: done inside `make_minutes` via
     `participants="Speaker 1=Ali, Speaker 2=Siti"`.

7. **Minutes generator** (summary, decisions, action items, mind map JSON)
   - Why: the transcript is raw material; minutes are the deliverable.
   - Reuse the 1376 schema (content / summarize / mindJson / tags).
   - Status: `make_minutes` tool done (Gemini, Markdown minutes);
     mind-map JSON export still open.

8. **Meeting memory and search** (`ask_meetings`)
   - Why: becomes the most valuable feature over months.
   - Reuse Phone AI's BM25 design; optionally push minutes to
     `Documents/AI/meetings` on the phone for Phone AI to re-index.
   - Status: done - `save_meeting` / `search_meetings` / `ask_meetings`
     (SQLite + BM25, Gemini answers with sources). Phone sync still open.

9. **Local diarization** (pyannote / whisperX)
   - Why: speakers without cloud; only if Gemini backend is not used.
   - Status: done - pyannote 4.2 (`speaker-diarization-3.1`) with HF_TOKEN in
     `.env`; exposed as the `diarize` tool and `speakers=true` on the
     local/fast backends (labels each segment with its main speaker).

## P3 - Polish and big bets

10. **Export formats**: SRT / VTT / Markdown / mind-map PDF
    (mind.html + jsmind + jspdf are already recovered).
    - Status: done - `export_transcript` (SRT/VTT/MD) and `make_mindmap`
      (HTML mind map -> print to PDF).

11. **Glasses integration**: document pairing as HFP mic + A2DP speaker for
    the recorder (already verified working; no BLE service needed).
    - Status: done - `docs/glasses-integration.md`.

12. **Real-time streaming transcription** (chunked PCM over localhost from
    phone to PC) - the true local answer to the paid app; largest effort.
    - Status: prototype done - `realtime_server.py` (WebSocket, VAD
      segmentation, CT2 transcription) + "Live to PC" panel in the phone
      recorder. Tested from the laptop; a phone-to-PC LAN test is still
      needed (phone UI must point at the PC's LAN IP).

13. **Redaction pass** before any cloud call (names, numbers).
    - Status: done - `redact` tool (email/phone/IC/card/account).
