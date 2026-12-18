# Manglish transcription benchmark

Measures ASR word error rate (WER) and character error rate (CER) on
Malaysian/Manglish audio with reference transcripts.

## Data sources

- **Synth-Manglish** (`emhaihsan/Synth-Manglish`, CC-BY-4.0) - 2,457
  synthesized Manglish clips with exact transcripts. Built by
  `make_manifest.py`.
- **Malaysian-Emilia-v2** (`mesolitica/Malaysian-Emilia-v2`,
  CC-BY-NC-4.0) - real Malaysian podcast speech with segment transcripts
  and speaker labels. Built by `make_manifest_real.py` from one 1.6 GB
  audio shard (the metadata parquet is fetched automatically).

## Setup

```sh
python -m pip install pyarrow soundfile soxr torch transformers google-genai huggingface_hub
```

## Run

```sh
# 1. build a manifest
python make_manifest.py --n 15

# 2. score a backend of the local MCP server
python run_benchmark.py --backend gemini
python run_benchmark.py --backend fast --manifest manifest-real.jsonl
```

## Test any other setup

Point `--command` at any CLI that prints a transcript to stdout. `{audio}`
is replaced with the clip path (if omitted, the path is appended):

```sh
python run_benchmark.py --command "my-stt --lang ms {audio}"
python run_benchmark.py --command "whisper-cli -m model.bin -f {audio}"
```

## Manifest format

One JSON object per line (`manifest.jsonl`):

```json
{"id": "clip-001", "audio": "C:\\path\\clip.wav", "reference": "the true words", "source": "synth-manglish"}
```

Add your own clips by appending rows with a `reference` transcript.

## Output

`report-<backend|command>.md` - mean WER/CER, per-clip table with
reference and hypothesis.

## Notes

- WER/CER are normalized (lowercase, punctuation removed).
- References for the podcast set come from Emilia's own pipeline, so
  they measure agreement with another ASR, not absolute truth.
- Synth-Manglish is TTS audio: it measures language handling, not real
  accents. Use real recordings for that.
