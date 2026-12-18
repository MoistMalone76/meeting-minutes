"""MCP server: Malaysian Whisper transcription.

Runs mesolitica/Malaysian-whisper-large-v3-turbo-v3 locally (CPU) and
exposes a `transcribe` tool over MCP stdio, so OpenCode can turn MP3
recordings into text.
"""

import difflib
import functools
import json
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import pipeline

from mcp.server.fastmcp import FastMCP

MODEL_ID = "mesolitica/Malaysian-whisper-large-v3-turbo-v3"
GEMINI_MODEL = "gemini-transcribe-1"
GEMINI_DIAR_MODEL = "gemini-3.5-flash"
CT2_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "malaysian-turbo-ct2")
TARGET_SR = 16000

_fw_model = None


def get_fw_model():
    """faster-whisper (CTranslate2 int8) - much faster than transformers on CPU."""
    global _fw_model
    if _fw_model is None:
        from faster_whisper import WhisperModel

        _fw_model = WhisperModel(CT2_MODEL_DIR, device="cpu", compute_type="int8")
    return _fw_model

# The model adds a custom <|transcribeprecise|> task for word-level output.
try:
    from transformers.models.whisper import tokenization_whisper

    if "transcribeprecise" not in tokenization_whisper.TASK_IDS:
        tokenization_whisper.TASK_IDS = list(tokenization_whisper.TASK_IDS) + ["transcribeprecise"]
except Exception:
    pass

mcp = FastMCP("malaysian-stt")

_pipe = None


def get_pipe():
    """Load the model once and reuse it across tool calls."""
    global _pipe
    if _pipe is None:
        _pipe = pipeline(
            "automatic-speech-recognition",
            model=MODEL_ID,
            device="cpu",
            dtype=torch.float32,
        )
    return _pipe


def decode_audio(path):
    """Decode any audio file to mono float32.

    soundfile covers mp3/wav/flac/ogg; PyAV (bundled FFmpeg) covers
    m4a/aac/opus/webm and everything else.
    """
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        return audio.mean(axis=1), sr
    except Exception:
        import av

        with av.open(path) as container:
            stream = next(s for s in container.streams if s.type == "audio")
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SR)
            chunks = []
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray())
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray())
        if not chunks:
            return np.zeros(0, dtype=np.float32), TARGET_SR
        return np.concatenate(chunks, axis=1).reshape(-1).astype(np.float32), TARGET_SR


@functools.lru_cache(maxsize=4)
def common_words(lang):
    from wordfreq import top_n_list

    return top_n_list(lang, 30000)


@functools.lru_cache(maxsize=1)
def glossary_terms():
    """Manglish glossary terms from library/manglish-glossary.txt."""
    terms = set()
    path = os.path.join(LIB_DIR, "manglish-glossary.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("=="):
                    continue
                term = line.lstrip("- ").split("(")[0].strip()
                if term:
                    terms.add(term.lower())
    return terms


def review_words(text, context_terms, language):
    """Flag words that look like mishearings: rare in Malay/English.

    Returns (word, suggestions) pairs. Suggestions come from the caller's
    context terms plus the most common words of each language.
    """
    try:
        from wordfreq import zipf_frequency
    except Exception:
        return []

    langs = ["ms", "en"]
    if language and language not in ("auto", "ms", "en"):
        langs.insert(0, language)

    words = re.findall(r"[A-Za-z\u00C0-\u00FF']+", text)
    seen = set()
    out = []
    for w in words:
        lw = w.lower()
        if lw in seen or len(lw) < 3:
            continue
        seen.add(lw)
        freq = max(zipf_frequency(lw, l) for l in langs)
        if freq < 2.0:
            candidates = {c.lower() for c in (context_terms or [])}
            candidates.update(glossary_terms())
            for l in langs:
                try:
                    candidates.update(common_words(l))
                except Exception:
                    pass
            close = difflib.get_close_matches(lw, list(candidates), n=3, cutoff=0.72)
            out.append((w, close))
    return out


_vad = None


def get_vad():
    global _vad
    if _vad is None:
        from silero_vad import load_silero_vad

        # ONNX backend: this torch build no longer ships torch.jit.load.
        _vad = load_silero_vad(onnx=True)
    return _vad


def speech_regions(x, sr):
    """Speech-only regions of the audio via Silero VAD."""
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(
        torch.from_numpy(x),
        get_vad(),
        sampling_rate=sr,
        threshold=0.5,
        min_speech_duration_ms=300,
        min_silence_duration_ms=500,
        speech_pad_ms=150,
    )
    return [(t["start"], t["end"]) for t in ts]


def tame_repetition(text):
    """Cut a segment at the point where a 3-word phrase starts looping."""
    words = text.split()
    if len(words) < 12:
        return text
    seen = {}
    for i in range(len(words) - 2):
        key = tuple(w.lower() for w in words[i:i + 3])
        if key in seen:
            return " ".join(words[:i])
        seen[key] = i
    return text


_FILLER_CHARS = set("呃嗯啊哦额唉呀哈唔")


def is_filler(text):
    """True for outputs like '呃呃呃…' or '嗯嗯嗯…' on non-speech audio."""
    core = [ch for ch in text if ch.isalnum()]
    if not core:
        return True
    if len(core) > 4 and len(set(core)) <= 1:
        return True
    return all(ch in _FILLER_CHARS for ch in core)


_gemini_client = None


def env_value(name):
    """Environment variable, falling back to mcp-server/.env."""
    val = os.environ.get(name)
    if val:
        return val
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.isfile(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(name + "="):
                    return line.split("=", 1)[1].strip()
    return None


def gemini_key():
    return env_value("GEMINI_API_KEY")


def get_gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai

        key = gemini_key()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (environment or mcp-server/.env)")
        _gemini_client = genai.Client(api_key=key)
    return _gemini_client


def gemini_transcribe(path, language, context_terms, diarize=True):
    """Transcribe with Gemini. Diarized output (speaker + timestamps) uses the
    general flash model; plain fast text uses the transcribe model."""
    import time as _time

    client = get_gemini()
    uploaded = client.files.upload(file=path)

    # The file may still be PROCESSING on the server side.
    deadline = _time.time() + 180
    while _time.time() < deadline:
        state = str(getattr(uploaded, "state", "") or "")
        if "PROCESSING" not in state.upper():
            break
        _time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)

    if diarize:
        model = GEMINI_DIAR_MODEL
        instructions = [
            "Transcribe this meeting with speaker diarization.",
            "Identify each distinct voice and output one line per speaker turn,",
            "formatted exactly as: Speaker N [mm:ss]: text.",
            "Keep the spoken words verbatim in their original language; do not summarize or translate.",
        ]
    else:
        model = GEMINI_MODEL
        instructions = [
            "Transcribe this recording verbatim. Do not summarize.",
            "Give each turn a [mm:ss] timestamp.",
        ]
    if language and language != "auto":
        names = {"ms": "Malay", "en": "English", "zh": "Mandarin", "ta": "Tamil"}
        instructions.append(f"The speech is mainly {names.get(language, language)}, possibly mixed with English. Keep the original words.")
    if context_terms:
        instructions.append("Known names and terms (spell them this way when they fit): " + ", ".join(context_terms) + ".")
    instructions.append("If a word is unclear, write your best guess; never invent extra content.")

    interaction = client.interactions.create(
        model=model,
        api_version="v1beta",
        input=[
            {"type": "audio", "uri": uploaded.uri, "mime_type": uploaded.mime_type},
            {"type": "text", "text": "\n".join(instructions)},
        ],
    )
    return (getattr(interaction, "output_text", None) or "").strip()


def _allowed_dirs():
    dirs = [
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # project root
        os.path.abspath(os.environ.get("TEMP") or "/tmp"),
        os.path.join(os.path.expanduser("~"), "Downloads"),
    ]
    extra = os.environ.get("STT_ALLOWED_DIRS")
    if extra:
        dirs += [p for p in extra.split(os.pathsep) if p.strip()]
    return [os.path.abspath(d) for d in dirs]


def _safe_path(path):
    """Restrict file access to the project, temp and Downloads (plus
    STT_ALLOWED_DIRS). Keeps the MCP from reading arbitrary files."""
    p = os.path.abspath(path)
    for d in _allowed_dirs():
        try:
            if os.path.commonpath([p, d]) == d:
                return p
        except ValueError:
            continue
    raise ValueError(f"path not allowed: {path} (allowed roots: {', '.join(_allowed_dirs())})")


@mcp.tool()
def transcribe(
    path: str,
    language: str = "ms",
    timestamps: bool = True,
    context: str = "",
    vad: bool = True,
    precise: bool = False,
    backend: str = "auto",
    diarize: bool = True,
    speakers: bool = False,
) -> str:
    """Transcribe an audio file (mp3, m4a, wav, flac, ogg...) to text.

    Args:
        path: Absolute or workspace-relative path to the audio file.
        language: Language hint - "ms" (default, best for Malay/Manglish),
            "en", "zh", "ta", or "auto" for detection.
        timestamps: Include segment timestamps in the output.
        context: Names or terms to bias spelling, comma-separated
            (e.g. "Ali, cubaan, MCMC, Petaling Jaya").
        vad: Use Silero VAD to transcribe speech regions only (skips
            silence and noise, which Whisper would otherwise hallucinate on).
        precise: Use the model's <|transcribeprecise|> task for
            word-level timestamps (slower, more segments).
        backend: "auto" (Gemini if an API key is configured, else the fast
            local model, else Mesolitica Whisper in transformers), "gemini"
            (cloud), "fast" (CT2 int8 local, ~4x faster than "local") or
            "local" (offline Mesolitica Whisper on this machine).
        diarize: With the Gemini backend, label speakers and timestamps
            (gemini-3.5-flash). False = fastest plain text
            (gemini-transcribe-1).
        speakers: With local/fast backends, label segments with speakers
            using local pyannote diarization (slower; needs HF_TOKEN).
    """
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"
    try:
        path = _safe_path(path)
    except ValueError as e:
        return f"Error: {e}"

    context_terms = [c.strip() for c in context.split(",") if c.strip()]

    backend = (backend or "auto").lower()
    if backend == "auto":
        if gemini_key():
            backend = "gemini"
        elif os.path.isdir(CT2_MODEL_DIR):
            backend = "fast"
        else:
            backend = "local"
    note = ""
    if backend == "gemini":
        try:
            gtext = gemini_transcribe(path, language, context_terms, diarize)
            if gtext:
                gmodel = GEMINI_DIAR_MODEL if diarize else GEMINI_MODEL
                return f"File: {path}\nModel: {gmodel}\n\n{gtext}"
            note = "Gemini returned an empty transcript; fell back to local.\n\n"
        except Exception as e:
            note = f"Gemini failed ({e}); fell back to local.\n\n"

    audio, sr = decode_audio(path)
    if sr != TARGET_SR:
        audio = soxr.resample(audio, sr, TARGET_SR)
    total_s = len(audio) / TARGET_SR
    if total_s < 0.5:
        return "Error: audio is shorter than 0.5 seconds."

    turns = None
    if speakers:
        try:
            turns = _diarize_turns(audio)
        except Exception:
            turns = None

    if backend == "fast" and os.path.isdir(CT2_MODEL_DIR):
        m = get_fw_model()
        seg_it, _info = m.transcribe(
            audio,
            language=None if language == "auto" else language,
            initial_prompt=("Nama dan istilah: " + ", ".join(context_terms)) if context_terms else None,
            vad_filter=False,
            beam_size=5,
        )
        clean = []
        for s in seg_it:
            t = tame_repetition(s.text.strip())
            if not t or is_filler(t):
                continue
            clean.append((s.start, s.end, t))
        if turns:
            clean = _label_speakers(clean, turns)
        text = " ".join(t for _, _, t in clean)
        out = [f"File: {path}", f"Model: {MODEL_ID} (CT2 int8)", f"Duration: {total_s:.1f}s"]
        if timestamps:
            out.append("Segments:")
            for c0, c1, t in clean:
                out.append(f"[{c0:7.2f}s - {c1:7.2f}s] {t}")
        out += ["", "Transcript:", text]
        suspects = review_words(text, context_terms, language)
        if suspects:
            out.append("")
            out.append("Review (rare words - possible mishearings):")
            for w, close in suspects:
                hint = f" -> did you mean: {', '.join(close)}?" if close else ""
                out.append(f"- {w}{hint}")
        return note + "\n".join(out)

    if vad:
        try:
            regions = speech_regions(audio, TARGET_SR)
        except Exception:
            regions = []
        if not regions:
            regions = [(0, len(audio))]
    else:
        regions = [(0, len(audio))]

    min_len = int(TARGET_SR * 0.4)
    ms = 300
    regions = [(s, e) for s, e in regions if e - s >= min_len]
    # Merge regions separated by short gaps so the model sees continuous speech.
    merged = []
    for s, e in regions:
        if merged and s - merged[-1][1] < ms * 16:  # < 0.3 s gap
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    regions = merged
    speech_s = sum(e - s for s, e in regions) / TARGET_SR

    generate_kwargs = {"task": "transcribeprecise" if precise else "transcribe"}
    generate_kwargs["no_repeat_ngram_size"] = 3
    generate_kwargs["temperature"] = 0.0
    if language and language != "auto":
        generate_kwargs["language"] = language
    if context_terms:
        prompt = "Names and terms: " + ", ".join(context_terms) + "."
        try:
            ids = get_pipe().tokenizer.get_prompt_ids(prompt)
            generate_kwargs["prompt_ids"] = torch.tensor([int(i) for i in ids], dtype=torch.long)
        except Exception:
            pass

    pipe = get_pipe()
    segs = []

    def collect(result, start, end):
        txt = (result.get("text") or "").strip()
        if not txt:
            return
        chunks = result.get("chunks") or []
        base = start / TARGET_SR
        if chunks:
            for c in chunks:
                ts = c.get("timestamp") or (None, None)
                c0 = (ts[0] if ts[0] is not None else 0) + base
                c1 = (ts[1] if ts[1] is not None else c0) + base
                t = (c.get("text") or "").strip()
                if t:
                    segs.append((c0, c1, t))
        else:
            segs.append((base, end / TARGET_SR, txt))

    ts_kwargs = {"return_timestamps": True} if timestamps else {}
    short = [(s, e) for s, e in regions if e - s <= 30 * TARGET_SR]
    long_ = [(s, e) for s, e in regions if e - s > 30 * TARGET_SR]

    # Batch the short speech regions: one model call for several clips.
    BATCH = 8
    for i in range(0, len(short), BATCH):
        batch = short[i:i + BATCH]
        arrays = [audio[s:e] for s, e in batch]
        longest = max(e - s for s, e in batch) / TARGET_SR
        gk = dict(generate_kwargs)
        gk["max_new_tokens"] = max(24, min(224, int(longest * 8) + 8))
        results = pipe(arrays, batch_size=len(arrays), generate_kwargs=gk, **ts_kwargs)
        if isinstance(results, dict):
            results = [results]
        for (start, end), result in zip(batch, results):
            collect(result, start, end)

    # Long merged regions still need chunking.
    for start, end in long_:
        result = pipe(
            audio[start:end],
            generate_kwargs=generate_kwargs,
            chunk_length_s=30,
            stride_length_s=5,
            **ts_kwargs,
        )
        collect(result, start, end)

    # Clean up: drop filler hallucinations and consecutive duplicates,
    # keep timestamps monotonic.
    clean = []
    for c0, c1, t in segs:
        t = tame_repetition(t)
        if not t or is_filler(t):
            continue
        if clean and clean[-1][2] == t:
            continue
        if clean and c0 < clean[-1][0]:
            c0 = clean[-1][0]
        if c1 < c0:
            c1 = c0
        clean.append((c0, c1, t))

    if turns:
        clean = _label_speakers(clean, turns)
    text = " ".join(t for _, _, t in clean)

    out = [
        f"File: {path}",
        f"Model: {MODEL_ID}",
        f"Duration: {total_s:.1f}s (speech: {speech_s:.1f}s in {len(regions)} regions)",
    ]
    if timestamps:
        out.append("Segments:")
        for c0, c1, t in clean:
            out.append(f"[{c0:7.2f}s - {c1:7.2f}s] {t}")
    out.append("")
    out.append("Transcript:")
    out.append(text)

    suspects = review_words(text, context_terms, language)
    if suspects:
        out.append("")
        out.append("Review (rare words - possible mishearings):")
        for w, close in suspects:
            hint = f" -> did you mean: {', '.join(close)}?" if close else ""
            out.append(f"- {w}{hint}")
    return note + "\n".join(out)


def hf_token():
    return env_value("HF_TOKEN")


_diarizer = None


def get_diarizer():
    global _diarizer
    if _diarizer is None:
        tok = hf_token()
        if not tok:
            raise RuntimeError("HF_TOKEN is not set (environment or mcp-server/.env)")
        from pyannote.audio import Pipeline

        _diarizer = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=tok)
    return _diarizer


def _diarize_turns(audio):
    """Speaker turns [(start_s, end_s, speaker)] for 16 kHz mono audio."""
    pipe = get_diarizer()
    wave = torch.from_numpy(audio).unsqueeze(0)
    out = pipe({"waveform": wave, "sample_rate": TARGET_SR})
    ann = getattr(out, "speaker_diarization", out)
    return [(turn.start, turn.end, spk) for turn, _, spk in ann.itertracks(yield_label=True)]


def _label_speakers(segs, turns):
    """Prefix each segment with the speaker that overlaps it most."""
    labels = {}
    out = []
    for c0, c1, t in segs:
        best, best_ov = None, 0.0
        for s, e, spk in turns:
            ov = max(0.0, min(c1, e) - max(c0, s))
            if ov > best_ov:
                best_ov, best = ov, spk
        if best:
            if best not in labels:
                labels[best] = f"Speaker {len(labels) + 1}"
            t = f"{labels[best]}: {t}"
        out.append((c0, c1, t))
    return out


@mcp.tool()
def diarize(path: str, num_speakers: int = 0) -> str:
    """Identify who spoke when in an audio file (local pyannote).

    Args:
        path: Audio file path.
        num_speakers: 0 = detect automatically, or the expected count.
    """
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"
    try:
        path = _safe_path(path)
    except ValueError as e:
        return f"Error: {e}"
    audio, sr = decode_audio(path)
    if sr != TARGET_SR:
        audio = soxr.resample(audio, sr, TARGET_SR)
    turns = _diarize_turns(audio)
    if not turns:
        return "No speech detected."
    labels = {}
    lines = []
    for s, e, spk in turns:
        if spk not in labels:
            labels[spk] = f"Speaker {len(labels) + 1}"
        lines.append(f"[{s:7.2f}s - {e:7.2f}s] {labels[spk]}")
    return "\n".join(lines)


@mcp.tool()
def make_minutes(
    transcript: str,
    title: str = "",
    participants: str = "",
    language: str = "auto",
) -> str:
    """Turn a (diarized) transcript into meeting minutes using Gemini.

    Args:
        transcript: The transcript text, or a path to a .txt/.md file.
        title: Meeting title (optional).
        participants: Speaker fixes, comma-separated, e.g.
            "Speaker 1=Ali, Speaker 2=Siti".
        language: Output language, e.g. "ms", "en", or "auto" (match the
            transcript).
    """
    text = transcript
    if os.path.isfile(transcript):
        with open(transcript, encoding="utf-8", errors="replace") as f:
            text = f.read()
    text = text.strip()
    if not text:
        return "Error: empty transcript."

    # Apply the speaker mapping ("Speaker 1=Ali").
    mapping = []
    for pair in participants.split(","):
        if "=" in pair:
            old, new = pair.split("=", 1)
            old, new = old.strip(), new.strip()
            if old and new:
                text = re.sub(rf"\b{re.escape(old)}\b", new, text)
                mapping.append(f"{old} is {new}")

    instructions = [
        "You are a meeting-minutes assistant. From the transcript, write concise minutes in Markdown:",
        "- **Summary** (2-3 sentences)",
        "- **Key points** (bullets)",
        "- **Decisions** (bullets; 'none' if none)",
        "- **Action items** (bullets with owner and due date only if stated)",
        "- **Open questions** (bullets; 'none' if none)",
        "Do not invent facts. Quote numbers and names exactly as spoken.",
    ]
    if title:
        instructions.append(f"Meeting title: {title}.")
    if mapping:
        instructions.append("Speaker identities: " + "; ".join(mapping) + ".")
    if language and language != "auto":
        instructions.append(f"Write the minutes in language code '{language}'.")
    else:
        instructions.append("Write the minutes in the main language of the transcript.")

    client = get_gemini()
    interaction = client.interactions.create(
        model=GEMINI_DIAR_MODEL,
        api_version="v1beta",
        input=[{"type": "text", "text": "\n".join(instructions) + "\n\nTRANSCRIPT:\n" + text}],
    )
    minutes = (getattr(interaction, "output_text", None) or "").strip()
    if not minutes:
        return "Error: Gemini returned no minutes."
    header = f"# Minutes{' - ' + title if title else ''}\n\n"
    return header + minutes


LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "library")
LIB_DB = os.path.join(LIB_DIR, "library.db")

_STOP = set("""the a an and or of to in on for is are was were it this that with as at by be from
what why how when which who do does did yang dan untuk dengan ini itu apa kenapa macam mana bila saya aku kau awak
kita kami ada tak tidak boleh dah nak lah pun tu ni ke di""".split())


def _lib():
    import sqlite3

    os.makedirs(LIB_DIR, exist_ok=True)
    db = sqlite3.connect(LIB_DB)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS meetings(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT UNIQUE, title TEXT, date TEXT, tags TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_id INTEGER, seq INTEGER, text TEXT);
        CREATE INDEX IF NOT EXISTS idx_chunks_meeting ON chunks(meeting_id);
    """)
    return db


def _tokens(s):
    return [w for w in re.findall(r"\w+", (s or "").lower()) if len(w) >= 2 and w not in _STOP]


def _search(query, k=5):
    """BM25 over stored meeting chunks. Returns [(score, title, path, seq, text)]."""
    import math

    terms = _tokens(query)
    if not terms:
        return []
    db = _lib()
    rows = db.execute("SELECT c.id, c.seq, c.text, m.title, m.path FROM chunks c JOIN meetings m ON m.id = c.meeting_id").fetchall()
    db.close()
    if not rows:
        return []
    docs = [(cid, seq, text, title, path, _tokens(text)) for cid, seq, text, title, path in rows]
    n = len(docs)
    avg = sum(len(d[5]) for d in docs) / n
    df = {}
    for t in terms:
        df[t] = sum(1 for d in docs if t in d[5])
    scored = []
    k1, b = 1.2, 0.75
    for cid, seq, text, title, path, toks in docs:
        tf = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        score = 0.0
        for t in terms:
            if tf.get(t) and df[t]:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * (tf[t] * (k1 + 1)) / (tf[t] + k1 * (1 - b + b * len(toks) / avg))
        if score > 0:
            scored.append((score, title, path, seq, text))
    scored.sort(reverse=True)
    return scored[:k]


@mcp.tool()
def save_meeting(title: str, transcript: str, minutes: str = "", date: str = "", tags: str = "") -> str:
    """Save a meeting transcript/minutes into the local meeting library.

    Args:
        title: Meeting title.
        transcript: Transcript text (or a path to a .txt/.md file).
        minutes: Optional minutes text.
        date: YYYY-MM-DD (default today).
        tags: Comma-separated tags.
    """
    import datetime

    text = transcript
    if os.path.isfile(transcript):
        with open(transcript, encoding="utf-8", errors="replace") as f:
            text = f.read()
    if not text.strip():
        return "Error: empty transcript."
    date = date or datetime.date.today().isoformat()
    slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-") or "meeting"
    path = os.path.join(LIB_DIR, f"{date}-{slug}.md")
    os.makedirs(LIB_DIR, exist_ok=True)
    body = f"# {title}\n\nDate: {date}\nTags: {tags}\n\n"
    if minutes.strip():
        body += f"## Minutes\n\n{minutes.strip()}\n\n"
    body += f"## Transcript\n\n{text.strip()}\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)

    db = _lib()
    import time
    cur = db.execute("INSERT INTO meetings(path, title, date, tags, created) VALUES(?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET title=excluded.title, tags=excluded.tags, date=excluded.date",
                     (path, title, date, tags, time.time()))
    mid = cur.lastrowid or db.execute("SELECT id FROM meetings WHERE path=?", (path,)).fetchone()[0]
    db.execute("DELETE FROM chunks WHERE meeting_id=?", (mid,))
    full = (minutes or "") + "\n" + text
    seq = 0
    for i in range(0, len(full), 1200):
        db.execute("INSERT INTO chunks(meeting_id, seq, text) VALUES(?,?,?)", (mid, seq, full[i:i + 1200]))
        seq += 1
    db.commit()
    db.close()
    return f"Saved: {path} ({seq} chunks indexed)"


@mcp.tool()
def search_meetings(query: str, k: int = 5) -> str:
    """Search saved meeting transcripts and minutes.

    Args:
        query: Words to search for.
        k: Maximum number of hits.
    """
    hits = _search(query, k)
    if not hits:
        return "No matching meetings."
    out = []
    for score, title, path, seq, text in hits:
        snippet = re.sub(r"\s+", " ", text)[:280]
        out.append(f"[{score:.1f}] {title} ({os.path.basename(path)}, chunk {seq})\n    {snippet}")
    return "\n\n".join(out)


@mcp.tool()
def ask_meetings(question: str, k: int = 5) -> str:
    """Answer a question using the saved meeting library (Gemini).

    Args:
        question: Natural-language question about past meetings.
        k: Number of transcript passages to give the model.
    """
    hits = _search(question, k)
    if not hits:
        # Cross-language miss (e.g. English question, Malay transcript):
        # translate the query once and retry.
        try:
            tr = get_gemini().interactions.create(
                model=GEMINI_DIAR_MODEL,
                api_version="v1beta",
                input=[{"type": "text", "text":
                        "Translate this search query into Malay. Reply with the translation only:\n"
                        + question}],
            )
            translated = (getattr(tr, "output_text", "") or "").strip()
            if translated:
                hits = _search(translated, k)
        except Exception:
            pass
    if not hits:
        return "No matching meetings in the library."
    context = "\n\n".join(
        f"[{i+1}] {title} ({os.path.basename(path)}):\n{text}" for i, (score, title, path, seq, text) in enumerate(hits)
    )
    client = get_gemini()
    interaction = client.interactions.create(
        model=GEMINI_DIAR_MODEL,
        api_version="v1beta",
        input=[{"type": "text", "text":
                "Answer the question using only the meeting passages below. "
                "Cite passages as [1], [2]. If the answer is not there, say so.\n\n"
                f"Question: {question}\n\nPassages:\n{context}"}],
    )
    answer = (getattr(interaction, "output_text", None) or "").strip()
    sources = "\n".join(f"[{i+1}] {title} - {os.path.basename(path)}" for i, (score, title, path, seq, text) in enumerate(hits))
    return f"{answer}\n\nSources:\n{sources}" if answer else "Gemini returned no answer."


_LINE_LOCAL = re.compile(r"^\s*\[\s*([\d.]+)s\s*-\s*([\d.]+)s\s*\]\s*(.*)$")
_LINE_SPEAKER = re.compile(r"^\s*(?:Speaker\s*(\d+)\s*)?\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]\s*:?\s*(.*)$")


def _parse_segments(text):
    """Extract (start_s, end_s, speaker, text) from local or Gemini output."""
    segs = []
    for line in text.splitlines():
        m = _LINE_LOCAL.match(line)
        if m:
            segs.append((float(m.group(1)), float(m.group(2)), None, m.group(3).strip()))
            continue
        m = _LINE_SPEAKER.match(line)
        if m:
            spk, a, b, c, txt = m.groups()
            if c:
                start = int(a) * 3600 + int(b) * 60 + int(c)
            else:
                start = int(a) * 60 + int(b)
            segs.append((float(start), None, f"Speaker {spk}" if spk else None, txt.strip()))
    return segs


def _fmt_srt_time(seconds, sep=","):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@mcp.tool()
def export_transcript(text: str, format: str = "srt", out: str = "") -> str:
    """Export a transcript to SRT/VTT/Markdown.

    Args:
        text: Transcript text (or a path to a .txt/.md file). Lines like
            "[12.34s - 15.00s] text" or "Speaker 1 [01:30]: text" are parsed.
        format: "srt", "vtt" or "md".
        out: Output path. Empty = library/exports/<date>-transcript.<ext>.
    """
    import datetime

    body = text
    if os.path.isfile(text):
        with open(text, encoding="utf-8", errors="replace") as f:
            body = f.read()

    if format == "md":
        content = body.strip() + "\n"
    else:
        segs = _parse_segments(body)
        if not segs:
            return "Error: no timestamped lines found (expected '[12.34s - 15.00s] ...' or 'Speaker 1 [01:30]: ...')."
        blocks = []
        prev_end = 0.0
        for i, (start, end, spk, txt) in enumerate(segs, 1):
            if end is None or end <= start:
                end = start + 5.0
            start = max(start, prev_end)
            end = max(end, start + 0.3)
            prev_end = end
            label = f"{spk}: {txt}" if spk else txt
            if format == "vtt":
                blocks.append(f"{_fmt_srt_time(start, '.')} --> {_fmt_srt_time(end, '.')}\n{label}")
            else:
                blocks.append(f"{i}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n{label}")
        content = ("WEBVTT\n\n" if format == "vtt" else "") + "\n\n".join(blocks) + "\n"

    if not out:
        exports = os.path.join(LIB_DIR, "exports")
        os.makedirs(exports, exist_ok=True)
        out = os.path.join(exports, f"{datetime.date.today().isoformat()}-transcript.{format}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(content)
    head = "\n".join(content.splitlines()[:8])
    return f"Exported: {out}\n\n{head}"


@mcp.tool()
def make_mindmap(title: str, minutes: str, out: str = "") -> str:
    """Build an interactive mind map (HTML) from minutes text.

    Args:
        title: Root topic.
        minutes: Markdown minutes (or a path to a .md file). Headings become
            branches, bullets become leaves.
        out: Output HTML path. Empty = library/exports/mindmap-<slug>.html.
    """
    body = minutes
    if os.path.isfile(minutes):
        with open(minutes, encoding="utf-8", errors="replace") as f:
            body = f.read()

    counter = [0]

    def node(topic):
        counter[0] += 1
        return {"id": f"n{counter[0]}", "topic": topic[:90], "children": []}

    root = node(title)
    stack = [(0, root)]
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            topic = stripped.lstrip("#").strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent = stack[-1][1] if stack else root
            child = node(topic)
            parent["children"].append(child)
            stack.append((level, child))
        elif stripped.startswith(("-", "*")) and not stripped.startswith("**"):
            parent = stack[-1][1] if stack else root
            parent["children"].append(node(stripped.lstrip("-* ").strip()))

    mind = {
        "meta": {"name": title, "author": "meeting-minutes", "version": "1.0"},
        "format": "node_tree",
        "data": root,
    }

    here = os.path.dirname(os.path.abspath(__file__))
    assets = os.path.join(here, "..", "assets")
    with open(os.path.join(assets, "jsmind.js"), encoding="utf-8") as f:
        jsmind_js = f.read()
    with open(os.path.join(assets, "jsmind.css"), encoding="utf-8") as f:
        jsmind_css = f.read()

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>{jsmind_css}
body{{font-family:system-ui,sans-serif;margin:0;background:#f6f7f5}}
#toolbar{{padding:10px;display:flex;gap:8px}}
#map{{width:100%;height:calc(100vh - 56px)}}
button{{padding:8px 14px;border-radius:6px;border:1px solid #ccc;background:#fff;cursor:pointer}}
@media print{{#toolbar{{display:none}}#map{{height:100vh}}}}
</style></head>
<body>
<div id="toolbar"><button onclick="window.print()">Print / Save as PDF</button></div>
<div id="map"></div>
<script>{jsmind_js}</script>
<script>
const mind = {json.dumps(mind)};
const jm = new jsMind({{ container: document.getElementById('map'), theme: 'primary' }});
jm.show(mind);
jm.expand_all();
</script>
</body></html>
"""

    if not out:
        slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-") or "mindmap"
        exports = os.path.join(LIB_DIR, "exports")
        os.makedirs(exports, exist_ok=True)
        out = os.path.join(exports, f"mindmap-{slug}.html")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return f"Mind map written: {out}\nOpen it in a browser; 'Print / Save as PDF' exports the PDF."


@mcp.tool()
def redact(text: str) -> str:
    """Mask emails, phone numbers, IC numbers, cards and account numbers.

    Args:
        text: Text to redact (or a path to a text file).
    """
    body = text
    if os.path.isfile(text):
        with open(text, encoding="utf-8", errors="replace") as f:
            body = f.read()
    patterns = [
        (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"),
        (r"\b(?:\+?60|0)1\d[- ]?\d{3,4}[- ]?\d{4}\b", "[PHONE]"),
        (r"\b\d{6}[- ]\d{2}[- ]\d{4}\b", "[IC]"),
        # card numbers: grouped in fours, or exactly 16 digits
        (r"\b(?:\d{4}[ -]){3}\d{4}\b", "[CARD]"),
        (r"\b\d{16}\b", "[CARD]"),
        (r"\b\d{10,15}\b", "[ACCOUNT]"),
    ]
    counts = {}
    out = body
    for pat, rep in patterns:
        out, n = re.subn(pat, rep, out)
        if n:
            counts[rep] = counts.get(rep, 0) + n
    summary = ", ".join(f"{k} x{v}" for k, v in counts.items()) or "nothing matched"
    return f"({summary})\n\n{out}"


def adb_path():
    import glob
    import shutil

    found = shutil.which("adb")
    if found:
        return found
    base = os.environ.get("LOCALAPPDATA", "")
    hits = glob.glob(os.path.join(base, "Microsoft", "WinGet", "Packages",
                                  "Google.PlatformTools*", "platform-tools", "adb.exe"))
    return hits[0] if hits else None


@mcp.tool()
def pull_recordings(source: str = "/sdcard/Download", dest: str = "", pattern: str = "*.mp3") -> str:
    """Pull recordings from the connected Android phone over ADB.

    Args:
        source: Folder on the phone (default /sdcard/Download).
        dest: Folder on this laptop. Empty = the project's recordings folder.
        pattern: Filename glob on the phone, e.g. "meeting-*.mp3".
    """
    import subprocess

    adb = adb_path()
    if not adb:
        return "Error: adb not found on this machine."
    if not dest:
        dest = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "..", "recordings"))
    os.makedirs(dest, exist_ok=True)

    listing = subprocess.run([adb, "shell", f"ls '{source}'/{pattern} 2>/dev/null"],
                             capture_output=True, text=True, timeout=60).stdout
    names = [n.strip() for n in listing.splitlines() if n.strip()]
    if not names:
        return f"No files matching {source}/{pattern} on the phone."

    pulled, skipped, failed = [], [], []
    for name in names:
        remote = name if name.startswith("/") else f"{source}/{name}"
        local = os.path.join(dest, os.path.basename(remote))
        size = subprocess.run([adb, "shell", f"stat -c %s '{remote}'"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
        if os.path.isfile(local) and size.isdigit() and os.path.getsize(local) == int(size):
            skipped.append(os.path.basename(remote))
            continue
        r = subprocess.run([adb, "pull", remote, local],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 0:
            pulled.append(local)
        else:
            failed.append(f"{remote}: {r.stderr.strip()[:120]}")

    out = []
    if pulled:
        out.append("Pulled:\n" + "\n".join(pulled))
    if skipped:
        out.append("Already up to date:\n" + "\n".join(skipped))
    if failed:
        out.append("Failed:\n" + "\n".join(failed))
    return "\n".join(out)


if __name__ == "__main__":
    mcp.run()