"""Real-time transcription server.

The recorder streams microphone PCM (Float32) over WebSocket; this server
runs Scicom's Tiny Malaysian STT (streaming zipformer, sherpa-onnx) and
sends partial text while you speak and a final line at each endpoint.

Protocol (JSON text frames for control, binary frames for audio):
  client -> {"type": "start", "sampleRate": 48000}
  client -> <binary Float32 PCM chunks>
  client -> {"type": "stop"}
  server -> {"type": "ready"}
         -> {"type": "partial", "text": ...}     (interim, while speaking)
         -> {"type": "line", "text": ...}        (finalized utterance)
         -> {"type": "done"}

Run:  python realtime_server.py [--host 0.0.0.0] [--port 8765] [--chunk 320ms]
"""
import argparse
import asyncio
import json
import os

import numpy as np
import soxr

import server as stt

SR = 16000
REPO = "Scicom-intl/Tiny-Malaysian-STT-Transducer"

_recognizers = {}


def get_recognizer(chunk="320ms"):
    if chunk not in _recognizers:
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        d = snapshot_download(REPO, allow_patterns=f"streaming/{chunk}/*") + f"/streaming/{chunk}"
        _recognizers[chunk] = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            joiner=f"{d}/joiner.int8.onnx",
            tokens=f"{d}/tokens.txt",
            num_threads=1,
            sample_rate=SR,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20,
        )
    return _recognizers[chunk]


def correct_utterance(samples, context=""):
    """Re-transcribe a finalized utterance with the accurate CT2 model."""
    if len(samples) < SR * 0.4:
        return ""
    try:
        m = stt.get_fw_model()
        # Pass recent lines as context: short Manglish fragments flip between
        # Malay and English, and the prompt keeps spelling/words consistent.
        segs, _ = m.transcribe(samples[-30 * SR:], vad_filter=False,
                              beam_size=5, condition_on_previous_text=False,
                              initial_prompt=context[-250:] or None)
        return " ".join(s.text.strip() for s in segs).strip()
    except Exception:
        return ""


async def handle(ws, chunk, final_model="ct2", token=""):
    rec = get_recognizer(chunk)
    stream = rec.create_stream()
    rate = None
    partial = ""
    utt_parts = []  # audio of the current utterance (list, to avoid O(n^2) copies)
    utt_len = 0
    recent = []  # last finalized lines, used as context for corrections

    def take_utt():
        nonlocal utt_parts, utt_len
        u = np.concatenate(utt_parts) if utt_parts else np.zeros(0, dtype=np.float32)
        utt_parts, utt_len = [], 0
        return u[-40 * SR:]
    try:
        async for msg in ws:
            if isinstance(msg, str):
                cmd = json.loads(msg)
                kind = cmd.get("type")
                if kind == "start":
                    if token and cmd.get("token") != token:
                        await ws.send(json.dumps({"type": "error", "text": "unauthorized: wrong server password"}))
                        await ws.close()
                        return
                    rate = int(cmd.get("sampleRate") or 48000)
                    rec.reset(stream)
                    partial = ""
                    utt_parts, utt_len = [], 0
                    recent = []
                    await ws.send(json.dumps({"type": "ready"}))
                elif kind == "stop":
                    # flush the model's look-ahead
                    stream.accept_waveform(SR, np.zeros(int(0.66 * SR), np.float32))
                    stream.input_finished()
                    while rec.is_ready(stream):
                        rec.decode_stream(stream)
                    text = rec.get_result(stream)
                    u = take_utt()
                    if final_model != "none" and u.size:
                        text = (await asyncio.to_thread(correct_utterance, u, " ".join(recent))) or text
                    if text:
                        await ws.send(json.dumps({"type": "line", "text": text}))
                    stream = rec.create_stream()
                    partial = ""
                    await ws.send(json.dumps({"type": "done"}))
                continue

            pcm = np.frombuffer(msg, dtype=np.float32)
            if rate and rate != SR:
                pcm = soxr.resample(pcm, rate, SR)
            utt_parts.append(pcm)
            utt_len += pcm.size
            if utt_len > 60 * SR:  # keep only the last minute
                joined = np.concatenate(utt_parts)[-40 * SR:]
                utt_parts, utt_len = [joined], joined.size
            stream.accept_waveform(SR, pcm)
            while rec.is_ready(stream):
                rec.decode_stream(stream)

            text = rec.get_result(stream)
            if text and text != partial:
                partial = text
                await ws.send(json.dumps({"type": "partial", "text": text}))
            if rec.is_endpoint(stream):
                final = text
                u = take_utt()
                if final_model != "none" and u.size:
                    final = (await asyncio.to_thread(correct_utterance, u, " ".join(recent))) or text
                if final:
                    recent = (recent + [final])[-3:]
                    await ws.send(json.dumps({"type": "line", "text": final}))
                partial = ""
                rec.reset(stream)
    except Exception as e:  # a bad connection should not kill the server
        import traceback
        traceback.print_exc()
        try:
            await ws.send(json.dumps({"type": "error", "text": str(e)[:300]}))
        except Exception:
            pass


async def main():
    import websockets

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--chunk", default="320ms", choices=["160ms", "320ms", "640ms"])
    ap.add_argument("--final-model", default="ct2", choices=["ct2", "none"],
                    help="ct2: re-transcribe each finalized utterance with the accurate local model")
    ap.add_argument("--token", default=os.environ.get("RT_TOKEN", ""),
                    help="shared password clients must send (also RT_TOKEN env)")
    args = ap.parse_args()
    get_recognizer(args.chunk)  # warm up before accepting connections
    if args.final_model == "ct2":
        stt.get_fw_model()  # avoid a multi-second stall on the first correction
    print(f"real-time transcription on ws://{args.host}:{args.port} (chunk {args.chunk}, final {args.final_model}, auth {'on' if args.token else 'off'})")
    async with websockets.serve(lambda ws: handle(ws, args.chunk, args.final_model, args.token), args.host, args.port,
                                max_size=8 * 1024 * 1024):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
