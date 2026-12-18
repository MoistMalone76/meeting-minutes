"""Build real Malaysian benchmark clips from a Malaysian-Emilia-v2 zip shard.

Matches the mp3 files in the downloaded zip against the parquet metadata,
picks clean segments, cuts them at their start/end, writes 16 kHz wav files
and a manifest-real.jsonl with {id, audio, reference, source, speaker}.

Usage: python make_manifest_real.py --zip <path to malaysian-podcast_processed-0-0.zip> --n 20
"""
import argparse
import io
import json
import os
import zipfile

import pyarrow.parquet as pq
import soundfile as sf
import soxr
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "emilia-podcast")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)

    # Metadata rows keyed by the mp3 basename.
    parquet = hf_hub_download("mesolitica/Malaysian-Emilia-v2",
                              "data/malaysian_podcast-00000-of-00001.parquet",
                              repo_type="dataset")
    table = pq.read_table(parquet)
    d = table.to_pydict()
    by_name = {}
    for i, fn in enumerate(d["audio_filename"]):
        by_name.setdefault(os.path.basename(fn), []).append(i)

    picked = []
    with zipfile.ZipFile(args.zip) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".mp3")]
        print(f"{len(names)} mp3 files in the zip")
        candidates = []
        for name in names:
            base = os.path.basename(name)
            for idx in by_name.get(base, []):
                text = (d["text"][idx] or "").strip()
                dur = d["end"][idx] - d["start"][idx]
                if not (4 <= len(text.split()) <= 40 and 2.0 <= dur <= 12.0):
                    continue
                if d["language"][idx] not in ("ms", "en"):
                    continue
                candidates.append((d["dnsmos"][idx], name, idx, text, dur))
        candidates.sort(reverse=True)
        print(f"{len(candidates)} usable segments")

        for score, name, idx, text, dur in candidates:
            if len(picked) >= args.n:
                break
            out = os.path.join(DATA, f"emilia-{len(picked):03d}.wav")
            try:
                raw = z.read(name)
                audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                start = int(d["start"][idx] * sr)
                end = int(d["end"][idx] * sr)
                seg = audio[start:end]
                if len(seg) < sr * 1.0:
                    continue
                if sr != 16000:
                    seg = soxr.resample(seg, sr, 16000)
                sf.write(out, seg, 16000)
            except Exception as e:
                print("skip", name, e)
                continue
            picked.append({
                "id": f"emilia-{len(picked):03d}",
                "audio": out,
                "reference": text,
                "source": "emilia-podcast",
                "speaker": d["speaker"][idx],
                "dnsmos": round(score, 2),
            })

    mpath = os.path.join(HERE, "manifest-real.jsonl")
    with open(mpath, "w", encoding="utf-8") as f:
        for row in picked:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(picked)} clips -> {DATA}")
    print("manifest:", mpath)


if __name__ == "__main__":
    main()
