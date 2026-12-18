"""Build a Manglish ASR benchmark manifest from Synth-Manglish.

Downloads one parquet shard of emhaihsan/Synth-Manglish (CC-BY-4.0),
samples N clips, writes the audio as wav plus a manifest.jsonl of
{id, audio, reference, source}.

Usage: python make_manifest.py [--n 15]
"""
import argparse
import io
import json
import os

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "synth-manglish")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--shard", default="parquet/train-00000-of-00002.parquet")
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    path = hf_hub_download("emhaihsan/Synth-Manglish", args.shard, repo_type="dataset")
    pf = pq.ParquetFile(path)
    manifest = []
    for batch in pf.iter_batches(batch_size=args.n, columns=["file_name", "text", "audio"]):
        d = batch.to_pydict()
        for i in range(len(d["text"])):
            name = d["file_name"][i]
            ref = (d["text"][i] or "").strip()
            audio_bytes = d["audio"][i]["bytes"]
            try:
                audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
            except Exception as e:
                print("skip", name, e)
                continue
            out = os.path.join(DATA, os.path.splitext(name)[0] + ".wav")
            sf.write(out, audio.mean(axis=1), sr)
            manifest.append({"id": os.path.splitext(name)[0], "audio": out,
                             "reference": ref, "source": "synth-manglish"})
            if len(manifest) >= args.n:
                break
        if len(manifest) >= args.n:
            break

    mpath = os.path.join(HERE, "manifest.jsonl")
    with open(mpath, "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(manifest)} clips -> {DATA}")
    print("manifest:", mpath)


if __name__ == "__main__":
    main()
