"""Benchmark the MCP transcription backends on real audio.

Usage:
  python benchmark.py --audio meeting.mp3 --backends fast,gemini --language ms --context "Ali, MCMC"

Writes a Markdown report (default benchmark-report.md next to this file)
with speed and simple quality heuristics (unique-word ratio, longest
repeated 3-gram) plus the full outputs for manual comparison.
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402


def metrics(text):
    words = re.findall(r"\w+", text.lower())
    n = len(words) or 1
    grams = {}
    for i in range(len(words) - 2):
        k = tuple(words[i:i + 3])
        grams[k] = grams.get(k, 0) + 1
    return {
        "words": len(words),
        "unique": len(set(words)) / n,
        "max3gram": max(grams.values()) if grams else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="+", required=True, help="audio files to test")
    ap.add_argument("--backends", default="fast,gemini", help="comma-separated: fast, local, gemini")
    ap.add_argument("--language", default="ms")
    ap.add_argument("--context", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    rows, details = [], []
    for path in args.audio:
        for b in backends:
            t0 = time.time()
            out = server.transcribe(path, language=args.language, context=args.context, backend=b)
            dt = time.time() - t0
            text = out.split("Transcript:", 1)[-1].strip() if "Transcript:" in out else out
            m = metrics(text)
            rows.append((os.path.basename(path), b, dt, m["words"], m["unique"], m["max3gram"]))
            details.append(f"### {os.path.basename(path)} - {b}\n\n```\n{out[:8000]}\n```\n")
            print(f"{os.path.basename(path):40s} {b:8s} {dt:7.1f}s "
                  f"words={m['words']:5d} uniq={m['unique']:.2f} max3gram={m['max3gram']}")

    report = ["# Transcription benchmark", "",
              "| file | backend | seconds | words | unique ratio | max 3-gram repeat |",
              "|---|---|---|---|---|---|"]
    for name, b, dt, w, u, r in rows:
        report.append(f"| {name} | {b} | {dt:.1f} | {w} | {u:.2f} | {r} |")
    report.append("")
    report.extend(details)

    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark-report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("\nreport:", out_path)


if __name__ == "__main__":
    main()
