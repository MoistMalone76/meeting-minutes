"""Run the Manglish benchmark: transcribe each manifest clip with a backend
and compute WER/CER against the references.

Usage:
  python run_benchmark.py --backend gemini
  python run_benchmark.py --backend fast

Writes a Markdown report next to this file.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mcp-server"))
import server  # noqa: E402


def normalize(s):
    s = (s or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return [w for w in s.split() if w]


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    return edit_distance(r, h) / max(1, len(r))


def cer(ref, hyp):
    r = " ".join(normalize(ref))
    h = " ".join(normalize(hyp))
    return edit_distance(r, h) / max(1, len(r))


def transcript_of(output):
    """Pull just the text out of the MCP tool's formatted output."""
    if "Transcript:" in output:
        return output.split("Transcript:", 1)[1].strip()
    if output.startswith("File:"):
        parts = output.split("\n\n", 1)
        if len(parts) > 1:
            return parts[1].strip()
    return output.strip()


def run_command(cmd_template, audio_path):
    """Run any CLI that prints a transcript. {audio} is substituted (or the
    path is appended when the template has no placeholder)."""
    import subprocess

    cmd = cmd_template.replace("{audio}", audio_path) if "{audio}" in cmd_template else f"{cmd_template} {audio_path}"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gemini")
    ap.add_argument("--language", default="ms")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--manifest", default="manifest.jsonl")
    ap.add_argument("--command", default="",
                    help='test any external CLI instead, e.g. --command "my-stt {audio}"')
    args = ap.parse_args()

    with open(os.path.join(HERE, args.manifest), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        rows = rows[:args.limit]

    results = []
    for i, row in enumerate(rows, 1):
        t0 = time.time()
        if args.command:
            hyp = run_command(args.command, row["audio"])
        else:
            out = server.transcribe(row["audio"], language=args.language, backend=args.backend,
                                    timestamps=False, diarize=False)
            hyp = transcript_of(out)
        dt = time.time() - t0
        w = wer(row["reference"], hyp)
        c = cer(row["reference"], hyp)
        results.append({**row, "hypothesis": hyp, "wer": w, "cer": c, "seconds": dt})
        print(f"[{i}/{len(rows)}] wer={w:.2%} cer={c:.2%} {dt:5.1f}s  {row['id']}")

    mean_wer = sum(r["wer"] for r in results) / len(results)
    mean_cer = sum(r["cer"] for r in results) / len(results)
    total_s = sum(r["seconds"] for r in results)

    label = f"command `{args.command}`" if args.command else f"backend `{args.backend}`"
    report = [
        f"# Manglish benchmark - {label}",
        "",
        f"- clips: {len(results)} (source: synth-manglish, TTS)",
        f"- mean WER: **{mean_wer:.2%}**",
        f"- mean CER: {mean_cer:.2%}",
        f"- total time: {total_s:.0f}s",
        "",
        "| id | WER | CER | seconds | reference | hypothesis |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        ref = r["reference"].replace("|", "/")[:60]
        hyp = r["hypothesis"].replace("|", "/")[:60]
        report.append(f"| {r['id']} | {r['wer']:.0%} | {r['cer']:.0%} | {r['seconds']:.0f} | {ref} | {hyp} |")

    out_path = os.path.join(HERE, f"report-{args.backend if not args.command else 'command'}.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nmean WER {mean_wer:.2%} | mean CER {mean_cer:.2%}")
    print("report:", out_path)


if __name__ == "__main__":
    main()
