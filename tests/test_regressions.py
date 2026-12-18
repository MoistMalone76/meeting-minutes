"""Regression tests for the meeting-minutes MCP server and benchmark.

Run from the project root:  python -m pytest tests -q
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mcp-server"))
sys.path.insert(0, os.path.join(ROOT, "benchmark"))

import run_benchmark as bench  # noqa: E402
import server  # noqa: E402


# --- transcript parsing -------------------------------------------------

def test_parse_local_segments():
    segs = server._parse_segments("[ 90.38s - 91.86s] nak balik ke\n[ 92.00s - 93.50s] ada orang")
    assert len(segs) == 2
    assert segs[0][0] == pytest.approx(90.38)
    assert segs[0][1] == pytest.approx(91.86)
    assert segs[0][3] == "nak balik ke"


def test_parse_speaker_segments():
    segs = server._parse_segments("Speaker 1 [01:30]: Balik ke?\nSpeaker 2 [1:02:03]: lama")
    assert segs[0][0] == pytest.approx(90.0)
    assert segs[0][2] == "Speaker 1"
    assert segs[1][0] == pytest.approx(3723.0)


# --- exports ------------------------------------------------------------

def test_export_srt(tmp_path):
    out = tmp_path / "t.srt"
    res = server.export_transcript("Speaker 1 [01:30]: Balik ke?", format="srt", out=str(out))
    content = out.read_text(encoding="utf-8")
    assert res.startswith("Exported")
    assert "00:01:30,000 --> 00:01:35,000" in content
    assert "Speaker 1: Balik ke?" in content


def test_export_vtt(tmp_path):
    out = tmp_path / "t.vtt"
    server.export_transcript("[ 1.00s - 2.00s] hello", format="vtt", out=str(out))
    content = out.read_text(encoding="utf-8")
    assert content.startswith("WEBVTT")
    assert "00:00:01.000 --> 00:00:02.000" in content


def test_export_without_timestamps_fails(tmp_path):
    res = server.export_transcript("just words", out=str(tmp_path / "x.srt"))
    assert res.startswith("Error")


# --- redaction ----------------------------------------------------------

def test_redact_labels():
    res = server.redact(
        "email a@b.com phone 012-345 6789 IC 900101-14-5678 "
        "card 4111 1111 1111 1111 acct 1234567890123")
    for label in ("[EMAIL]", "[PHONE]", "[IC]", "[CARD]", "[ACCOUNT]"):
        assert label in res


# --- path sandbox -------------------------------------------------------

def test_safe_path_allows_project():
    p = os.path.join(ROOT, "recordings", "x.mp3")
    assert server._safe_path(p) == os.path.abspath(p)


def test_safe_path_blocks_system():
    with pytest.raises(ValueError):
        server._safe_path(r"C:\Windows\System32\drivers\etc\hosts")


# --- output cleanup -----------------------------------------------------

def test_is_filler():
    assert server.is_filler("呃呃呃呃呃呃")
    assert server.is_filler("...")
    assert not server.is_filler("hello world")


def test_tame_repetition():
    loop = "kita " + " ".join(["satu dua tiga"] * 6)
    assert server.tame_repetition(loop) == "kita satu dua tiga"
    assert server.tame_repetition("short text") == "short text"


# --- speaker labelling --------------------------------------------------

def test_label_speakers():
    segs = [(0.0, 5.0, "hi"), (5.0, 10.0, "yo")]
    turns = [(0.0, 6.0, "S0"), (6.0, 10.0, "S1")]
    out = server._label_speakers(segs, turns)
    assert out[0][2] == "Speaker 1: hi"
    assert out[1][2] == "Speaker 2: yo"


# --- rare-word review ---------------------------------------------------

def test_review_flags_nonsense():
    hits = server.review_words("mumpat", [], "ms")
    assert hits and hits[0][0] == "mumpat"


# --- meeting library ----------------------------------------------------

def test_library_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LIB_DIR", str(tmp_path))
    monkeypatch.setattr(server, "LIB_DB", str(tmp_path / "library.db"))
    res = server.save_meeting("Test meeting", "Speaker 1: kita bincang nombor empat.", date="2026-12-17")
    assert "Saved" in res
    hits = server._search("nombor")
    assert hits and hits[0][1] == "Test meeting"


# --- mind map -----------------------------------------------------------

def test_make_mindmap(tmp_path):
    out = tmp_path / "mind.html"
    res = server.make_mindmap("Demo", "# Topic A\n- one\n- two\n# Topic B\n- three", out=str(out))
    html = out.read_text(encoding="utf-8")
    assert res.startswith("Mind map written")
    assert "jsMind" in html and "Topic A" in html and "three" in html


# --- benchmark metrics --------------------------------------------------

def test_wer():
    assert bench.wer("a b c", "a b c") == 0.0
    assert bench.wer("a b c", "a x c") == pytest.approx(1 / 3)
    assert bench.wer("a b", "") == 1.0


def test_cer():
    assert bench.cer("abc", "abc") == 0.0
    assert bench.cer("abc", "abd") == pytest.approx(1 / 3)


def test_transcript_of():
    local = "File: x\nModel: y\n\nTranscript:\nhello world"
    assert bench.transcript_of(local) == "hello world"
    gemini = "File: x\nModel: z\n\nSpeaker 1 [00:01]: hai"
    assert bench.transcript_of(gemini) == "Speaker 1 [00:01]: hai"


def test_run_command_adapter():
    hyp = bench.run_command('python -c "print(123)" {audio}', "x.wav")
    assert hyp == "123"
