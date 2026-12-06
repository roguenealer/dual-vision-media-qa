#!/usr/bin/env python3
"""
Decoded-MP4 Audio & AI Vocal-Glitch Auditor ($0 local).
Decodes the ACTUAL embedded audio track straight from the final exported MP4 (never intermediate WAVs),
binds all results to the MP4's SHA-256 export hash, splits it into overlapping 35s listening chunks,
runs EBUR128 + vocal-tail consonant/re-entry glitch heuristics, and generates a mandatory
Blind-Transcription Listening Checklist (listen & transcribe BEFORE reading written lyrics!).

Usage:
  python3 audit_audio_qa.py <video.mp4> <out_dir> [--chunk-sec 35] [--overlap-sec 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_duration(p: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(p)
    ], text=True).strip()
    return float(out)


def read_wav_mono_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    import wave
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, sr


def analyze_vocal_glitches(mono: np.ndarray, sr: int) -> list[dict]:
    """
    Detect abrupt high-frequency consonant/sibilance vocal bursts (2.5-9.0 kHz) that occur
    after backing/body energy (80-600 Hz) drops into a quiet or ending tail — the exact
    signature of overlapping/garbled AI vocal endings (e.g., Take 7 @ 173.45s)!
    """
    hop = int(sr * 0.05)  # 50ms hops
    win = int(sr * 0.10)  # 100ms FFT window
    n_hops = max(0, (len(mono) - win) // hop)
    if n_hops < 20:
        return []

    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    lo_mask = (freqs >= 80) & (freqs <= 600)
    hi_mask = (freqs >= 2500) & (freqs <= 9000)
    window = np.hanning(win).astype(np.float32)

    lo_db = np.zeros(n_hops, dtype=np.float32)
    hi_db = np.zeros(n_hops, dtype=np.float32)
    for i in range(n_hops):
        seg = mono[i * hop : i * hop + win] * window
        spec = np.abs(np.fft.rfft(seg)) ** 2
        lo_db[i] = 10.0 * np.log10(float(spec[lo_mask].mean()) + 1e-12)
        hi_db[i] = 10.0 * np.log10(float(spec[hi_mask].mean()) + 1e-12)

    # Reference median backing loudness over main body of song (middle 60%)
    body_lo = float(np.median(lo_db[int(n_hops * 0.15) : int(n_hops * 0.80)]))
    flags = []
    last_flag_t = -99.0
    for i in range(6, n_hops - 6):
        t_s = i * 0.05
        # Local hi-band jump (consonant/stutter attack over prior 250ms)
        prev_hi = float(np.median(hi_db[i - 5 : i]))
        curr_hi = float(np.max(hi_db[i : i + 3]))
        hi_jump = curr_hi - prev_hi
        # Check if backing/low body dropped well below song median (quiet bridge or ending!)
        lo_drop = body_lo - float(np.median(lo_db[i - 2 : i + 4]))
        # Specifically flag sharp vocal-band re-entry after backing drops (>= +8.5 dB hi burst while backing down >= 6 dB!)
        if hi_jump >= 8.5 and lo_drop >= 6.0 and curr_hi > -55.0 and (t_s - last_flag_t) > 1.5:
            # Extra severity tag if inside final 25% of track (prime AI-song collapse zone!)
            zone = "ENDING_TAIL_ZONE" if t_s >= (n_hops * 0.05 * 0.75) else "QUIET_SECTION"
            flags.append({
                "time_s": round(t_s, 2),
                "zone": zone,
                "hi_2500_9000_jump_db": round(hi_jump, 1),
                "backing_drop_db": round(lo_drop, 1),
                "hi_level_db": round(curr_hi, 1),
                "note": "Abrupt high-freq vocal attack during quiet/ending tail — MUST blind-listen for garbled AI vocal!",
            })
            last_flag_t = t_s
    return flags


def main():
    ap = argparse.ArgumentParser(description="Decoded-MP4 Audio & Blind-Listening QA Auditor")
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--chunk-sec", type=float, default=35.0)
    ap.add_argument("--overlap-sec", type=float, default=8.0)
    args = ap.parse_args()

    assert args.video.exists(), f"Missing video: {args.video}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    exp_hash = sha256_file(args.video)
    dur = probe_duration(args.video)

    # 1. Decode full embedded AAC/audio straight from final MP4
    full_wav = args.out_dir / "decoded_full_from_mp4.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(args.video),
        "-vn", "-acodec", "pcm_s16le", "-ar", "48000", str(full_wav),
    ], check=True)

    # 2. EBUR128 loudness + True Peak on actual MP4 stream
    eb = subprocess.run([
        "ffmpeg", "-i", str(args.video), "-af", "ebur128=peak=true", "-f", "null", "-"
    ], capture_output=True, text=True).stderr
    eb_lines = [ln.strip() for ln in eb.splitlines() if any(k in ln for k in ("I:", "LRA:", "Peak:"))][-4:]

    # 3. Analyze decoded waveform for late-tail/quiet-section vocal glitch bursts
    mono, sr = read_wav_mono_f32(full_wav)
    glitch_flags = analyze_vocal_glitches(mono, sr)

    # 4. Emit overlapping 35s listening chunks covering 100% of the export (guaranteeing final 35s hits exact end!)
    step = max(5.0, args.chunk_sec - args.overlap_sec)
    starts = []
    t = 0.0
    while t + args.chunk_sec < dur - 2.0:
        starts.append(round(t, 2))
        t += step
    last_start = round(max(0.0, dur - args.chunk_sec), 2)
    if not starts or (last_start - starts[-1]) > 1.0:
        starts.append(last_start)

    chunks = []
    for i, s0 in enumerate(starts):
        s1 = round(min(dur, s0 + args.chunk_sec), 2)
        cwav = args.out_dir / f"listen_{i:02d}_{int(s0):03d}s_{int(round(s1)):03d}s.wav"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-ss", f"{s0:.2f}", "-t", f"{s1 - s0:.2f}",
            "-i", str(full_wav), "-acodec", "pcm_s16le", str(cwav),
        ], check=True)
        c_flags = [f for f in glitch_flags if s0 <= f["time_s"] <= s1]
        chunks.append({
            "index": i,
            "start_s": s0,
            "end_s": s1,
            "wav": str(cwav),
            "anomaly_flags": c_flags,
        })

    # 5. Write Blind-Transcription Checklist (listen BEFORE reading lyrics!)
    md = [
        f"# Blind Audio Listening Audit — `{args.video.name}`",
        f"- **Export SHA-256:** `{exp_hash}`",
        f"- **Duration:** `{dur:.2f}s` | **EBUR128:** `{' | '.join(eb_lines)}`",
        "",
        "## MANDATORY RULE (Anti-Approval Bias)",
        "1. Listen via `read_file` to EVERY chunk below **BEFORE** reading the written lyric sheet (especially the first and final two chunks).",
        "2. Write down the exact words you literally hear and mark ANY garbled, robotic, overlapping, clipped, or unintended consonant sound.",
        "3. Only AFTER recording what you heard, compare against the official lyric sheet and subtitle `.srt`.",
        "",
        "## Listening Chunks",
    ]
    for c in chunks:
        flag_note = f" ⚠️ **{len(c['anomaly_flags'])} spectral anomaly flag(s):** " + ", ".join(
            f"`{f['time_s']}s` ({f['zone']}, +{f['hi_2500_9000_jump_db']}dB hi / -{f['backing_drop_db']}dB body)"
            for f in c["anomaly_flags"]
        ) if c["anomaly_flags"] else " (no automated spectral spike — still MUST listen!)"
        md.append(f"- [ ] **Chunk {c['index']:02d}** (`{c['start_s']:.0f}s–{c['end_s']:.0f}s`): `{Path(c['wav']).name}`{flag_note}")
    (args.out_dir / "blind_listening_checklist.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    report = {
        "video": str(args.video),
        "export_sha256": exp_hash,
        "duration_s": round(dur, 3),
        "ebur128": eb_lines,
        "vocal_glitch_flags": glitch_flags,
        "chunks": chunks,
    }
    (args.out_dir / "audio_qa_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Audio QA {args.video.name} (sha256={exp_hash[:12]}..., {dur:.2f}s, {len(chunks)} listening chunks)")
    print(f"  EBUR128: {' | '.join(eb_lines[-3:])}")
    print(f"  Vocal/tail anomaly flags: {len(glitch_flags)}")
    for f in glitch_flags:
        print(f"    [{f['zone']}] @ {f['time_s']:6.2f}s | hi_jump=+{f['hi_2500_9000_jump_db']}dB | body_drop=-{f['backing_drop_db']}dB")


if __name__ == "__main__":
    main()
