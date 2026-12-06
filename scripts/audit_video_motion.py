#!/usr/bin/env python3
"""
Forensic Motion & Continuity Auditor ($0 local OpenCV + Pillow).
Generates 8-frame timestamped contact sheets AND dense optical-flow foreground/background
motion metrics for every video in a directory to catch moonwalking, treadmill sliding,
prop disappearance, and direction reversals that 1-fps previews miss.

Usage:
  python3 audit_video_motion.py <clips_dir_or_file> <output_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def audit_video(video_path: Path, out_dir: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_f <= 1:
        cap.release()
        return {"name": video_path.name, "error": "unreadable_or_empty"}

    sample_idxs = set(np.linspace(0, total_f - 1, min(8, total_f), dtype=int).tolist())
    frames: list[tuple[int, np.ndarray]] = []
    flows: list[tuple[float, float, float]] = []
    prev_g = None
    fi = 0

    while True:
        ret, fr = cap.read()
        if not ret:
            break
        g = cv2.cvtColor(cv2.resize(fr, (320, 180)), cv2.COLOR_BGR2GRAY)
        if prev_g is not None and fi % 2 == 0:
            flow = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            fg_dx = float(np.median(flow[90:165, 80:240, 0]))
            bg_dx = float(np.median(flow[10:60, :, 0]))
            mag = float(np.mean(np.hypot(flow[:, :, 0], flow[:, :, 1])))
            flows.append((fg_dx, bg_dx, mag))
        prev_g = g
        if fi in sample_idxs:
            frames.append((fi, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        fi += 1
    cap.release()

    tw, th = 480, 270
    sheet = Image.new("RGB", (tw * 4, th * 2), (10, 10, 14))
    dr = ImageDraw.Draw(sheet)
    for k, (fnum, rgb) in enumerate(frames[:8]):
        im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(k, 4)
        sheet.paste(im, (c * tw, r * th))
        dr.rectangle([c * tw + 4, r * th + 4, c * tw + 150, r * th + 26], fill=(0, 0, 0))
        dr.text((c * tw + 8, r * th + 8), f"f={fnum} ({fnum / fps:.2f}s)", fill=(255, 230, 120))
    sheet_path = out_dir / f"sheet_{video_path.stem}.jpg"
    sheet.save(sheet_path, quality=88)

    mean_fg = float(np.mean([x[0] for x in flows])) if flows else 0.0
    mean_bg = float(np.mean([x[1] for x in flows])) if flows else 0.0
    mean_mag = float(np.mean([x[2] for x in flows])) if flows else 0.0
    shear = abs(mean_fg - mean_bg)
    flags = []
    if shear > 0.35:
        flags.append(f"TREADMILL_SHEAR(fg={mean_fg:+.2f},bg={mean_bg:+.2f})")
    if abs(mean_bg) > 0.25:
        flags.append(f"CAMERA_OR_BG_SLIDE(bg={mean_bg:+.2f})")
    if abs(mean_fg) > 0.35:
        flags.append(f"STRONG_FG_DRIFT(fg={mean_fg:+.2f})")

    return {
        "name": video_path.name,
        "frames": total_f,
        "fps": round(fps, 2),
        "fg_dx": round(mean_fg, 3),
        "bg_dx": round(mean_bg, 3),
        "mag": round(mean_mag, 3),
        "flags": flags,
        "sheet": str(sheet_path),
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: audit_video_motion.py <clips_dir_or_file> <output_dir>")
        sys.exit(2)
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [src] if src.is_file() else sorted(src.glob("*.mp4"))
    print(f"Auditing {len(targets)} video(s) -> {out_dir}")
    for vp in targets:
        r = audit_video(vp, out_dir)
        flag_str = " | ".join(r.get("flags", [])) or "CLEAN_FLOW"
        print(f"  {r['name']:40s} fg={r.get('fg_dx',0):+6.2f} bg={r.get('bg_dx',0):+6.2f} mag={r.get('mag',0):5.2f} | {flag_str}")


if __name__ == "__main__":
    main()
