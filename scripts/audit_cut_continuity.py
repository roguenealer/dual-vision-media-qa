#!/usr/bin/env python3
"""
Cut-Pair, Corner-Intrusion, Returning-Location & Placeholder Continuity Auditor ($0 local).
Binds every finding to the exact SHA-256 hash of the exported MP4.

Catches defects that single-shot 8-frame sheets miss:
1. Cut-Pair 4-up Strips: [Shot N last | Shot N+1 first | Shot N+1 mid | Shot N+1 peak-corner-motion]
2. Camera-Compensated Corner-Intrusion Detector: flags unexplained periodic motion in outer corners
   (e.g., a backwards wagging tail entering the top-right corner of an unrelated close-up).
3. Placeholder / Storyboard Card Detector: flags low-texture flat UI/text cards inside story shots
   (outside explicitly allowlisted title/dedication/credits frame ranges).
4. Returning-Location Board: auto-pairs matching wide/medium setups across intervening inserts
   (e.g., S36 <-> S39 <-> S44, S40 <-> S42) so vanishing cast/props jump out immediately.
5. Optional --windows-dir stages clean UNLABELED JPEGs for independent dual-vision inspection
   by ChatGPT (view_image) without leaking Gemini's verdict.

Usage:
  python3 audit_cut_continuity.py <video.mp4> <out_dir> [--edl edl.json]
      [--allow-cards 0-144,4409-4704] [--windows-dir /mnt/c/.../review]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ranges(spec: str) -> list[tuple[int, int]]:
    out = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.append((int(a), int(b)))
    return out


def in_ranges(fi: int, ranges: list[tuple[int, int]]) -> bool:
    return any(a <= fi < b for a, b in ranges)


def detect_cuts_auto(video_path: Path, total_f: int) -> list[dict]:
    """Fallback cut detector via HSV histogram chi-square / L1 jump when no EDL is provided."""
    cap = cv2.VideoCapture(str(video_path))
    prev_h = None
    cuts = [0]
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        sm = cv2.resize(fr, (160, 90))
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        if prev_h is not None:
            d = float(np.abs(hist - prev_h).sum())
            if d > 0.65 and (fi - cuts[-1]) >= 18:
                cuts.append(fi)
        prev_h = hist
        fi += 1
    cap.release()
    shots = []
    for i, s0 in enumerate(cuts):
        s1 = cuts[i + 1] if i + 1 < len(cuts) else total_f
        shots.append({"id": f"SHOT_{i+1:02d}", "start": s0, "end": s1})
    return shots


def load_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
    ok, fr = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read frame {idx}")
    return fr


def corner_motion_analysis(cap: cv2.VideoCapture, s0: int, s1: int) -> dict:
    """Measure camera-compensated residual motion in the 4 outer corners vs center (fast single-seek sequential read)."""
    n = s1 - s0
    if n < 8:
        return {"peak_frame": (s0 + s1) // 2, "corner_scores": {}, "flag": None}
    idxs = set(np.linspace(s0 + 1, s1 - 2, min(14, max(4, n // 6)), dtype=int).tolist())
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    prev_g = None
    corner_max = {"TL": 0.0, "TR": 0.0, "BL": 0.0, "BR": 0.0}
    corner_sum = {"TL": 0.0, "TR": 0.0, "BL": 0.0, "BR": 0.0}
    peak_val = -1.0
    peak_frame = (s0 + s1) // 2
    peak_corner = "TR"
    center_sum = 0.0
    pairs = 0

    for fi in range(s0, s1):
        if fi in idxs:
            ok, fr = cap.read()
            if not ok:
                break
        else:
            if not cap.grab():
                break
            continue
        idx = fi
        g = cv2.cvtColor(cv2.resize(fr, (320, 180)), cv2.COLOR_BGR2GRAY)
        if prev_g is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev_g.astype(np.float32), g.astype(np.float32))
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            g_comp = cv2.warpAffine(g, M, (320, 180), borderMode=cv2.BORDER_REPLICATE)
            flow = cv2.calcOpticalFlowFarneback(prev_g, g_comp, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            mag = np.hypot(flow[:, :, 0], flow[:, :, 1])
            boxes = {
                "TL": mag[6:76, 6:104],
                "TR": mag[6:76, 216:314],
                "BL": mag[100:145, 6:104],
                "BR": mag[100:145, 216:314],
            }
            c_val = float(np.percentile(mag[45:135, 90:230], 85))
            center_sum += c_val
            for k, b in boxes.items():
                v = float(np.percentile(b, 95))
                corner_sum[k] += v
                if v > corner_max[k]:
                    corner_max[k] = v
                if v > peak_val:
                    peak_val = v
                    peak_frame = idx
                    peak_corner = k
            pairs += 1
        prev_g = g

    if pairs == 0:
        return {"peak_frame": (s0 + s1) // 2, "corner_scores": {}, "flag": None}
    corner_mean = {k: round(v / pairs, 3) for k, v in corner_sum.items()}
    center_mean = round(center_sum / pairs, 3)
    best_c = max(corner_mean, key=lambda k: corner_mean[k])
    best_score = corner_mean[best_c]
    # Calibrated on real anime shots: ignores gentle drifting petals/hair (<=5.0),
    # catches true unexplained corner intruders (e.g., wagging tail TR=7.99 vs center=2.66)!
    flag = None
    if best_c in ("TL", "TR") and best_score >= 5.50 and best_score >= center_mean * 2.0:
        flag = f"CORNER_MOTION_INTRUSION({best_c}={best_score:.2f},center={center_mean:.2f},peak_f={peak_frame})"
    return {
        "peak_frame": int(peak_frame),
        "peak_corner": peak_corner,
        "corner_mean": corner_mean,
        "corner_max": {k: round(v, 3) for k, v in corner_max.items()},
        "center_p85": center_mean,
        "flag": flag,
    }


def is_placeholder_card(bgr: np.ndarray) -> tuple[bool, dict]:
    """Detect flat/solid storyboard placeholder cards (uniform background + thin text/border lines)."""
    sm = cv2.resize(bgr, (320, 180))
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    # Check if >65% of pixels fall within +-10 intensity of the modal pixel (flat graphic background)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
    modal_bin = int(np.argmax(hist))
    lo = max(0, modal_bin - 2)
    hi = min(64, modal_bin + 3)
    flat_ratio = float(hist[lo:hi].sum() / (hist.sum() + 1e-6))
    # Ignore pure black / very dark fade frames (mean lum < 12)
    mean_lum = float(gray.mean())
    # Check thin graphic edge density vs painterly texture (Laplacian variance inside non-edge pixels)
    edges = cv2.Canny(gray, 80, 160)
    edge_ratio = float((edges > 0).mean())
    # Blue-navy storyboard card heuristic + general flat-slide heuristic
    is_flat_card = (flat_ratio > 0.76 and mean_lum > 14.0 and edge_ratio > 0.008 and edge_ratio < 0.14)
    return is_flat_card, {
        "flat_ratio": round(flat_ratio, 3),
        "mean_lum": round(mean_lum, 1),
        "edge_ratio": round(edge_ratio, 4),
    }


def frame_layout_sig(bgr: np.ndarray) -> np.ndarray:
    """Compact spatial color+structure signature for matching returning camera setups across inserts."""
    sm = cv2.resize(bgr, (48, 27), interpolation=cv2.INTER_AREA)
    # Focus heavily on upper 65% (background architecture/bridge/trees/table top) so cast changes underneath STILL match!
    top = sm[:18, :, :].astype(np.float32)
    hsv = cv2.cvtColor(sm[:18, :, :], cv2.COLOR_BGR2HSV).astype(np.float32)
    vec = np.concatenate([top.flatten() / 255.0, hsv[:, :, 0].flatten() / 180.0])
    vec = vec - vec.mean()
    norm = np.linalg.norm(vec) + 1e-6
    return vec / norm


def make_labeled_tile(bgr: np.ndarray, label: str, tw: int = 480, th: int = 270, unlabeled: bool = False) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
    if not unlabeled and label:
        dr = ImageDraw.Draw(im)
        dr.rectangle([4, 4, min(tw - 4, 12 + len(label) * 7), 26], fill=(0, 0, 0))
        dr.text((8, 8), label, fill=(255, 235, 130))
    return im


def main():
    ap = argparse.ArgumentParser(description="Cut-Pair, Corner-Intrusion, Returning-Location & Placeholder Auditor")
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--edl", type=Path, default=None, help="Optional JSON list of {id, start, end} frame ranges")
    ap.add_argument("--allow-cards", type=str, default="", help="Comma-separated frame ranges for allowed title/ded/credits")
    ap.add_argument("--windows-dir", type=Path, default=None, help="Optional directory to stage UNLABELED sheets for ChatGPT view_image")
    ap.add_argument("--focus-shots", type=str, default="", help="Optional comma-separated shot IDs to limit detailed sheets")
    args = ap.parse_args()

    assert args.video.exists(), f"Missing video: {args.video}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.windows_dir:
        args.windows_dir.mkdir(parents=True, exist_ok=True)

    exp_hash = sha256_file(args.video)
    cap = cv2.VideoCapture(str(args.video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    allow_ranges = parse_ranges(args.allow_cards)
    focus_set = set(x.strip() for x in args.focus_shots.split(",") if x.strip())

    if args.edl and args.edl.exists():
        shots = json.loads(args.edl.read_text(encoding="utf-8"))
    else:
        shots = detect_cuts_auto(args.video, total_f)

    print(f"Auditing {args.video.name} (sha256={exp_hash[:12]}..., {total_f}f @ {fps:.2f}fps, {len(shots)} shots)")

    shot_reports = []
    sigs: list[tuple[str, int, np.ndarray, np.ndarray]] = []  # (sid, mid_f, sig, mid_bgr)
    placeholder_hits = []
    corner_flags = []

    for idx, sh in enumerate(shots):
        sid = sh["id"]
        s0, s1 = int(sh["start"]), int(sh["end"])
        mid = (s0 + s1) // 2
        if focus_set and sid not in focus_set:
            # Still compute signature if nearby
            continue
        f_first = load_frame(cap, min(s0 + 2, s1 - 1))
        f_mid = load_frame(cap, mid)
        f_last = load_frame(cap, max(s0, s1 - 3))

        # 1. Placeholder card check (skip allowed card frame ranges)
        is_ph = False
        ph_meta = {}
        if not in_ranges(mid, allow_ranges):
            is_ph, ph_meta = is_placeholder_card(f_mid)
            if is_ph:
                placeholder_hits.append({"shot": sid, "frame": mid, "time_s": round(mid / fps, 2), **ph_meta})

        # 2. Corner-intrusion motion analysis
        cm = corner_motion_analysis(cap, s0, s1)
        if cm.get("flag"):
            corner_flags.append({"shot": sid, "time_s": round(cm["peak_frame"] / fps, 2), **cm})
            # Save zoomed 1:1 crop of the flagged corner at peak_frame!
            pf = load_frame(cap, cm["peak_frame"])
            H, W = pf.shape[:2]
            pc = cm["peak_corner"]
            y0c, y1c = (0, int(H * 0.55)) if pc.startswith("T") else (int(H * 0.45), H)
            x0c, x1c = (0, int(W * 0.45)) if pc.endswith("L") else (int(W * 0.55), W)
            crop = pf[y0c:y1c, x0c:x1c]
            cv2.imwrite(str(args.out_dir / f"corner_flag_{sid}_{pc}_f{cm['peak_frame']}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

        # 3. Store layout signature for returning-location pairing
        if not in_ranges(mid, allow_ranges):
            sigs.append((sid, mid, frame_layout_sig(f_mid), f_mid))

        shot_reports.append({
            "id": sid,
            "start": s0,
            "end": s1,
            "time_s": [round(s0 / fps, 2), round(s1 / fps, 2)],
            "placeholder_hit": is_ph,
            "placeholder_meta": ph_meta,
            "corner_motion": cm,
        })

        # 4. Build 4-up Cut-Pair Strip for EVERY transition from previous shot!
        if idx > 0 and (not focus_set or shots[idx - 1]["id"] in focus_set or sid in focus_set):
            prev = shots[idx - 1]
            p_last = load_frame(cap, max(int(prev["start"]), int(prev["end"]) - 3))
            f_peak = load_frame(cap, cm["peak_frame"])
            # 2x2 labeled strip
            tiles = [
                make_labeled_tile(p_last, f"{prev['id']} LAST (f{prev['end']-3})"),
                make_labeled_tile(f_first, f"{sid} FIRST (f{s0+2})"),
                make_labeled_tile(f_mid, f"{sid} MID (f{mid})"),
                make_labeled_tile(f_peak, f"{sid} PEAK-EDGE (f{cm['peak_frame']})"),
            ]
            grid = Image.new("RGB", (960, 540), (12, 12, 16))
            for k, t_im in enumerate(tiles):
                grid.paste(t_im, ((k % 2) * 480, (k // 2) * 270))
            out_p = args.out_dir / f"cut_{idx:02d}_{prev['id']}_to_{sid}.jpg"
            grid.save(out_p, quality=88)

            # Stage UNLABELED 2-up (left=prev last, right=curr peak/mid) if --windows-dir set and flagged or focused
            if args.windows_dir and (cm.get("flag") or focus_set):
                u_grid = Image.new("RGB", (1280, 360), (12, 12, 16))
                u_grid.paste(make_labeled_tile(p_last, "", 640, 360, unlabeled=True), (0, 0))
                u_grid.paste(make_labeled_tile(f_peak, "", 640, 360, unlabeled=True), (640, 0))
                u_grid.save(args.windows_dir / f"cut_{idx:02d}_{prev['id']}_to_{sid}_unlabeled.jpg", quality=90)

    cap.release()

    # 5. Returning-Location Board: find non-adjacent shots sharing the same camera setup (cosine sim >= 0.81)!
    returning_pairs = []
    for i in range(len(sigs)):
        for j in range(i + 2, len(sigs)):
            sim = float(np.dot(sigs[i][2], sigs[j][2]))
            if sim >= 0.81:
                sid_a, fa, _, bgr_a = sigs[i]
                sid_b, fb, _, bgr_b = sigs[j]
                returning_pairs.append({
                    "shot_a": sid_a, "frame_a": fa,
                    "shot_b": sid_b, "frame_b": fb,
                    "layout_cosine": round(sim, 3),
                })
                pair_im = Image.new("RGB", (1280, 360), (12, 12, 16))
                pair_im.paste(make_labeled_tile(bgr_a, f"EARLIER: {sid_a} (f{fa})", 640, 360), (0, 0))
                pair_im.paste(make_labeled_tile(bgr_b, f"LATER: {sid_b} (f{fb}) [sim={sim:.2f}]", 640, 360), (640, 0))
                pair_im.save(args.out_dir / f"returning_loc_{sid_a}_vs_{sid_b}.jpg", quality=90)
                if args.windows_dir:
                    u_pair = Image.new("RGB", (1280, 360), (12, 12, 16))
                    u_pair.paste(make_labeled_tile(bgr_a, "", 640, 360, unlabeled=True), (0, 0))
                    u_pair.paste(make_labeled_tile(bgr_b, "", 640, 360, unlabeled=True), (640, 0))
                    u_pair.save(args.windows_dir / f"returning_loc_{sid_a}_vs_{sid_b}_unlabeled.jpg", quality=90)

    report = {
        "video": str(args.video),
        "export_sha256": exp_hash,
        "frames": total_f,
        "fps": round(fps, 3),
        "shots_audited": len(shot_reports),
        "placeholder_hits": placeholder_hits,
        "corner_intrusion_flags": corner_flags,
        "returning_location_pairs": returning_pairs,
        "shots": shot_reports,
    }
    (args.out_dir / "continuity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"  Placeholder hits:          {len(placeholder_hits)}")
    for ph in placeholder_hits:
        print(f"    [PLACEHOLDER] {ph['shot']} @ f{ph['frame']} ({ph['time_s']}s) flat={ph['flat_ratio']}")
    print(f"  Corner intrusion flags:    {len(corner_flags)}")
    for cf in corner_flags:
        print(f"    [CORNER]      {cf['shot']} @ {cf['time_s']}s -> {cf['flag']}")
    print(f"  Returning-location pairs:  {len(returning_pairs)}")
    for rp in returning_pairs:
        print(f"    [RETURN-LOC]  {rp['shot_a']} <-> {rp['shot_b']} (sim={rp['layout_cosine']})")


if __name__ == "__main__":
    main()
