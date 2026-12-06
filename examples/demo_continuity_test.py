#!/usr/bin/env python3
"""
Zero-asset reproducible verification fixture for dual-vision-media-qa.
Demonstrates:
  1. Deterministic 4-state continuity ledger catching a vanishing cast member across
     an unobserved insert shot (S01 occupied -> S02 insert off-screen -> S03 visible-empty)
     and passing the repaired control (S03 occupied).
  2. Automated cut-continuity + returning-location pairing (S01 <-> S03) on a tiny
     synthetically rendered 3-shot test video (no copyrighted assets required).
"""
from __future__ import annotations
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def draw_wide_scene(w: int, h: int, include_friends: bool, frame_i: int) -> np.ndarray:
    """Render a textured synthetic room with table, window, and optional two figures below."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Textured warm sunset wall & wooden floorboards (non-flat so placeholder detector passes!)
    yy, xx = np.mgrid[0:h, 0:w]
    img[..., 2] = np.clip(180 + 30 * np.sin(xx / 27.0) + 20 * np.cos(yy / 19.0), 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(130 + 25 * np.cos(xx / 31.0) + 18 * np.sin(yy / 23.0), 0, 255).astype(np.uint8)
    img[..., 0] = np.clip(95 + 20 * np.sin((xx + yy) / 29.0), 0, 255).astype(np.uint8)
    # Window + arch
    cv2.rectangle(img, (180, 40), (460, 170), (220, 200, 140), -1)
    cv2.ellipse(img, (320, 170), (110, 40), 0, 180, 360, (120, 95, 80), 6)
    # Table top + two front legs
    cv2.rectangle(img, (160, 185), (480, 215), (70, 100, 140), -1)
    cv2.rectangle(img, (175, 215), (195, 340), (55, 80, 115), -1)
    cv2.rectangle(img, (445, 215), (465, 340), (55, 80, 115), -1)
    # Floorboards
    for y in range(220, h, 18):
        cv2.line(img, (0, y), (w, y), (45, 65, 95), 1)
    # Two cushions under the table
    cv2.ellipse(img, (265, 315), (42, 16), 0, 0, 360, (165, 145, 195), -1)
    cv2.ellipse(img, (375, 315), (42, 16), 0, 0, 360, (185, 155, 175), -1)
    if include_friends:
        bob = int(round(2 * np.sin(frame_i / 4.0)))
        cv2.circle(img, (265, 290 + bob), 22, (110, 170, 230), -1)  # orange figure
        cv2.circle(img, (375, 290 - bob), 22, (225, 180, 210), -1)  # lavender figure
    return img


def draw_insert_scene(w: int, h: int, frame_i: int) -> np.ndarray:
    """Render an unobserved close-up prop insert (satchel on wooden planks)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    img[..., 2] = np.clip(115 + 22 * np.sin(xx / 15.0), 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(90 + 18 * np.cos(yy / 17.0), 0, 255).astype(np.uint8)
    img[..., 0] = np.clip(70 + 15 * np.sin((xx - yy) / 21.0), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (210, 110), (430, 260), (45, 70, 115), -1)
    cv2.rectangle(img, (210, 110), (430, 260), (25, 40, 65), 4)
    cv2.circle(img, (320 + (frame_i % 5), 185), 14, (190, 215, 235), -1)
    return img


def write_test_video(path: Path, broken_ending: bool) -> list[dict]:
    w, h, fps = 640, 360, 24
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(24):
        vw.write(draw_wide_scene(w, h, include_friends=True, frame_i=i))
    for i in range(24):
        vw.write(draw_insert_scene(w, h, frame_i=i))
    for i in range(24):
        vw.write(draw_wide_scene(w, h, include_friends=not broken_ending, frame_i=i))
    vw.release()
    return [
        {"id": "S01_wide", "start": 0, "end": 24},
        {"id": "S02_insert", "start": 24, "end": 48},
        {"id": "S03_return", "start": 48, "end": 72},
    ]


def main() -> None:
    print("=== 1. Running continuity_ledger_check.py built-in self-tests (7/7) ===")
    r0 = subprocess.run([sys.executable, str(SCRIPTS / "continuity_ledger_check.py"), "--self-test"],
                        capture_output=True, text=True)
    print(r0.stdout.strip())
    assert r0.returncode == 0, r0.stderr

    with tempfile.TemporaryDirectory(prefix="dual_vision_qa_demo_") as tmp:
        td = Path(tmp)
        # 2. Broken vs Repaired deterministic ledger check
        broken_ledger = {
            "shots": [
                {"id": "S01_wide", "location": "room", "zones": [{"zone": "under_table", "entity": "friends", "state": "occupied"}]},
                {"id": "S02_insert", "location": "room", "zones": [{"zone": "under_table", "entity": "friends", "state": "off-screen"}]},
                {"id": "S03_return", "location": "room", "zones": [{"zone": "under_table", "entity": "friends", "state": "visible-empty"}]},
            ]
        }
        repaired_ledger = {
            "shots": [
                {"id": "S01_wide", "location": "room", "zones": [{"zone": "under_table", "entity": "friends", "state": "occupied"}]},
                {"id": "S02_insert", "location": "room", "zones": [{"zone": "under_table", "entity": "friends", "state": "off-screen"}]},
                {"id": "S03_return", "location": "room", "zones": [{"zone": "under_table", "entity": "friends", "state": "occupied"}]},
            ]
        }
        (td / "broken.json").write_text(json.dumps(broken_ledger, indent=2))
        (td / "repaired.json").write_text(json.dumps(repaired_ledger, indent=2))

        rb = subprocess.run([sys.executable, str(SCRIPTS / "continuity_ledger_check.py"), str(td / "broken.json")],
                            capture_output=True, text=True)
        rr = subprocess.run([sys.executable, str(SCRIPTS / "continuity_ledger_check.py"), str(td / "repaired.json")],
                            capture_output=True, text=True)
        assert rb.returncode == 1 and "VANISHING_CAST_OR_PROP" in rb.stdout, f"Expected BLOCKER: {rb.stdout}"
        assert rr.returncode == 0 and '"findings_count": 0' in rr.stdout, f"Expected PASS: {rr.stdout}"
        print("\n=== 2. Deterministic Ledger Check ===")
        print("  Broken fixture   -> CAUGHT BLOCKER (VANISHING_CAST_OR_PROP across S02_insert)")
        print("  Repaired control -> PASS (0 findings)")

        # 3. Synthetic 3-shot video returning-location pairing via audit_cut_continuity.py
        edl = write_test_video(td / "broken_demo.mp4", broken_ending=True)
        write_test_video(td / "repaired_demo.mp4", broken_ending=False)
        (td / "edl.json").write_text(json.dumps(edl, indent=2))

        rc = subprocess.run([
            sys.executable, str(SCRIPTS / "audit_cut_continuity.py"),
            str(td / "broken_demo.mp4"), str(td / "qa_out"), "--edl", str(td / "edl.json")
        ], capture_output=True, text=True)
        print("\n=== 3. Automated Returning-Location & Placeholder Audit ===")
        print(rc.stdout.strip())
        assert rc.returncode == 0, rc.stderr
        assert "S01_wide <-> S03_return" in rc.stdout, "Expected automatic returning-location pair!"
        assert "Placeholder hits:          0" in rc.stdout

    print("\nALL DEMO CHECKS PASSED! Toolkit is verified runnable from a clean checkout.")


if __name__ == "__main__":
    main()
