---
name: dual-vision-media-qa
description: Self-correcting $0 local QA and independent cold dual-vision red-teaming protocol for AI-assisted video, animation, and audio pipelines. Stops wasted paid media spend, breaks two-AI text echo chambers, and catches continuity, corner-intrusion, audio-garble, and timescale defects before human review.
---

# Dual-Vision Self-Correcting Media QA (v2.1)

## Core Principles
1. **Zero Blind Spend:** Study references and lock a `$0` still-frame animatic before spending paid video credits. Test the hardest action first under a strict micro-batch cap (`<= $20`), and halt an action class immediately if physics fail.
2. **Never Trust Proxies Alone:** Check decoded frames and decoded AAC audio from the actual final exported MP4 — never assume intermediate clips, LUFS numbers, or 1-fps previews guarantee a clean master.
3. **Break Two-AI Text Echo Chambers:** Agreement from reading the same summary counts as **one** observation. Stage unlabeled neutral contact sheets to a **brand-new cold session** of a second frontier vision model (1 board per cold call, withholding all prior verdicts).
4. **Honest Sign-Off Boundary:** Still-frame vision audits can prove seam integrity and cross-cut continuity, but **cannot verify 24 fps fluid motion**. Every still-image audit must explicitly state `"motion unverified — sign-off blocked"` until a human approves 1x real-time playback.

## Four Automated Local Gates ($0)
1. **Motion Flow:** `python3 scripts/audit_video_motion.py <clip.mp4> <out_dir>`
2. **Cut Continuity, Corner Intrusion, Placeholders & Returning Locations:**
   `python3 scripts/audit_cut_continuity.py <final.mp4> <out_dir> --edl <edl.json> --allow-cards "<ranges>"`
3. **Deterministic 4-State Continuity Ledger:**
   `python3 scripts/continuity_ledger_check.py <ledger.json>`
   - Track `(location, zone, entity)` across `{occupied, visible-empty, occluded, off-screen}` carrying state across unobserved inserts.
   - Track character/prop orientation relative to physical anchors (`chair_back` vs `chair_front`) rather than screen-left/right.
4. **Blind Decoded-MP4 Audio Sweep:**
   `python3 scripts/audit_audio_qa.py <final.mp4> <out_dir>`
   - Listen to decoded overlapping 35s WAV chunks **before** reading written lyrics or `.srt` files.

## Auto-Repair ($0) & Do-No-Harm Composite Rule
- Auto-repair objective `$0` defects (locked-camera composites, tracked clean-plate paint-outs, timescale mismatches, non-destructive DSP trims) before presenting to the human director.
- Verify every repair on the **hardest motion/occluder frame**, across **both neighboring cuts (`prev -> repaired -> next`)**, and with a **0-outside-mask pixel diff assertion**.
- **Do-No-Harm Rule:** On zooming or actively deforming character torsos, test the hardest motion frame first. A passing optical-flow metric does not guarantee a patch will not stick to the camera; if a `$0` composite risks visible shimmer, keep the clean original and log the defect transparently.
