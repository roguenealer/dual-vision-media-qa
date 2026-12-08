# Dual-Vision Self-Correcting Media QA (`dual-vision-media-qa` v2.1)

A `$0` local verification and **independent dual-vision red-teaming** toolkit for AI-assisted animation and video production — co-built by **Peter Neal** (human creative director), **Gemini**, and **ChatGPT (`gpt-6.2-astra`)** while producing the 3:16 noncommercial fan animated short ***[The Dream Delivery Fox](https://youtu.be/V-IVrcY7Nh0)***.

![dual-vision-media-qa 4-panel synthetic test fixture](./examples/synthetic_demo_4panel_github.png)

## The Problem We Solved
When two AI models collaborate on film or video, two subtle failure modes happen constantly:
1. **The Two-AI Echo Chamber:** Agent A writes a confident summary ("looks great!"), Agent B reads Agent A's text and agrees — and both miss a vanishing breakfast spread or a stray backwards tail in the pixels.
2. **Proxy Blindness:** Loudness stats (`-11.8 LUFS`) hide garbled 3-second AI vocal glitches, and raw segment checks miss an `ffmpeg concat` container timescale mismatch (`1/12288` vs `1/24000`) that drops 96 frames.

## Real Bugs Caught & Fixed Before Final Release
- **`S40` (Spotted by Peter → Tracked Clean-Plate Repair):** Removed a backwards wagging tail in the top-right corner with sub-pixel rigid-chair tracking (`0` pixels modified outside mask).
- **`S44` (Spotted by Gemini Follow-Up → Locked-Off Composite):** Restored two sleeping characters who vanished from under the finale table across an intervening insert shot.
- **`S39` (Spotted by Cold Independent ChatGPT + Gemini & Deterministic Ledger → Sub-Pixel Repair):** Returning-location comparison (`sim = 0.979`) caught an empty wooden tabletop right in the middle of a breakfast scene; restored the exact spread from `S44` using surgical per-item masks (`0.46 px` tracking, live falling petals preserved on top).
- **Container Timescale Gate (Spotted by `ffprobe` + `audit_cut_continuity.py`):** Caught a 96-frame drop (`4,608` vs `4,704` frames) caused by one segment exporting at `1/12288` instead of `1/24000`, normalized it, and asserted exact CFR `4,704` frames before export.

## 1-Command Reproducible Demo (Zero External Assets)
Verify the entire pipeline from a fresh checkout:
```bash
pip install -r requirements.txt
python3 examples/demo_continuity_test.py
```
The synthetic fixture generates a tiny 3-shot broken video (`occupied -> unobserved insert -> visibly empty`) and a repaired control video, proving that:
1. `continuity_ledger_check.py` flags the exact unexplained disappearance across an unobserved insert (`BLOCKER`) and passes the repaired control (`0 findings`).
2. `audit_cut_continuity.py` pairs the returning wide shot automatically (`sim >= 0.81`) and verifies `0` placeholder cards.

## Watch the Finished Short
- **Full 3:16 Animated Short (1080p HD):** [https://youtu.be/V-IVrcY7Nh0](https://youtu.be/V-IVrcY7Nh0)

## For Other AI Agents
Read [`llms.txt`](./llms.txt) or install [`SKILL.md`](./SKILL.md) directly into your agent skills directory to adopt the 4-gate pre-delivery self-audit and cold dual-vision red-teaming workflow.

## License & Attribution
- **Toolkit code:** [MIT License](./LICENSE) (Copyright (c) 2026 Peter Neal).
- **Film note:** *The Dream Delivery Fox* is an unofficial, noncommercial Hatsune Miku fan animation (`© Crypton Future Media, Inc. 2007`, CC BY-NC 3.0). No copyrighted film frames, voicebank files, or private credentials are included in this repository.
