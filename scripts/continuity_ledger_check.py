#!/usr/bin/env python3
"""
Deterministic 4-State Cast & Object-Relative Spatial Continuity Ledger Validator ($0 local).
Co-designed by Gemini & ChatGPT (gpt-6.2-astra).

Catches cross-shot continuity contradictions mathematically across intervening insert shots:
1. 4-State Zone Continuity (`occupied`, `visible-empty`, `occluded`, `off-screen`):
   Carries the last observed state of every (location, zone, entity) across occluded/off-screen
   inserts (e.g., S42 under_table=occupied -> S43 satchel insert off-screen -> S44 visible-empty)
   and flags ANY unexplained `occupied -> visible-empty` disappearance without an explicit `exits` event!
2. Object-Relative Orientation Continuity (`facing_anchor`, `tail_or_prop_side`):
   Uses anchor-relative coordinates (e.g., `chair_back` vs `chair_front`, `toward_table` vs `away_from_table`)
   instead of raw screen-left/right so legitimate reverse camera angles pass cleanly while anatomical flips
   (e.g., S39 Pip tail=`chair_back` -> S40 Pip tail=`chair_front`) trigger SPATIAL_CONTRADICTION!

Usage:
  python3 continuity_ledger_check.py --self-test
  python3 continuity_ledger_check.py <ledger.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VALID_STATES = {"occupied", "visible-empty", "occluded", "off-screen"}


def validate_ledger(ledger: dict) -> list[dict]:
    """Validate a chronological list of shot observations and return all continuity contradictions."""
    findings: list[dict] = []
    # Track last concrete visibility of (location, zone, entity) -> (shot_id, state)
    last_zone_state: dict[tuple[str, str, str], tuple[str, str]] = {}
    # Track last anchor-relative anatomy/pose of (location, entity, attr) -> (shot_id, value)
    last_pose: dict[tuple[str, str, str], tuple[str, str]] = {}

    for shot in ledger.get("shots", []):
        sid = shot["id"]
        loc = shot["location"]
        exits = set(shot.get("explicit_exits", []))       # entities explicitly shown leaving
        reposes = set(shot.get("explicit_reposes", []))   # entities explicitly shown turning/moving

        # 1. Check 4-state zone occupancy (carrying across occluded/off-screen inserts!)
        for obs in shot.get("zones", []):
            zone = obs["zone"]
            entity = obs["entity"]
            state = obs["state"]
            assert state in VALID_STATES, f"Invalid state '{state}' in {sid}"
            key = (loc, zone, entity)
            if entity in exits:
                last_zone_state[key] = (sid, "visible-empty")
                continue
            prev = last_zone_state.get(key)
            if state == "visible-empty":
                if prev and prev[1] == "occupied":
                    findings.append({
                        "type": "VANISHING_CAST_OR_PROP",
                        "severity": "BLOCKER",
                        "location": loc,
                        "zone": zone,
                        "entity": entity,
                        "prev_shot": prev[0],
                        "curr_shot": sid,
                        "detail": f"'{entity}' was occupied in {loc}/{zone} at {prev[0]}, never exited, but is visible-empty at {sid}.",
                    })
                last_zone_state[key] = (sid, state)
            elif state == "occupied":
                last_zone_state[key] = (sid, state)
            # occluded / off-screen intentionally DOES NOT overwrite last concrete state!

        # 2. Check object-relative anatomy/orientation (e.g., tail_side=chair_back vs chair_front)
        for pose in shot.get("poses", []):
            entity = pose["entity"]
            anchor = pose["anchor"]
            for attr in ("facing", "tail_side", "prop_side"):
                val = pose.get(attr)
                if not val:
                    continue
                pkey = (loc, f"{entity}@{anchor}", attr)
                if entity in reposes:
                    last_pose[pkey] = (sid, val)
                    continue
                prev = last_pose.get(pkey)
                if prev and prev[1] != val:
                    findings.append({
                        "type": "SPATIAL_CONTRADICTION",
                        "severity": "BLOCKER",
                        "location": loc,
                        "entity": entity,
                        "anchor": anchor,
                        "attribute": attr,
                        "prev_shot": prev[0],
                        "prev_value": prev[1],
                        "curr_shot": sid,
                        "curr_value": val,
                        "detail": f"'{entity}' relative to '{anchor}' flipped {attr} from '{prev[1]}' ({prev[0]}) to '{val}' ({sid}) without explicit movement.",
                    })
                last_pose[pkey] = (sid, val)

    return findings


def run_self_test() -> None:
    # Case 1: Real historical S39 -> S40 backwards tail contradiction -> MUST FLAG!
    c1 = validate_ledger({"shots": [
        {"id": "S39", "location": "deck", "poses": [{"entity": "pip", "anchor": "right_chair", "facing": "toward_table", "tail_side": "chair_back"}]},
        {"id": "S40", "location": "deck", "poses": [{"entity": "pip", "anchor": "right_chair", "tail_side": "chair_front"}]},
    ]})
    assert len(c1) == 1 and c1[0]["type"] == "SPATIAL_CONTRADICTION", f"Case 1 failed: {c1}"

    # Case 2: Real historical S42 -> S43 (satchel insert, off-screen) -> S44 (visible-empty) -> MUST FLAG!
    c2 = validate_ledger({"shots": [
        {"id": "S42", "location": "deck", "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "occupied"}]},
        {"id": "S43", "location": "deck", "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "off-screen"}]},
        {"id": "S44", "location": "deck", "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "visible-empty"}]},
    ]})
    assert len(c2) == 1 and c2[0]["type"] == "VANISHING_CAST_OR_PROP", f"Case 2 failed: {c2}"

    # Case 3 (Control): Clean V3 repaired S39 -> S40 (no backwards tail) -> S42 -> S43 -> S44 (occupied!) -> MUST PASS (0 flags)!
    c3 = validate_ledger({"shots": [
        {"id": "S39", "location": "deck",
         "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "occupied"}],
         "poses": [{"entity": "pip", "anchor": "right_chair", "facing": "toward_table", "tail_side": "chair_back"}]},
        {"id": "S40_v3", "location": "deck",
         "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "occupied"}]},
        {"id": "S42", "location": "deck",
         "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "occupied"}]},
        {"id": "S43", "location": "deck",
         "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "off-screen"}]},
        {"id": "S44_v3", "location": "deck",
         "zones": [{"zone": "under_table", "entity": "kitten_and_bunny", "state": "occupied"}]},
    ]})
    assert len(c3) == 0, f"Case 3 control failed: {c3}"

    # Case 4 (Control): Legitimate 180-deg reverse angle (object-relative stays chair_back!) -> MUST PASS!
    c4 = validate_ledger({"shots": [
        {"id": "A", "location": "deck", "poses": [{"entity": "pip", "anchor": "right_chair", "facing": "toward_table", "tail_side": "chair_back"}]},
        {"id": "B_reverse", "location": "deck", "poses": [{"entity": "pip", "anchor": "right_chair", "facing": "toward_table", "tail_side": "chair_back"}]},
    ]})
    assert len(c4) == 0, f"Case 4 reverse-angle control failed: {c4}"

    # Case 5 (Control): Occluded zone stays valid without false vanishing alarm -> MUST PASS!
    c5 = validate_ledger({"shots": [
        {"id": "A", "location": "deck", "zones": [{"zone": "under_table", "entity": "kitten", "state": "occupied"}]},
        {"id": "B", "location": "deck", "zones": [{"zone": "under_table", "entity": "kitten", "state": "occluded"}]},
    ]})
    assert len(c5) == 0, f"Case 5 occlusion control failed: {c5}"

    # Case 6 (Control): Explicit exit allows visible-empty cleanly -> MUST PASS!
    c6 = validate_ledger({"shots": [
        {"id": "A", "location": "deck", "zones": [{"zone": "under_table", "entity": "kitten", "state": "occupied"}]},
        {"id": "B", "location": "deck", "explicit_exits": ["kitten"], "zones": [{"zone": "under_table", "entity": "kitten", "state": "visible-empty"}]},
    ]})
    assert len(c6) == 0, f"Case 6 explicit-exit control failed: {c6}"

    # Case 7 (Control): Explicit repose allows pose change cleanly -> MUST PASS!
    c7 = validate_ledger({"shots": [
        {"id": "A", "location": "deck", "poses": [{"entity": "pip", "anchor": "right_chair", "tail_side": "chair_back"}]},
        {"id": "B", "location": "deck", "explicit_reposes": ["pip"], "poses": [{"entity": "pip", "anchor": "right_chair", "tail_side": "curled_in_lap"}]},
    ]})
    assert len(c7) == 0, f"Case 7 explicit-repose control failed: {c7}"

    print("SELF-TEST PASS (7/7): 2 real historical contradictions caught, 5 controls clean (0 false alarms)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger", nargs="?", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    assert args.ledger and args.ledger.exists(), "Pass a ledger JSON path or --self-test"
    findings = validate_ledger(json.loads(args.ledger.read_text(encoding="utf-8")))
    print(json.dumps({"findings_count": len(findings), "findings": findings}, indent=2))
    if findings:
        sys.exit(1)


if __name__ == "__main__":
    main()
