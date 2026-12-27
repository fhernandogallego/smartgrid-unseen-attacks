"""Descriptive audit of labeled GOOSE frames in the retained TU Delft runs.

python 18_goose_audit.py --raw data/raw/tud_cpps --data data/processed/tud_cpps_net
Reads local files only. The comparison unit is a captured frame, not a window.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy

import pandas as pd


def audit(raw, data):
    reader = runpy.run_path(str(Path(__file__).with_name("14_tud_network.py")))
    scenarios = next(raw.rglob("Scenarios"))
    runs = pd.read_csv(data / "runs.csv")
    selected = runs.loc[runs.scenario == "GOOSE Injection", "run"]
    if selected.empty or not selected.is_unique:
        raise ValueError("Expected distinct GOOSE Injection runs in runs.csv")
    frames = Counter()
    counts = {key: Counter(total=0, below_max=0, below_previous=0)
              for key in ("injected", "legitimate")}
    for run in selected:
        capture, = (p for p in (scenarios / run).glob("*.pcapng") if "attacker" not in p.name)
        rows = pd.read_csv(capture.with_name(capture.stem + "_labels.csv"))
        labels = rows[["frame_number", "label"]].itertuples(index=False, name=None)
        maximum, previous = {}, {}
        packets = reader["blocks"](capture)
        for number, ((_, packet), (index, label)) in enumerate(zip(packets, labels, strict=True), 1):
            if index != number or label not in (0, 1):
                raise ValueError(f"{run}: invalid annotation at frame {number}")
            offset = 14
            while packet[offset - 2:offset] == b"\x81\x00":
                offset += 4
            if packet[offset - 2:offset] != b"\x88\xb8":
                if label:
                    raise ValueError(f"{run}: unexpected positive outside GOOSE")
                continue
            reference, state, _ = reader["goose_fields"](packet[offset + 8:])
            if reference is None or state is None:
                raise ValueError(f"{run}: incomplete GOOSE header at frame {number}")
            stream = packet[offset:offset + 2], reference
            lower = state < maximum.get(stream, state)
            down = state < previous.get(stream, state)
            maximum[stream] = max(state, maximum.get(stream, state))
            previous[stream] = state
            # Only scoring and byte-level diversity use ground truth.
            group = counts["injected" if label else "legitimate"]
            group["total"] += 1
            group["below_max"] += int(lower)
            group["below_previous"] += int(down)
            if label:
                frames[packet] += 1
    return {"runs": len(selected), "distinct_injected_frames": len(frames),
            "multiplicities": sorted(frames.values()), **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.raw, args.data), indent=2))
