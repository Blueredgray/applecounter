"""Offline gap ablation on a saved, full-rate AppleCounter run with dense MOT GT."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from applecounter.data.mot import mot_identity_stats, read_mot_gt
from applecounter.eval.gap_fill import fill_gaps
from applecounter.eval.mot import motchallenge_metrics
from applecounter.eval.relink import relink


def compare(run: Path, gt_file: Path, max_gap: int = 5, *, stitch: bool = False) -> dict:
    frame_file = run / "per_frame.csv"
    track_file = run / "tracks_frame.csv"
    with frame_file.open(newline="") as stream:
        indexes = [int(row["frame"]) for row in csv.DictReader(stream)]
    if not indexes or indexes != list(range(indexes[0], indexes[0] + len(indexes))):
        raise ValueError("Expected consecutive source frames in order")
    frames = [{} for _ in indexes]
    with track_file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            offset = int(row["frame"]) - indexes[0]
            tid = int(row["track_id"])
            box = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
            if tid < 0 or not 0 <= offset < len(frames) or tid in frames[offset]:
                raise ValueError("Invalid frame or duplicate track ID")
            if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                raise ValueError("Invalid track box")
            frames[offset][tid] = box
    detections, gt = read_mot_gt(gt_file)
    if indexes[0] < 0 or not set(indexes).issubset(gt):
        raise ValueError("This comparison requires dense MOT ground truth on processed frames")
    for i in indexes:
        if min(gt[i]) < 0 or len(detections[i]) != len(gt[i]):
            raise ValueError("Expected distinct nonnegative GT identities within each frame")
    if not mot_identity_stats({i: gt[i] for i in indexes})["tracking_gt_valid"]:
        raise ValueError("Expected persistent GT identities")
    result = {}
    links = {}
    if stitch:
        variants = {"raw": frames}
        for name in ("static", "local"):
            variants[name], links[name] = relink(frames, max_gap=max_gap, compensate=name == "local")
    else:
        variants = {"raw": frames, "linear": fill_gaps(frames, max_gap, None),
                    "guarded": fill_gaps(frames, max_gap, 0.5),
                    "supported": fill_gaps(frames, max_gap, 0.5, supported=True)}
    for label, pred in variants.items():
        scores = motchallenge_metrics(pred, [gt[i] for i in indexes])
        result[label] = {k: scores[k] for k in ("mota", "idf1", "fp", "fn", "id_switches", "n_gt")}
        result[label].update(observations=sum(map(len, pred)), ids=len(set().union(*pred)))
        if stitch:
            result[label]["links"] = links.get(label, [])
            result[label]["signed_error"] = result[label]["ids"] - scores["n_gt"]
    return {"frames": len(indexes), "first_frame": indexes[0], "max_gap": max_gap,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (frame_file, track_file, gt_file)}, "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True, help="MOT gt.txt")
    parser.add_argument("--max-gap", type=int, default=5)
    parser.add_argument("--stitch", action="store_true", help="Compare ID stitching instead of interpolation")
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.gt, args.max_gap, stitch=args.stitch), indent=2, allow_nan=False))
