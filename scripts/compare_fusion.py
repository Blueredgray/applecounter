"""Measure complementary detection coverage on aligned raw MOT frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from applecounter.data.mot import read_mot_gt
from applecounter.detect.cache import DetectionCache
from applecounter.detect.fusion import fuse_caches
from applecounter.eval.size_recall import size_recall
from applecounter.utils.geometry import iou_matrix
from applecounter.utils.provenance import sha256_file


def measure(cache, gt, cutoff=0.0):
    total = matched = targets = 0
    covered = set()
    for t, boxes in cache.items():
        boxes = boxes[boxes[:, 4] >= cutoff]
        truth = gt[t]
        targets += len(truth)
        total += len(boxes)
        if not len(boxes):
            continue
        overlap = iou_matrix(list(truth.values()), boxes[:, :4])
        covered.update(g for g, ok in zip(truth, (overlap >= .5).any(axis=1)) if ok)
        valid = overlap >= .5
        rows, cols = linear_sum_assignment(valid.astype(float), maximize=True)
        matched += int(valid[rows, cols].sum())
    return {"tp": matched, "fp": total - matched, "fn": targets - matched,
            "f1": 2 * matched / (total + targets), "any_overlap_ids": len(covered)}, covered


def check_resolution_pair(a, b):
    """Require matching detector settings and model bytes except for input size."""
    protocols = []
    sizes = []
    for source in (a, b):
        meta = source.metadata
        yolo = dict(meta.get("detector", {}).get("yolo", {}))
        sizes.append(yolo.pop("imgsz", None))
        yolo.pop("weights", None)
        packages = meta.get("packages", {})
        versions = {k: packages.get(k) for k in ("torch", "ultralytics", "python", "numpy")}
        required = {"max_det", "half", "augment", "class_id", "conf", "iou"}
        if (not meta.get("weights_sha256") or not meta.get("device") or not all(versions.values())
                or meta.get("detector", {}).get("name") != "yolo" or not required.issubset(yolo)):
            raise ValueError("Incomplete resolution protocol")
        protocols.append((meta["weights_sha256"], meta["device"], versions, yolo))
    if (protocols[0] != protocols[1] or sizes[0] == sizes[1]
            or not all(isinstance(n, int) and n > 0 for n in sizes)):
        raise ValueError("Expected two sizes of the same model with matching settings")
    return {"sizes": sizes, "weights_sha256": protocols[0][0], "device": protocols[0][1],
            "versions": protocols[0][2], "settings": protocols[0][3]}


def compare(primary: Path, secondary: Path, gt_file: Path, *, by_size=False, resolution=False,
            confirmation=False):
    a, b = DetectionCache.load(primary), DetectionCache.load(secondary)
    protocol = check_resolution_pair(a, b) if resolution else None
    video = a.metadata.get("video") or {}
    if video.get("resize") or video.get("rotate90") or video.get("frame_stride") != 1:
        raise ValueError("This evaluation requires original untransformed full-rate frames")
    detections, gt = read_mot_gt(gt_file)
    if list(a) != list(range(len(a))) or set(gt) != set(a) or not len(a):
        raise ValueError("Expected complete dense MOT sequence with matching frame indexes")
    if any(min(frame) < 0 or len(frame) != len(detections[t]) for t, frame in gt.items()):
        raise ValueError("Invalid or duplicate MOT identities")
    modes = ("augment", "coords", "score", "blend")
    if confirmation:
        modes += ("weak", "refine", "confirm")
    caches = {mode: fuse_caches(a, b, mode=mode) for mode in modes}
    results = {}
    results["primary"], left = measure(a, gt)
    results["secondary"], right = measure(b, gt)
    for name, cache in caches.items():
        results[name], _ = measure(cache, gt)
    all_caches = {"primary": a, "secondary": b, **caches}
    at_035 = {name: measure(source, gt, cutoff=0.35)[0] for name, source in all_caches.items()}
    report = {"at_conf_035": at_035, "sha256": {"primary": sha256_file(primary), "secondary": sha256_file(secondary),
                       "gt": sha256_file(gt_file)}, "frames": len(a), "results": results,
            "both": len(left & right), "only_primary": len(left - right),
            "only_secondary": len(right - left), "neither": len(set().union(*gt.values()) - left - right)}

    if confirmation:
        report["crossed_035"] = {
            name: sum(int(np.count_nonzero((boxes[:, 4] < .35) & (caches[name].get(t)[:, 4] >= .35)))
                      for t, boxes in a.items())
            for name in ("weak", "refine", "confirm")
        }
    if protocol:
        report["resolution"] = protocol
    if by_size or resolution:
        truth = [gt[t] for t in a]
        report["by_size"] = {
            name: size_recall(truth, [boxes[:, :4] for _, boxes in source.items()])
            for name, source in all_caches.items()
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "secondary", "gt"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--by-size", action="store_true", help="Include recall by median GT object size")
    parser.add_argument("--resolution", action="store_true", help="Require a controlled resolution comparison")
    parser.add_argument("--confirmation", action="store_true", help="Also test primary-only fusion modes")
    args = parser.parse_args()
    print(json.dumps(compare(args.primary, args.secondary, args.gt, by_size=args.by_size,
                             resolution=args.resolution, confirmation=args.confirmation), indent=2))
