"""Detection recall by typical apparent object size on annotated video."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def size_recall(gt: Sequence[Mapping[int, np.ndarray]], detections: Sequence[np.ndarray],
                *, limits=(40, 80), iou_threshold=0.5) -> dict:
    """Assign one size bin per GT identity; count frame hits and unique hits.

    Input is a dense sequence of xyxy GT maps and Nx4 detection arrays. Matching
    maximizes cardinality first, then total IoU, across all bins in each frame.
    """
    if len(gt) != len(detections) or not gt:
        raise ValueError("Expected equal nonempty sequences")
    lo, hi = limits
    if not 0 < lo < hi < np.inf or not 0 < iou_threshold <= 1:
        raise ValueError("Invalid size or IoU thresholds")
    sizes = defaultdict(list)
    hits = Counter()
    n_predictions = 0
    for truth, preds in zip(gt, detections):
        boxes = np.asarray(list(truth.values()), dtype=float).reshape(len(truth), 4)
        pred = np.asarray(preds, dtype=float)
        for array in (boxes, pred):
            if (array.ndim != 2 or array.shape[1] != 4 or not np.isfinite(array).all()
                    or np.any(array[:, 2:] <= array[:, :2])):
                raise ValueError("Expected finite positive-area Nx4 boxes")
        n_predictions += len(pred)
        area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        for tid, side in zip(truth, np.sqrt(area)):
            sizes[tid].append(side)
        if not len(boxes) or not len(pred):
            continue
        lt = np.maximum(boxes[:, None, :2], pred[None, :, :2])
        rb = np.minimum(boxes[:, None, 2:], pred[None, :, 2:])
        intersection = np.prod(np.maximum(rb - lt, 0), axis=2)
        pred_area = np.prod(pred[:, 2:] - pred[:, :2], axis=1)
        iou = intersection / (area[:, None] + pred_area - intersection)
        scores = np.where(iou >= iou_threshold, min(iou.shape) + 1 + iou, 0)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        ids = list(truth)
        hits.update(ids[i] for i, j in zip(rows, cols) if scores[i, j] > 0)

    groups = {"small": [], "medium": [], "large": [], "all": list(sizes)}
    for tid, sides in sizes.items():
        median = np.median(sides)
        groups["small" if median < lo else "medium" if median < hi else "large"].append(tid)
    result = {}
    for name, ids in groups.items():
        observations = sum(len(sizes[k]) for k in ids)
        tp = sum(hits[k] for k in ids)
        covered = sum(hits[k] > 0 for k in ids)
        result[name] = dict(ids=len(ids), covered=covered, observations=observations, tp=tp,
                            recall=tp / observations if observations else None,
                            id_recall=covered / len(ids) if ids else None)
    return dict(limits=list(limits), iou_threshold=iou_threshold, groups=result,
                predictions=n_predictions, fp=n_predictions - result["all"]["tp"])
