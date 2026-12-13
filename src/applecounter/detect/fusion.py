"""Combine two single-class detection caches in identical image coordinates."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cache import DetectionCache
from ..utils.geometry import iou_matrix


def fuse_frame(primary, secondary, *, mode="augment", threshold=0.4):
    """Fuse one-to-one overlaps. Confirmation modes keep only primary rows."""
    primary_only = mode in ("weak", "refine", "confirm")
    if not primary_only and mode not in ("augment", "coords", "score", "blend"):
        raise ValueError("Unknown fusion mode")
    if not 0 < threshold <= 1:
        raise ValueError("Expected 0 < threshold <= 1")
    a, b = (np.asarray(x, dtype=np.float32) for x in (primary, secondary))
    for boxes in (a, b):
        if (boxes.ndim != 2 or boxes.shape[1] != 6 or not np.isfinite(boxes).all()
                or np.any(boxes[:, 2:4] <= boxes[:, :2]) or np.any(boxes[:, 5] != 0)
                or np.any(boxes[:, 4] <= 0) or np.any(boxes[:, 4] > 1)):
            raise ValueError("Expected Nx6 valid xyxy, confidence in (0,1], class 0")
    if not len(a) or not len(b):
        return a.copy() if primary_only else np.concatenate([a, b])
    overlap = iou_matrix(a[:, :4], b[:, :4])
    result = a.copy()
    if mode != "augment":
        scores = np.where(overlap >= threshold, min(overlap.shape) + 1 + overlap.astype(float), 0)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        for i, j in zip(rows, cols):
            if scores[i, j] > 0:
                x, y = a[i, 4], b[j, 4]
                if mode in ("coords", "blend", "refine", "confirm"):
                    result[i, :4] = (x * a[i, :4] + y * b[j, :4]) / (x + y)
                if mode in ("score", "blend") or (mode in ("weak", "confirm") and x < np.float32(0.35)):
                    result[i, 4] = max(x, y)
    if primary_only:
        return result
    return np.concatenate([result, b[overlap.max(axis=0) < threshold]])


def fuse_caches(primary: DetectionCache, secondary: DetectionCache, *, mode="augment",
                threshold=0.4) -> DetectionCache:
    """Check alignment before fusion. Retain both input metadata records."""
    for field in ("source_sha256", "video"):
        value = primary.metadata.get(field)
        if not value or value != secondary.metadata.get(field):
            raise ValueError(f"Missing or incompatible {field}")
    if not len(primary) or list(primary) != list(secondary):
        raise ValueError("Caches must cover identical ordered frames")
    result = DetectionCache({
        "source_sha256": primary.metadata["source_sha256"],
        "video": primary.metadata["video"],
        "fusion": {"mode": mode, "threshold": threshold,
                   "primary": primary.metadata, "secondary": secondary.metadata},
    })
    for t, frame in primary.items():
        result.add(t, fuse_frame(frame, secondary.get(t), mode=mode, threshold=threshold))
    return result
