"""Offline stitching of disjoint tracklets by local image-plane motion."""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np


def relink(frames: Sequence[Mapping[int, np.ndarray]], *, compensate: bool = True,
           max_gap: int = 15) -> tuple[list[dict], list[tuple[int, int]]]:
    """Return relabelled observations and directed links between original IDs.

    Frames must be consecutive, with xyxy boxes in source image coordinates.
    Both variants require three common reference tracks on the endpoint frames.
    """
    if not isinstance(max_gap, int) or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer")
    times = defaultdict(list)
    centers, sizes = {}, {}
    for t, frame in enumerate(frames):
        for tid, box in frame.items():
            b = np.asarray(box, dtype=float)
            if b.shape != (4,) or not np.isfinite(b).all() or np.any(b[2:] <= b[:2]):
                raise ValueError("Expected finite positive-area xyxy boxes")
            times[tid].append(t)
            centers[t, tid] = (b[:2] + b[2:]) / 2
            sizes[t, tid] = b[2:] - b[:2]

    starts = defaultdict(list)
    for tid, obs in times.items():
        if len(obs) >= 3:
            starts[obs[0]].append(tid)
    successors, predecessors = {}, {}
    for left, obs in times.items():
        if len(obs) < 3:
            continue
        t = obs[-1]
        origin = centers[t, left]
        for u in range(t + 1, min(len(frames), t + max_gap + 2)):
            if u not in starts:
                continue
            common = frames[t].keys() & frames[u].keys()
            if len(common) < 3:
                continue
            nearby = sorted(common, key=lambda k: (np.linalg.norm(centers[t, k] - origin), k))[:5]
            shift = np.median([centers[u, k] - centers[t, k] for k in nearby], axis=0)
            expected = origin + shift if compensate else origin
            for right in starts[u]:
                a, b = sizes[t, left], sizes[u, right]
                if np.any(np.maximum(a, b) > 1.5 * np.minimum(a, b)):
                    continue
                scale = (a.prod() * b.prod()) ** 0.25
                distance = np.linalg.norm(centers[u, right] - expected) / scale
                if distance > 0.45:
                    continue
                score = distance + 0.01 * (u - t - 1)
                successors[left] = min(successors.get(left, (np.inf, right)), (score, right))
                predecessors[right] = min(predecessors.get(right, (np.inf, left)), (score, left))

    links = sorted(((i, j) for i, (_, j) in successors.items() if predecessors[j][1] == i),
                   key=lambda pair: (times[pair[0]][-1], pair))
    roots = {}
    for left, right in links:
        roots[right] = roots.get(left, left)
    return [{roots.get(k, k): box for k, box in frame.items()} for frame in frames], links
