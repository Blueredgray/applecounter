"""Offline interpolation between two observations of the same track."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..utils.geometry import iou_matrix


def fill_gaps(frames: Sequence[Mapping[int, np.ndarray]], max_gap: int = 5,
              collision_iou: float | None = 0.5, *, supported: bool = False) -> list[dict[int, np.ndarray]]:
    """Return a copy, linearly filling short bounded gaps without changing IDs.

    Reject the entire gap if a proposed box conflicts with any observed box.
    Synthetic boxes never influence other candidates. Use None for no veto.
    With supported=True, require an adjacent observation on each outer flank.
    """
    if not isinstance(max_gap, int) or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer")
    if collision_iou is not None and not 0 < collision_iou <= 1:
        raise ValueError("collision_iou must be in (0, 1] or None")
    result = [dict(frame) for frame in frames]
    last = {}
    for end, frame in enumerate(frames):
        for tid, box in frame.items():
            start = last.get(tid)
            last[tid] = end
            if start is None or not 1 < end - start <= max_gap + 1:
                continue
            if supported and (start == 0 or end + 1 == len(frames)
                              or tid not in frames[start - 1] or tid not in frames[end + 1]):
                continue
            left = np.asarray(frames[start][tid], dtype=float)
            right = np.asarray(box, dtype=float)
            candidates = {}
            for t in range(start + 1, end):
                candidate = left + (right - left) * ((t - start) / (end - start))
                if collision_iou is not None and frames[t]:
                    overlap = iou_matrix([candidate], list(frames[t].values()))
                    if np.any(overlap >= collision_iou):
                        break
                candidates[t] = candidate
            else:
                for t, candidate in candidates.items():
                    result[t][tid] = candidate
    return result
