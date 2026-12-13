"""Diagnose cancellation between missed and surplus IDs on annotated frames."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ..utils.geometry import iou_matrix


def count_audit(
    pred_frames: Sequence[Mapping[int, np.ndarray]],
    gt_frames: Sequence[Mapping[int, np.ndarray]],
    counted_ids: Iterable[int],
    iou_thr: float = 0.5,
    min_hits: int = 1,
    merged_ids: Mapping[int, int] | None = None,
) -> dict:
    """Match counted IDs to GT once per sequence, within the supplied frames."""
    if len(pred_frames) != len(gt_frames):
        raise ValueError("Frame counts differ")
    if not 0 < iou_thr <= 1 or not isinstance(min_hits, int) or min_hits < 1:
        raise ValueError("Expected 0 < IoU <= 1 and a positive integer min_hits")

    counted = set(counted_ids)
    aliases = merged_ids or {}
    seen, targets = set(), set()
    hits = Counter()
    for pred, gt in zip(pred_frames, gt_frames):
        boxes = {}
        for source, box in pred.items():
            target = aliases.get(source, source)
            if target in counted:
                if target in boxes:
                    raise ValueError("Merged fragments overlap in time")
                boxes[target] = box
        pids = sorted(boxes)
        gids = sorted(gt)
        seen.update(pids)
        targets.update(gids)
        if not pids or not gids:
            continue
        iou = iou_matrix([gt[g] for g in gids], [boxes[p] for p in pids])
        # One extra valid match outweighs any difference in summed IoU.
        scores = np.where(iou >= iou_thr, min(iou.shape) + 1.0 + iou.astype(float), 0)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        for i, j in zip(rows, cols):
            if scores[i, j] > 0:
                hits[gids[i], pids[j]] += 1

    edges = [(g, p) for (g, p), n in hits.items() if n >= min_hits]
    gi = {g: i for i, g in enumerate(sorted(targets))}
    pi = {p: i for i, p in enumerate(sorted(seen))}
    pairs = 0
    if edges:
        rows = [gi[g] for g, _ in edges]
        cols = [pi[p] for _, p in edges]
        graph = csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(len(gi), len(pi)))
        assignment = maximum_bipartite_matching(graph, perm_type="column")
        pairs = int(np.count_nonzero(assignment >= 0))
    linked_gt = len({g for g, _ in edges})
    linked_pred = len({p for _, p in edges})
    total = len(targets) + len(seen)
    return {
        "frames": len(gt_frames),
        "iou_threshold": iou_thr,
        "min_hits": min_hits,
        "gt_ids": len(targets),
        "counted_ids_in_scope": len(seen),
        "counted_ids_outside_scope": len(counted - seen),
        "signed_error_in_scope": len(seen) - len(targets),
        "matched_pairs": pairs,
        "gt_without_edge": len(targets) - linked_gt,
        "gt_with_edge_unpaired": linked_gt - pairs,
        "counted_without_edge": len(seen) - linked_pred,
        "counted_with_edge_unpaired": linked_pred - pairs,
        "pair_f1": 2 * pairs / total if total else None,
    }
