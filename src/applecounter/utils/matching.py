"""One-to-one assignment for cross-detector fusion and diagnostic metrics."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_iou(overlap: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Maximize pair count first, then total IoU, including the threshold."""
    if overlap.ndim != 2 or not 0 < threshold <= 1:
        raise ValueError("Expected an IoU matrix and a threshold in (0, 1]")
    # One extra valid edge outweighs any possible gain in summed IoU.
    valid = overlap >= threshold
    scores = np.where(valid, min(overlap.shape) + 1 + overlap.astype(float), 0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]
