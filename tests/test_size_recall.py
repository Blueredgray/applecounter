import numpy as np
import pytest

from applecounter.eval.size_recall import size_recall

EMPTY = np.empty((0, 4))


def test_median_size_and_thresholds():
    a, b, c = [0, 0, 20, 20], [0, 0, 60, 60], [100, 0, 180, 80]
    report = size_recall([{1: a, 2: c}, {1: b}], [[a], EMPTY])
    groups = report["groups"]
    assert groups["small"]["recall"] is None
    assert groups["medium"]["id_recall"] == 1
    assert groups["medium"]["recall"] == .5
    assert groups["large"]["ids"] == 1 and groups["large"]["covered"] == 0


def test_competing_bins_and_empty_gt_frame():
    small, large = [0, 0, 35, 35], [0, 0, 41, 41]
    report = size_recall([{1: small, 2: large}, {}], [[large], [large]])
    assert report["groups"]["small"]["tp"] == 0
    assert report["groups"]["medium"]["tp"] == 1
    assert report["fp"] == 1


def test_maximum_cardinality_and_inclusive_iou():
    a, b, c = [0, 0, 6, 6], [2, 0, 8, 6], [-2, 0, 4, 6]
    assert size_recall([{1: a, 2: b}], [[a, c]])["groups"]["all"]["tp"] == 2
    with pytest.raises(ValueError):
        size_recall([{}], [])
    with pytest.raises(ValueError):
        size_recall([{}], [[[1, 0, 1, 2]]])
