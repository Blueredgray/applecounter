import numpy as np
import pytest

from applecounter.utils.matching import match_iou


def test_cardinality_then_sum():
    assert match_iou(np.array([[1, .5], [.5, 0]]), .5) == [(0, 1), (1, 0)]
    assert match_iou(np.array([[.8, .9], [.7, .9]]), .5) == [(0, 0), (1, 1)]
    assert match_iou(np.empty((0, 2)), .5) == []
    with pytest.raises(ValueError):
        match_iou(np.eye(2), 0)
