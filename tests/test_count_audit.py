import pytest

from applecounter.eval.count_audit import count_audit

A = [0, 0, 6, 6]
B = [20, 0, 26, 6]


def test_equal_counts_hide_miss_and_fragment():
    r = count_audit([{0: A, 3: B}, {1: A}], [{5: A, 6: B}, {5: A}], [0, 1, 2])
    assert r["signed_error_in_scope"] == 0
    assert r["counted_ids_outside_scope"] == 1
    assert r["gt_without_edge"] == r["counted_with_edge_unpaired"] == 1
    assert r["pair_f1"] == 0.5


def test_cardinality_before_iou_and_inclusive_threshold():
    r = count_audit([{0: A, 1: [-2, 0, 4, 6]}], [{2: A, 3: [2, 0, 8, 6]}], [0, 1])
    assert r["matched_pairs"] == 2


def test_conflict_and_nonconsecutive_hits():
    pred = [{1: A}, {1: B}, {1: A}]
    gt = [{2: A}, {3: B}, {2: A}]
    assert count_audit(pred, gt, [1])["gt_with_edge_unpaired"] == 1
    assert count_audit(pred, gt, [1], min_hits=2)["matched_pairs"] == 1
    assert count_audit(pred, gt, [1], min_hits=3)["counted_without_edge"] == 1


def test_empty_frames_and_invalid_arguments():
    assert count_audit([{}], [{}], [])["pair_f1"] is None
    assert count_audit([{0: A}], [{}], [0])["signed_error_in_scope"] == 1
    assert count_audit([{}], [{1: A}], [])["signed_error_in_scope"] == -1
    with pytest.raises(ValueError):
        count_audit([{}], [], [])
    with pytest.raises(ValueError):
        count_audit([], [], [], iou_thr=0)
    with pytest.raises(ValueError):
        count_audit([], [], [], min_hits=0)


def test_merged_fragment_is_in_scope_without_anchor():
    r = count_audit([{7: A}], [{5: A}], [1], merged_ids={7: 1})
    assert r["matched_pairs"] == 1
    assert r["counted_ids_outside_scope"] == 0
    with pytest.raises(ValueError):
        count_audit([{7: A, 1: B}], [{}], [1], merged_ids={7: 1})
