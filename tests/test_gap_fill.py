import numpy as np
import pytest

from applecounter.eval.gap_fill import fill_gaps

A = [0, 0, 6, 6]
B = [6, 0, 12, 6]


def test_bounded_and_inclusive():
    frames = [{}, {0: A}, {}, {}, {0: B}, {}]
    result = fill_gaps(frames, max_gap=2)
    np.testing.assert_allclose(result[2][0], [2, 0, 8, 6])
    np.testing.assert_allclose(result[3][0], [4, 0, 10, 6])
    assert not result[0] and not result[-1] and not frames[2]
    assert fill_gaps(frames, max_gap=1) == frames


def test_veto_entire_gap_at_threshold():
    frames = [{0: A}, {}, {1: [2, 0, 8, 6]}, {0: A}]
    assert fill_gaps(frames) == frames
    assert 0 in fill_gaps(frames, collision_iou=None)[1]


def test_no_cross_id_or_cascading_veto():
    assert fill_gaps([{0: A}, {}, {1: A}])[1] == {}
    assert set(fill_gaps([{0: A, 1: B}, {}, {0: B, 1: A}])[1]) == {0, 1}
    with pytest.raises(ValueError):
        fill_gaps([], -1)
    with pytest.raises(ValueError):
        fill_gaps([], collision_iou=0)


def test_saved_mot_comparison(tmp_path):
    import runpy
    from pathlib import Path

    compare = runpy.run_path(str(Path(__file__).parents[1] / "scripts/compare_gaps.py"))["compare"]
    gt = tmp_path / "gt.txt"
    gt.write_text("".join(f"{i},1,0,0,6,6,1,1,1\n" for i in (3, 4, 5)))
    frame_file = tmp_path / "per_frame.csv"
    frame_file.write_text("frame\n2\n3\n4\n")
    (tmp_path / "tracks_frame.csv").write_text(
        "frame,track_id,x1,y1,x2,y2\n2,0,0,0,6,6\n4,0,0,0,6,6\n")
    scores = compare(tmp_path, gt)["results"]
    assert scores["raw"]["fn"] == 1
    assert scores["linear"]["idf1"] == scores["guarded"]["mota"] == 1
    original = gt.read_text()
    for invalid in [original + "3,1,1,1,6,6,1,1,1\n", original.replace(",1,0,0", ",-1,0,0")]:
        gt.write_text(invalid)
        with pytest.raises(ValueError, match="GT identities"):
            compare(tmp_path, gt)
    gt.write_text(original)
    frame_file.write_text("frame\n2\n4\n")
    with pytest.raises(ValueError):
        compare(tmp_path, gt)


def test_supported_requires_both_outer_neighbors():
    frames = [{1: A}, {1: A}, {}, {1: B}, {1: B}]
    assert 1 in fill_gaps(frames, supported=True)[2]
    assert not fill_gaps(frames[1:], supported=True)[1]
    assert not fill_gaps(frames[:-1], supported=True)[2]
