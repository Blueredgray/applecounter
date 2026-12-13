import numpy as np
import pytest

from applecounter.detect.cache import DetectionCache
from applecounter.detect.fusion import fuse_caches, fuse_frame

A = np.array([[0, 0, 7, 7, .25, 0]], dtype=np.float32)
B = np.array([[3, 0, 10, 7, .75, 0], [20, 0, 27, 7, .5, 0]], dtype=np.float32)


def test_inclusive_overlap_and_confidence_weighting():
    plain = fuse_frame(A, B)
    assert np.array_equal(plain, np.vstack([A, B[1]]))
    mixed = fuse_frame(A, B, mode="blend")
    np.testing.assert_allclose(mixed[0], [2.25, 0, 9.25, 7, .75, 0])
    assert np.array_equal(mixed[1], B[1]) and A[0, 0] == 0


def test_empty_and_invalid():
    assert np.array_equal(fuse_frame(A[:0], B), B)
    assert np.array_equal(fuse_frame(A, B[:0]), A)
    for row in ([0, 0, 1, 1, 0, 0], [0, 0, 0, 1, .5, 0], [0, 0, 1, 1, .5, 1]):
        with pytest.raises(ValueError):
            fuse_frame(A, [row])


def test_alignment_and_roundtrip(tmp_path):
    meta = {"source_sha256": "a"*64, "video": {"frame_stride": 1}}
    a, b = DetectionCache(meta), DetectionCache(meta)
    a.add(0, A)
    with pytest.raises(ValueError):
        fuse_caches(a, b)
    b.add(0, B)
    saved = DetectionCache.load(fuse_caches(a, b).save(tmp_path / "test.npz"))
    assert np.array_equal(saved.get(0), fuse_frame(A, B))
    b.metadata["source_sha256"] = "b"*64
    with pytest.raises(ValueError):
        fuse_caches(a, b)


def test_cardinality_wins_over_best_single_iou():
    primary = np.vstack([A, [3, 0, 10, 7, .25, 0]])
    secondary = [[0, 0, 7, 7, .8, 0], [-3, 0, 4, 7, .9, 0]]
    result = fuse_frame(primary, secondary, mode="score")
    np.testing.assert_allclose(result[:, 4], [.9, .8])
    np.testing.assert_array_equal(result[:, :4], primary[:, :4])
    coords = fuse_frame(primary, secondary, mode="coords")
    np.testing.assert_array_equal(coords[:, 4], primary[:, 4])
    assert coords[0, 0] < 0 and coords[1, 0] < 3


def test_mot_coverage(tmp_path):
    import runpy
    from pathlib import Path

    compare = runpy.run_path(str(Path(__file__).parents[1] / "scripts/compare_fusion.py"))["compare"]
    meta = {"source_sha256": "a"*64, "video": {"frame_stride": 1}}
    a, b = DetectionCache(meta), DetectionCache(meta)
    a.add(0, A)
    b.add(0, B)
    gt = tmp_path / "gt.txt"
    gt.write_text("1,1,0,0,7,7,1,1,1\n1,2,20,0,7,7,1,1,1\n")
    report = compare(a.save(tmp_path/"a.npz"), b.save(tmp_path/"b.npz"), gt, by_size=True, confirmation=True)
    assert report["crossed_035"] == {"weak": 1, "refine": 0, "confirm": 1}
    assert report["results"]["weak"] == report["results"]["primary"]
    assert report["by_size"]["augment"]["groups"]["small"]["covered"] == 2
    assert report["only_primary"] == report["only_secondary"] == 1
    assert report["results"]["augment"]["f1"] == 1
    assert report["at_conf_035"]["augment"]["tp"] == 1
    assert report["at_conf_035"]["score"]["tp"] == 2


def test_resolution_protocol_checks():
    import runpy
    from pathlib import Path
    from copy import deepcopy

    check = runpy.run_path(str(Path(__file__).parents[1] / "scripts/compare_fusion.py"))["check_resolution_pair"]
    a = DetectionCache({"weights_sha256": "a"*64, "device": "cpu",
                        "packages": dict(torch="2", ultralytics="8", python="3", numpy="1"),
                        "detector": {"name": "yolo", "yolo": dict(imgsz=640, conf=.25, iou=.45,
                                     class_id=0, half=False, augment=False, max_det=300)}})
    b = deepcopy(a)
    with pytest.raises(ValueError):
        check(a, b)
    b.metadata["detector"]["yolo"]["imgsz"] = 1280
    assert check(a, b)["sizes"] == [640, 1280]
    for key, value in (("weights_sha256", "b"*64), ("device", "mps"), ("packages", {})):
        changed = deepcopy(b)
        changed.metadata[key] = value
        with pytest.raises(ValueError):
            check(a, changed)
    b.metadata["detector"]["yolo"]["conf"] = .5
    with pytest.raises(ValueError):
        check(a, b)


@pytest.mark.parametrize("mode", ["weak", "refine", "confirm"])
def test_confirmation_preserves_primary_rows(mode):
    assert fuse_frame(A[:0], B, mode=mode).shape == (0, 6)
    assert np.array_equal(fuse_frame(A, B[:0], mode=mode), A)
    result = fuse_frame(A, B, mode=mode)
    assert len(result) == 1
    assert result[0, 0] == (0 if mode == "weak" else 2.25)
    assert result[0, 4] == (.25 if mode == "refine" else .75)
    for score in (.35, .6):
        strong = A.copy()
        strong[0, 4] = score
        assert fuse_frame(strong, B, mode=mode)[0, 4] == strong[0, 4]
