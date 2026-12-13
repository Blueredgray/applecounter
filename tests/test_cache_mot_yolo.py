from pathlib import Path
import runpy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from applecounter.detect.cache import DetectionCache
from applecounter.utils.provenance import sha256_file


def test_numbered_cache_and_input_checks(tmp_path, monkeypatch):
    generate = runpy.run_path(str(Path(__file__).parents[1] / "scripts/cache_mot_yolo.py"))["generate"]
    images = tmp_path / "img1"
    images.mkdir()
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"fixture")
    out = tmp_path / "output.npz"
    digest = sha256_file(weights)

    class Detector:
        def __init__(self, cfg):
            assert cfg.get("detector.yolo.imgsz") == 1280
            assert cfg.get("project.device") == "cpu"
            self.model = SimpleNamespace(names={0: "apple"}, task="detect")

        def detect(self, image):
            return np.array([[0, 0, 5, 5, image[0, 0, 0] / 100, 0]])

    monkeypatch.setitem(generate.__globals__, "YoloDetector", Detector)
    cv2.imwrite(str(images / "2.png"), np.full((8, 8, 3), 75, np.uint8))
    with pytest.raises(ValueError, match="complete numbered"):
        generate(images, weights, digest, 1280, out)
    cv2.imwrite(str(images / "1.png"), np.full((8, 8, 3), 50, np.uint8))
    with pytest.raises(ValueError, match="SHA-256"):
        generate(images, weights, "bad", 1280, out)
    generate(images, weights, digest, 1280, out)
    saved = DetectionCache.load(out)
    assert list(saved) == [0, 1]
    assert [saved.get(t)[0, 4] for t in saved] == [.5, .75]
    with pytest.raises(FileExistsError):
        generate(images, weights, digest, 1280, out)
