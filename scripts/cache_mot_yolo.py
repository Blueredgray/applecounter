"""Generate one full-rate detector cache for a numbered MOT image sequence."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from applecounter.config import Config
from applecounter.detect.cache import DetectionCache
from applecounter.detect.yolo import YoloDetector
from applecounter.utils.provenance import detection_cache_metadata, package_versions, sha256_file


def generate(images: Path, weights: Path, expected_sha256: str, imgsz: int, output: Path):
    if output.exists():
        raise FileExistsError(output)
    if imgsz <= 0 or imgsz % 32:
        raise ValueError("Expected a positive multiple of 32")
    if sha256_file(weights) != expected_sha256:
        raise ValueError("Unexpected checkpoint SHA-256")
    paths = [p for p in images.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    paths.sort(key=lambda p: int(p.stem))
    if not paths or [int(p.stem) for p in paths] != list(range(1, len(paths)+1)):
        raise ValueError("Expected a complete numbered MOT sequence starting at 1")
    cfg = Config({"project": {"device": "cpu"}, "video": {"frame_stride": 1},
                  "detector": {"name": "yolo", "yolo": {"weights": str(weights.resolve()),
                               "imgsz": imgsz, "class_id": 0, "conf": 0.25, "iou": 0.45,
                               "max_det": 300, "half": False, "augment": False}}})
    metadata = detection_cache_metadata(cfg, images)
    original = metadata.copy()
    metadata["packages"] = package_versions()
    metadata["device"] = cfg.get("project.device")
    detector = YoloDetector(cfg)
    if detector.model.names != {0: "apple"} or detector.model.task != "detect":
        raise ValueError("Expected a single-class apple detector")
    cache = DetectionCache(metadata)
    for t, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        cache.add(t, detector.detect(image))
    if detection_cache_metadata(cfg, images) != original:
        raise ValueError("Source or weights changed during inference")
    cache.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Trusted checkpoint digest")
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.images, args.weights, args.sha256, args.imgsz, args.out)
