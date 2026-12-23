"""Generate one full-rate detector cache for a numbered MOT image sequence."""
import argparse
from pathlib import Path

from applecounter.detect.mot_cache import generate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Trusted checkpoint digest")
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.images, args.weights, args.sha256, args.imgsz, args.out)
