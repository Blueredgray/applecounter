"""Offline gap ablation on a saved, full-rate AppleCounter run with dense MOT GT."""
import argparse
import json
from pathlib import Path

from applecounter.experiments.trajectories import compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True, help="MOT gt.txt")
    parser.add_argument("--max-gap", type=int, default=5)
    parser.add_argument("--stitch", action="store_true", help="Compare ID stitching instead of interpolation")
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.gt, args.max_gap, stitch=args.stitch), indent=2, allow_nan=False))
