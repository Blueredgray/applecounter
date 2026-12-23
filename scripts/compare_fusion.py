"""Measure complementary detection coverage on aligned raw MOT frames."""
import argparse
import json
from pathlib import Path

from applecounter.experiments.detections import compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "secondary", "gt"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--by-size", action="store_true", help="Include recall by median GT object size")
    parser.add_argument("--resolution", action="store_true", help="Require a controlled resolution comparison")
    parser.add_argument("--confirmation", action="store_true", help="Also test primary-only fusion modes")
    args = parser.parse_args()
    print(json.dumps(compare(args.primary, args.secondary, args.gt, by_size=args.by_size,
                             resolution=args.resolution, confirmation=args.confirmation), indent=2))
