"""Check the frozen T2 count diagnostics for all three trackers and four filters."""
import argparse
import json
from pathlib import Path

from applecounter.experiments.t2 import verify_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    args = parser.parse_args()
    archive = Path(__file__).resolve().parents[1] / "report/experiments/count_t2.json"
    reference = json.loads(archive.read_text(encoding="utf-8"))["results"]
    for name, count in verify_counts(args.gt, args.tracks, reference).items():
        print(name, count, "configurations matched")
