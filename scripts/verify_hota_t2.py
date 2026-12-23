"""Recompute the archived T2 HOTA report using an isolated TrackEval checkout."""
import argparse
import json
from pathlib import Path

from applecounter.experiments.t2 import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "gt", "tracks"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.checkout, args.gt, args.tracks)
    archive = Path(__file__).resolve().parents[1] / "report/experiments/hota_t2.json"
    if result != json.loads(archive.read_text(encoding="utf-8")):
        raise SystemExit("HOTA output differs from the archived report")
    for name, row in result["results"].items():
        print(name, round(row["mean"]["HOTA"], 5))
