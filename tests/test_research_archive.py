import csv
import json
from pathlib import Path

import pytest

from applecounter.experiments.t2 import checked_add, read_gt, read_tracks

REPORT = Path(__file__).parents[1] / "report"


def archive(name):
    return json.loads((REPORT / "experiments" / f"{name}.json").read_text(encoding="utf-8"))


def test_partner_matrix_coverage():
    with (REPORT / "results_all.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    keys = {(r["dataset"], r["sequence"], r["detector"], r["tracker"]) for r in rows}
    assert len(rows) == len(keys) == 102
    assert sum(r["dataset"] == "t1" for r in rows) == 6
    assert sum(r["dataset"] == "vfc" for r in rows) == 96


def test_repeated_baselines():
    gaps, relink = archive("gap_fill")["results"], archive("relink")["results"]
    for key, row in gaps.items():
        if key.endswith("_raw"):
            for field in ("HOTA", "mota", "idf1", "ids", "id_switches"):
                assert row[field] == relink[key][field]
    confirmation = archive("confirmation")["results"]
    for seq, source, primary in [("t1", "t1_fusion", "yolo8n"), ("t2", "t2_resolution", "640")]:
        original = archive(source)["results"]
        for mode, name in [("raw", primary), ("blend", "blend")]:
            for field in ("audit", "HOTA", "mota", "idf1"):
                assert original[name][field] == confirmation[f"{seq}_{mode}"][field]


def test_t2_archive_alignment():
    hota = archive("hota_t2")["results"]
    counts = archive("count_t2")["results"]
    for tracker, row in hota.items():
        assert len(row["per_alpha"]["HOTA"]) == 19
        assert row["mean"]["HOTA"] == archive("gap_fill")["results"][f"t2_{tracker}_raw"]["HOTA"]
        assert row["ids"] == counts[tracker][0]["tracks"]


def test_t2_file_contract(tmp_path):
    gt = tmp_path / "gt.txt"
    gt.write_text("1,1,1,2,3,4,1,1,1\n")
    assert read_gt(gt, 2) == [{1: (1, 2, 4, 6)}, {}]
    tracks = tmp_path / "tracks.csv"
    tracks.write_text("tracker,frame_index,source_frame_id,track_id,x1,y1,x2,y2\n" +
                      "".join(f"{name},0,1,0,1,2,4,6\n" for name in ("botsort", "bytetrack", "deepsort")))
    frames = read_tracks(tracks, 2)["botsort"]
    assert frames == [{0: (1, 2, 4, 6)}, {}]
    with pytest.raises(ValueError):
        checked_add(frames, 1, 0, (1, 2, 4, 6))
