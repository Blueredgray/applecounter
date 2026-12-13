import pytest

from applecounter.eval.relink import relink


def scene(ids):
    frames = []
    for t, tid in enumerate(ids):
        x = t * 10
        frame = {k: [x, k*10, x+10, k*10+10] for k in (10, 11, 12)}
        if tid is not None:
            frame[tid] = [x, 0, x+10, 10]
        frames.append(frame)
    return frames


def test_chain_motion_and_preserved_boxes():
    raw = scene([0]*3 + [None] + [1]*3 + [None] + [2]*3)
    pred, links = relink(raw, max_gap=1)
    assert links == [(0, 1), (1, 2)]
    assert pred[-1][0] == raw[-1][2]
    assert 0 not in raw[-1] and 0 not in pred[3]
    assert relink(raw, compensate=False)[1] == []
    assert relink(raw, max_gap=0)[1] == []


def test_reference_and_size_guards():
    raw = scene([0]*3 + [1]*3)
    assert relink(raw, max_gap=0)[1] == [(0, 1)]
    raw[3][1][2] += 6
    assert not relink(raw)[1]
    raw[3][1][2] -= 6
    del raw[3][10]
    assert not relink(raw)[1]
    with pytest.raises(ValueError):
        relink([{0: [1, 1, 1, 2]}])


def test_mutual_best_no_two_to_one():
    raw = scene([0]*3 + [1]*3)
    for frame in raw[:3]:
        frame[2] = frame[0]
    pred, links = relink(raw)
    assert links == [(0, 1)]
    assert [len(f) for f in pred] == [len(f) for f in raw]


def test_stitch_saved_run(tmp_path):
    import runpy
    from pathlib import Path

    compare = runpy.run_path(str(Path(__file__).parents[1] / "scripts/compare_gaps.py"))["compare"]
    frames = scene([0]*3 + [1]*3)
    (tmp_path / "per_frame.csv").write_text("frame\n0\n1\n2\n3\n4\n5\n")
    with (tmp_path / "tracks_frame.csv").open("w") as tracks, (tmp_path / "gt.txt").open("w") as gt:
        tracks.write("frame,track_id,x1,y1,x2,y2\n")
        for t, frame in enumerate(frames):
            for tid, (x, y, x2, y2) in frame.items():
                tracks.write(f"{t},{tid},{x},{y},{x2},{y2}\n")
                gt.write(f"{t+1},{tid or 1},{x},{y},10,10,1,1,1\n")
    rows = compare(tmp_path, tmp_path / "gt.txt", 15, stitch=True)["results"]
    assert rows["local"]["links"] == [(0, 1)]
    assert rows["raw"]["signed_error"] == rows["static"]["signed_error"] == 1
    assert rows["local"]["signed_error"] == 0
    assert rows["local"]["idf1"] == 1


def test_nearest_five_override_distant_majority():
    raw = scene([0]*3 + [1]*3)
    for frame in raw:
        for i in range(20, 28):
            frame[i] = [0, i*10, 10, i*10+10]
    assert relink(raw)[1] == [(0, 1)]


def test_time_penalty_prefers_earlier_close_candidate():
    raw = scene([0]*3 + [None]*3 + [1]*3)
    for t in (3, 4, 5):
        x = t * 10 + 0.2
        raw[t][2] = [x, 0, x+10, 10]
    assert (0, 2) in relink(raw)[1]
