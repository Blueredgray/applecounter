"""Validate archived T2 tracks and replay count and HOTA metrics."""
from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

COMMIT = '12c8791b303e0a0b50f753af204249e622d0281a'
GT_HASH = '3cc7dcf3c4e4995618d4dc794496e2e2bc4dbf2efa6cb1ef5034d6abd1b1b1d7'
TRACK_HASH = 'baece365ee6af0fac62581cd4ae009bbf72b1756607cbc19e2874fc747784be6'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_add(frames, frame, ident, box):
    if not 1 <= frame <= len(frames) or ident < 0:
        raise ValueError('frame or ID outside valid range')
    if not all(math.isfinite(x) for x in box) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('invalid box')
    if ident in frames[frame - 1]:
        raise ValueError('duplicate ID within frame')
    frames[frame - 1][ident] = box


def read_gt(path, n_frames):
    frames = [{} for _ in range(n_frames)]
    with path.open(newline='') as f:
        for row in csv.reader(f):
            if len(row) != 9 or tuple(map(float, row[6:])) != (1, 1, 1):
                raise ValueError('unexpected GT row or attributes')
            frame, ident = map(int, row[:2])
            if ident == 0:
                raise ValueError('GT ID must be positive')
            x, y, w, h = map(float, row[2:6])
            checked_add(frames, frame, ident, (x, y, x + w, y + h))
    return frames


def read_tracks(path, n_frames):
    trackers = {name: [{} for _ in range(n_frames)] for name in ('bytetrack', 'botsort', 'deepsort')}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            frame = int(row['source_frame_id'])
            if int(row['frame_index']) != frame - 1:
                raise ValueError('inconsistent frame mapping')
            checked_add(trackers[row['tracker']], frame, int(row['track_id']),
                        tuple(float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')))
    if any(not any(frames) for frames in trackers.values()):
        raise ValueError('missing tracker observations')
    return trackers


def prepare(gt, pred):
    from trackeval.datasets._base_dataset import _BaseDataset
    if len(gt) != len(pred):
        raise ValueError('different frame counts')
    gt_map = {v: i for i, v in enumerate(sorted({k for f in gt for k in f}))}
    pr_map = {v: i for i, v in enumerate(sorted({k for f in pred for k in f}))}
    data = {'num_timesteps': len(gt), 'num_gt_ids': len(gt_map), 'num_tracker_ids': len(pr_map),
            'num_gt_dets': sum(map(len, gt)), 'num_tracker_dets': sum(map(len, pred)),
            'gt_ids': [], 'tracker_ids': [], 'similarity_scores': []}
    for g, p in zip(gt, pred):
        data['gt_ids'].append(np.array([gt_map[k] for k in g], dtype=int))
        data['tracker_ids'].append(np.array([pr_map[k] for k in p], dtype=int))
        gb = np.asarray(list(g.values()), dtype=float).reshape(-1, 4)
        pb = np.asarray(list(p.values()), dtype=float).reshape(-1, 4)
        data['similarity_scores'].append(_BaseDataset._calculate_box_ious(gb, pb, box_format='x0y0x1y1'))
    return data


def evaluate(checkout: Path, gt_path: Path, track_path: Path) -> dict:
    actual = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT or subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain'], text=True).strip():
        raise ValueError('TrackEval checkout is not the clean pinned commit')
    if digest(gt_path) != GT_HASH or digest(track_path) != TRACK_HASH:
        raise ValueError('input SHA-256 mismatch')
    gt = read_gt(gt_path, 1170)
    tracks = read_tracks(track_path, 1170)
    sys.path.insert(0, str(checkout.resolve()))
    try:
        from trackeval.metrics.hota import HOTA
        import trackeval
        if Path(trackeval.__file__).resolve().parent != checkout.resolve() / 'trackeval':
            raise ValueError("Unexpected TrackEval import path")
    finally:
        sys.path.pop(0)
    metric = HOTA()
    results = {}
    for name, frames in tracks.items():
        data = prepare(gt, frames)
        res = metric.eval_sequence(data)
        results[name] = {'observations': data['num_tracker_dets'], 'ids': data['num_tracker_ids'],
                         'mean': {k: float(np.mean(res[k])) for k in metric.float_array_fields},
                         'per_alpha': {k: res[k].tolist() for k in metric.float_array_fields + metric.integer_array_fields}}
    out = {'trackeval_commit': COMMIT, 'numpy': np.__version__, 'gt_sha256': GT_HASH,
           'tracks_sha256': TRACK_HASH, 'frames': 1170, 'gt_observations': sum(map(len, gt)),
           'alpha': metric.array_labels.tolist(), 'results': results}
    return out


def verify_counts(gt_path: Path, tracks_path: Path, reference: dict):
    from applecounter.eval.count_audit import count_audit

    if digest(gt_path) != GT_HASH or digest(tracks_path) != TRACK_HASH:
        raise ValueError("Unexpected T2 input hashes")
    checked = {}
    gt = read_gt(gt_path, 1170)
    for name, frames in read_tracks(tracks_path, 1170).items():
        lengths = Counter(k for frame in frames for k in frame)
        for row in reference[name]:
            kept = [k for k, n in lengths.items() if n >= row["min_length"]]
            result = count_audit(frames, gt, kept, min_hits=row["support"])
            expected = {
                "counted_ids_in_scope": row["tracks"],
                "signed_error_in_scope": row["delta"],
                "matched_pairs": row["pairs"],
                "gt_without_edge": row["uncovered"],
                "gt_with_edge_unpaired": row["conflict_gt"],
                "counted_with_edge_unpaired": row["excess_linked"],
                "counted_without_edge": row["unsupported"],
                "pair_f1": row["pair_f1"],
            }
            for key, value in expected.items():
                if round(result[key], 6) != value:
                    raise ValueError((name, row["min_length"], row["support"], key, result[key], value))
        checked[name] = len(reference[name])
    return checked
