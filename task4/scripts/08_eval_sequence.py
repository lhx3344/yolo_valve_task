# -*- coding: utf-8 -*-
"""Compare the model video result against annotation-derived ground truth.

- GT: oracle observations (labels + labelme JSON) run through the same temporal logic.
- Pred: outputs of scripts/06_infer.py.
- Nut numbering is aligned with one of the 8 square symmetries (rotation/reflection),
  so a different tracker initialisation does not count as an error.
"""
import argparse
import csv
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from event_logic import TemporalConfig
from pipeline import Pipeline

SYMMETRIES = [
    [0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2],
    [0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0],
]


def load_pred_csv(path):
    labels = []
    with open(path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            v = row.get('label0', '')
            labels.append(None if v == '' else int(v))
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='test_720_clipB')
    ap.add_argument('--pred-json', default=r'D:/task_yolo/task4/outputs/model_test_720_clipB.json')
    ap.add_argument('--pred-csv', default=r'D:/task_yolo/task4/outputs/model_test_720_clipB.csv')
    ap.add_argument('--out', default=r'D:/task_yolo/task4/outputs/sequence_eval.json')
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--min-frames', type=int, default=2)
    ap.add_argument('--max-gap', type=int, default=6)
    ap.add_argument('--smooth', type=int, default=5)
    args = ap.parse_args()

    cfg = TemporalConfig(min_frames=args.min_frames, max_gap=args.max_gap,
                         smooth_window=args.smooth)
    pipe = Pipeline(cfg)
    gt = pipe.analyze(obs for _, obs, _ in oracle.iter_video(args.video, args.manifest))
    gt_labels = [s['label'] for s in gt['states']]

    with open(args.pred_json, encoding='utf-8') as f:
        pred = json.load(f)
    pred_labels = load_pred_csv(args.pred_csv)

    n = min(len(gt_labels), len(pred_labels))
    best = None
    for perm in SYMMETRIES:
        mapped = [None if x is None else perm[int(x)] for x in pred_labels[:n]]
        both = [(g, p) for g, p in zip(gt_labels[:n], mapped) if g is not None and p is not None]
        agree = sum(1 for g, p in both if g == p)
        score = agree / max(1, len(both))
        if best is None or score > best[0]:
            best = (score, perm, agree, len(both), mapped)
    score, perm, agree, both_n, mapped = best
    mapped_seq = [perm[int(x)] for x in pred.get('sequence', [])]
    mapped_full = [perm[int(x)] for x in pred.get('full_sequence', [])]

    out = dict(
        video=args.video,
        gt_first_sequence=gt['sequence'],
        gt_full_sequence=gt['full_sequence'],
        gt_verdict=gt['verdict'],
        pred_first_sequence=pred.get('sequence', []),
        pred_full_sequence=pred.get('full_sequence', []),
        pred_verdict=pred.get('verdict', {}),
        alignment_permutation=perm,
        pred_aligned_first=mapped_seq,
        pred_aligned_full=mapped_full,
        exact_sequence_match=mapped_seq == gt['sequence'],
        verdict_agreement=bool(pred.get('verdict', {}).get('ok')) == bool(gt['verdict'].get('ok')),
        frame_label_agreement=round(score, 4),
        frame_label_agree=agree,
        frame_label_compared=both_n,
        frames=len(gt_labels),
    )
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print('saved', args.out)


if __name__ == '__main__':
    main()
