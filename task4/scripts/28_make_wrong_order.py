# -*- coding: utf-8 -*-
"""Build a constructed wrong-order video by reordering real operation segments.

This is a synthetic negative sample used only to validate the order-decision logic;
it must be disclosed as constructed (not real footage) in the report.

Example:
  python -I scripts/28_make_wrong_order.py --order 4,3,2,1 --name synthetic_wrong_order --also-correct
"""
import argparse
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from event_logic import TemporalConfig
from geometry import check_sequence
from pipeline import Pipeline

ROOT = r'D:/task_yolo/task4'
MANIFEST = os.path.join(ROOT, 'data', 'videos', 'test_720_manifest.csv')


def first_runs(source_video, manifest):
    """First operation run for each nut from annotation-driven oracle segmentation."""
    rows = oracle.collect_manifest(source_video, manifest)
    res = Pipeline(TemporalConfig()).analyze(obs for _, obs, _ in oracle.iter_video(source_video, manifest))
    first = {}
    for r in res['runs']:
        first.setdefault(r['nut'], r)
    return rows, first


def build(name, order0, rows, runs, source_video, out_dir, pad=0):
    frames, mrows = [], []
    for k in order0:
        if k not in runs:
            raise SystemExit(f'no run for nut {k + 1}')
        r = runs[k]
        a = max(0, r['start'] - pad)
        b = min(len(rows) - 1, r['end'] + pad)
        for i in range(a, b + 1):
            row = rows[i]
            frames.append(oracle.read_image(row['stem'], row['src_split']))
            mrows.append([name, len(frames) - 1, row['stem'], row['M'], row['src_split']])
    out = os.path.join(out_dir, name + '.mp4')
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    manifest = os.path.join(out_dir, name + '_manifest.csv')
    with open(manifest, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['video', 'frame_idx', 'stem', 'M', 'src_split'])
        wr.writerows(mrows)
    verdict = check_sequence(order0)
    meta = dict(name=name, source=source_video, frames=len(frames),
                intended_sequence=[k + 1 for k in order0],
                intended_sequence0=order0, verdict=verdict,
                note='constructed by reordering real operation segments; not real footage')
    meta_path = os.path.join(ROOT, 'outputs', name + '_gt.json')
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'wrote {out} ({len(frames)} frames), intended {[k + 1 for k in order0]}, verdict {verdict}')
    return out, manifest, meta_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-video', default='test_720_clipB_part1')
    ap.add_argument('--manifest', default=MANIFEST)
    ap.add_argument('--order', default='4,3,2,1', help='1-based nut order, e.g. 4,3,2,1')
    ap.add_argument('--name', default='synthetic_wrong_order')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'data', 'videos'))
    ap.add_argument('--pad', type=int, default=0)
    ap.add_argument('--also-correct', action='store_true', help='also build the natural correct order for control')
    args = ap.parse_args()

    rows, runs = first_runs(args.source_video, args.manifest)
    order0 = [int(x) - 1 for x in args.order.split(',')]
    if sorted(order0) != [0, 1, 2, 3]:
        raise SystemExit('order must contain each nut 1..4 exactly once')
    build(args.name, order0, rows, runs, args.source_video, args.out_dir, args.pad)
    if args.also_correct:
        # chronological first-occurrence order = the original correct order
        natural = [r['nut'] for r in sorted(runs.values(), key=lambda r: r['start'])]
        build(args.name + '_correct', natural, rows, runs, args.source_video, args.out_dir, args.pad)


if __name__ == '__main__':
    main()
