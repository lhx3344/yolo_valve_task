# -*- coding: utf-8 -*-
"""Probe the temporal geometry on oracle annotations (no model involved)."""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from geometry import canonical_position, CANONICAL, nearest_hole, unwrap_near
from tracking import DotTracker, HeadTracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='test_720_clipB')
    ap.add_argument('--out', default=r'D:/task_yolo/task4/outputs')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = oracle.collect_manifest(args.video)
    dots_t = DotTracker()
    heads_t = HeadTracker()
    prev_axis = {}
    csv_rows = []
    runs = []
    prev_key = object()
    for idx, r in enumerate(rows):
        stem, split = r['stem'], r['src_split']
        obs = oracle.load_observations(stem, split)
        quad = dots_t.step(obs['dots'])
        heads = heads_t.step(obs['heads'], [w['box'] for w in obs['wrenches']])
        info = []
        chosen = None
        if quad is not None:
            for hi, h in enumerate(heads):
                if h.miss > 0:          # only heads observed in this frame
                    continue
                p = h.pos_kf.pos
                cp = canonical_position(p, quad)
                d = np.linalg.norm(CANONICAL - cp, axis=1)
                k = int(np.argmin(d))
                axis = h.axis_angle
                prev = prev_axis.get(id(h))
                delta = None
                if prev is not None:
                    a = unwrap_near(axis, prev)
                    delta = a - prev
                prev_axis[id(h)] = axis
                info.append((hi, k, float(d[k]), math.degrees(axis), None if delta is None else math.degrees(delta), h.miss))
                if d[k] < 0.35 and (chosen is None or d[k] < chosen[1]):
                    chosen = (k, float(d[k]), hi)
        key = None if chosen is None else chosen[0]
        csv_rows.append([idx, r['M'], stem, len(obs['dots']), len(obs['heads']),
                         len(heads), '' if quad is None else dots_t.visible_count,
                         '' if chosen is None else chosen[0],
                         '' if chosen is None else round(chosen[1], 3)] +
                        [x for tup in info for x in tup])
        if key != prev_key:
            runs.append((idx, r['M'], key, info))
            prev_key = key
    out_csv = os.path.join(args.out, f'oracle_{args.video}.csv')
    with open(out_csv, 'w', encoding='utf-8') as f:
        f.write('idx,M,stem,n_dots,n_heads,n_tracks,visible,chosen_nut,dist,'
                'head,hole,canon_dist,axis_deg,delta_deg,miss\n')
        for row in csv_rows:
            f.write(','.join(str(x) for x in row) + '\n')
    print('wrote', out_csv)
    print('runs (chosen nut changes):')
    for idx, M, key, info in runs:
        print(f'  idx={idx:3d} M={M} nut={key}  ' +
              ' | '.join(f'h{h}->h{k} d={d:.2f} axis={a:.0f} dd={dd}' for h, k, d, a, dd, m in info[:3]))


if __name__ == '__main__':
    main()
