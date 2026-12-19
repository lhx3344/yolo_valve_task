# -*- coding: utf-8 -*-
"""Segment oracle per-frame engagements into nut operations and inspect the sequence."""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from geometry import canonical_position, CANONICAL, nearest_hole, unwrap_near, check_sequence
from tracking import DotTracker, HeadTracker


def frame_label(quad, heads):
    """Closest observed head -> hole id, with its axis angle."""
    best = None
    for h in heads:
        if h.miss > 0:
            continue
        cp = canonical_position(h.pos_kf.pos, quad)
        d = np.linalg.norm(CANONICAL - cp, axis=1)
        k = int(np.argmin(d))
        if d[k] < 0.35 and (best is None or d[k] < best[1]):
            best = (k, float(d[k]), h)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='test_720_clipB')
    ap.add_argument('--min_frames', type=int, default=2)
    ap.add_argument('--max_gap', type=int, default=6)
    ap.add_argument('--min_angle', type=float, default=10.0)
    args = ap.parse_args()
    rows = oracle.collect_manifest(args.video)
    dots_t = DotTracker()
    heads_t = HeadTracker()
    labels = []
    axes = []
    dists = []
    for idx, r in enumerate(rows):
        obs = oracle.load_observations(r['stem'], r['src_split'])
        quad = dots_t.step(obs['dots'])
        heads = heads_t.step(obs['heads'], [w['box'] for w in obs['wrenches']])
        best = frame_label(quad, heads) if quad is not None else None
        labels.append(None if best is None else best[0])
        axes.append(None if best is None else best[2].axis_angle)
        dists.append(None if best is None else best[1])

    # fill short None gaps between equal labels
    lab = list(labels)
    n = len(lab)
    i = 0
    while i < n:
        if lab[i] is None:
            j = i
            while j < n and lab[j] is None:
                j += 1
            if i > 0 and j < n and lab[i - 1] == lab[j] and (j - i) <= args.max_gap:
                for k in range(i, j):
                    lab[k] = lab[i - 1]
            i = j
        else:
            i += 1

    # runs
    runs = []
    i = 0
    while i < n:
        if lab[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and lab[j + 1] == lab[i]:
            j += 1
        if (j - i + 1) >= args.min_frames:
            runs.append([i, j, lab[i]])
        i = j + 1

    # axis accumulation inside each run
    ops = []
    for a, b, k in runs:
        ref = None
        acc = 0.0
        pos = neg = 0
        for t in range(a, b + 1):
            ax = axes[t]
            if ax is None:
                continue
            if ref is None:
                ref = ax
                continue
            u = unwrap_near(ax, ref)
            d = math.degrees(u - ref)
            ref = u
            if abs(d) <= 60.0:
                acc += d
                pos += d > 0.5
                neg += d < -0.5
        nframes = b - a + 1
        ops.append(dict(start=a, end=b, frames=nframes, nut=k,
                        accum=acc, pos=pos, neg=neg,
                        M0=rows[a]['M'], M1=rows[b]['M']))

    print(f'{args.video}: {len(rows)} frames, {len(ops)} runs')
    print('idx range   frames  nut  accum(deg)  pos/neg   M range')
    for o in ops:
        print(f"{o['start']:3d}-{o['end']:3d}   {o['frames']:3d}    {o['nut']}   "
              f"{o['accum']:8.1f}   {o['pos']:2d}/{o['neg']:2d}   {o['M0']}-{o['M1']}")

    # first-occurrence sequence, and full sequence
    first, seen = [], set()
    for o in ops:
        if o['nut'] not in seen:
            seen.add(o['nut'])
            first.append(o['nut'])
    full = [o['nut'] for o in ops]
    print('full sequence :', full)
    print('first occurrence:', first, check_sequence(first))
    print('full check      :', check_sequence(full))
    out = os.path.join(r'D:/task_yolo/task4/outputs', f'segments_{args.video}.csv')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('start,end,frames,nut,accum_deg,pos,neg,M0,M1\n')
        for o in ops:
            f.write(f"{o['start']},{o['end']},{o['frames']},{o['nut']},{o['accum']:.2f},"
                    f"{o['pos']},{o['neg']},{o['M0']},{o['M1']}\n")
    print('wrote', out)


if __name__ == '__main__':
    main()
