# -*- coding: utf-8 -*-
"""Probe nut rotation during each run using polar phase correlation.

For each consecutive frame pair, crop a circular ROI around the engaged hole,
warp to polar coordinates, and estimate rotation from phase correlation.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from models import ModelBundle
from pipeline import Pipeline
from event_logic import TemporalConfig

ROOT = r'D:/task_yolo/task4'


def read_video(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def polar_rot_deg(a, b, center, radius, angle_bins=360, rad_bins=48):
    """Estimate rotation (deg) between grayscale crops a,b around center."""
    center = (float(center[0]), float(center[1]))
    ap = cv2.warpPolar(a, (rad_bins, angle_bins), center, radius,
                       cv2.WARP_POLAR_LINEAR)
    bp = cv2.warpPolar(b, (rad_bins, angle_bins), center, radius,
                       cv2.WARP_POLAR_LINEAR)
    # use an inner radial band to avoid center/outside
    ap = ap[:, int(rad_bins * 0.25):int(rad_bins * 0.95)].astype(np.float32)
    bp = bp[:, int(rad_bins * 0.25):int(rad_bins * 0.95)].astype(np.float32)
    ap = cv2.GaussianBlur(ap, (3, 3), 0)
    bp = cv2.GaussianBlur(bp, (3, 3), 0)
    (dx, dy), resp = cv2.phaseCorrelate(ap, bp)
    deg = dy / angle_bins * 360.0
    while deg >= 180:
        deg -= 360
    while deg < -180:
        deg += 360
    return float(deg), float(resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', nargs='+', default=['videotest_partA', 'videotest_partB',
                                                    'test_720_clipB_part1'])
    ap.add_argument('--half-frac', type=float, default=0.30)
    ap.add_argument('--min-resp', type=float, default=0.03)
    args = ap.parse_args()
    bundle = ModelBundle(os.path.join(ROOT, 'runs/detect_1280/weights/best.pt'),
                         os.path.join(ROOT, 'runs/obb_1280/weights/best.pt'),
                         imgsz=1280, det_conf=0.25, obb_conf=0.15, det_tta=True)
    cfg = TemporalConfig(min_observed=0, min_obs_ratio=0, require_turn=False)
    for name in args.videos:
        frames = read_video(os.path.join(ROOT, 'data/videos', name + '.mp4'))
        res = Pipeline(cfg, dot_fallback=False).analyze(iter([bundle.detect(f) for f in frames]))
        print('\n==', name, [x + 1 for x in res['sequence']])
        for r in res['runs']:
            rots = []
            for t in range(r['start'], r['end']):
                q = res['states'][t]['quad']
                if q is None:
                    continue
                center = tuple(np.round(q[r['nut']]).astype(int))
                side = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))
                radius = max(12, int(args.half_frac * side))
                g0 = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY)
                g1 = cv2.cvtColor(frames[t + 1], cv2.COLOR_BGR2GRAY)
                d, resp = polar_rot_deg(g0, g1, center, radius)
                if resp >= args.min_resp:
                    rots.append(d)
            arr = np.array(rots) if rots else np.array([0.0])
            print(f"  {r['start']}-{r['end']} N{r['nut']+1} {r['direction']} "
                  f"{r['accum_deg']:6.1f}deg | nut dabs={np.abs(arr).mean():5.2f} "
                  f"net={arr.sum():6.2f} steps={len(rots)}")


if __name__ == '__main__':
    main()
