# -*- coding: utf-8 -*-
"""Comparison experiments: confidence thresholds and temporal smoothing windows."""
import argparse
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from models import ModelBundle
from event_logic import TemporalConfig
from pipeline import Pipeline
from eval_utils import align_to_gt, frame_agreement


def read_frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=r'D:/task_yolo/task4/data/videos/test_720_clipB_part1.mp4')
    ap.add_argument('--video-name', default='test_720_clipB_part1')
    ap.add_argument('--detect', default=r'D:/task_yolo/task4/runs/detect_1280/weights/best.pt')
    ap.add_argument('--obb', default=r'D:/task_yolo/task4/runs/obb_1280/weights/best.pt')
    ap.add_argument('--out', default=r'D:/task_yolo/task4/outputs/compare.csv')
    args = ap.parse_args()

    frames = read_frames(args.video)
    bundle = ModelBundle(args.detect, args.obb, imgsz=1280, det_conf=0.25, obb_conf=0.15)

    gt_cfg = TemporalConfig(min_frames=2, max_gap=6, smooth_window=5,
                            require_turn=False, min_angle_deg=8)
    gt = Pipeline(gt_cfg).analyze(obs for _, obs, _ in oracle.iter_video(args.video_name))
    gt_seq = gt['sequence']
    gt_labels = [s['label'] for s in gt['states']]
    print('GT sequence:', [x + 1 for x in gt_seq], gt['verdict'])

    rows = []
    conf_pairs = [(0.02, 0.01), (0.05, 0.03), (0.10, 0.05), (0.15, 0.10),
                  (0.25, 0.15), (0.35, 0.20), (0.50, 0.30), (0.70, 0.50)]

    def analyze(obs_list, cfg):
        res = Pipeline(cfg).analyze(obs_list)
        perm, mapped, exact = align_to_gt(res['sequence'], gt_seq)
        agree = frame_agreement(gt_labels, [s['label'] for s in res['states']])
        return dict(seq=[x + 1 for x in res['sequence']],
                    full=[x + 1 for x in res['full_sequence']],
                    ok=res['verdict']['ok'], complete=res['verdict']['complete'],
                    n_runs=len(res['runs']),
                    duplicate_ops=len(res['full_sequence']) - len(set(res['full_sequence'])),
                    exact_vs_gt=exact, mapped=[x + 1 for x in mapped],
                    frame_agree=round(agree[0], 3))

    # 1) confidence threshold sweep
    for dc, oc in conf_pairs:
        bundle.det_conf, bundle.obb_conf = dc, oc
        obs_list = [bundle.detect(fr) for fr in frames]
        r = analyze(obs_list, gt_cfg)
        rows.append(dict(experiment='conf', det_conf=dc, obb_conf=oc,
                         smooth=gt_cfg.smooth_window, min_frames=gt_cfg.min_frames, **r))
        print('conf', dc, oc, '->', r['seq'], r['ok'], 'exact', r['exact_vs_gt'])

    # 2) smoothing window sweep at the default conf
    bundle.det_conf, bundle.obb_conf = 0.25, 0.15
    obs_list = [bundle.detect(fr) for fr in frames]
    for w in (1, 3, 5, 7, 9, 11):
        cfg = TemporalConfig(min_frames=2, max_gap=6, smooth_window=w,
                             require_turn=False, min_angle_deg=8)
        r = analyze(obs_list, cfg)
        rows.append(dict(experiment='smooth', det_conf=0.25, obb_conf=0.15,
                         smooth=w, min_frames=2, **r))
        print('smooth', w, '->', r['seq'], r['ok'], 'exact', r['exact_vs_gt'],
              'runs', r['n_runs'], 'dup', r['duplicate_ops'])

    # 3) minimum dwell frames sweep
    for mf in (1, 2, 3, 4, 5):
        cfg = TemporalConfig(min_frames=mf, max_gap=6, smooth_window=5,
                             require_turn=False, min_angle_deg=8)
        r = analyze(obs_list, cfg)
        rows.append(dict(experiment='min_frames', det_conf=0.25, obb_conf=0.15,
                         smooth=5, min_frames=mf, **r))
        print('min_frames', mf, '->', r['seq'], r['ok'], 'exact', r['exact_vs_gt'])

    keys = ['experiment', 'det_conf', 'obb_conf', 'smooth', 'min_frames', 'seq', 'full',
            'ok', 'complete', 'n_runs', 'duplicate_ops', 'exact_vs_gt', 'mapped', 'frame_agree']
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print('saved', args.out)


if __name__ == '__main__':
    main()
