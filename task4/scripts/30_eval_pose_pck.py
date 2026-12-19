# -*- coding: utf-8 -*-
"""Evaluate the pose keypoint model: box/pose val metrics + PCK@0.05/0.1 on test."""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = r'D:/task_yolo/task4'
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
KPT_NAMES = ['tip1', 'tip2', 'center']


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + bb - inter)


def load_label(path, W, H):
    out = []
    for line in open(path, encoding='utf-8'):
        v = line.split()
        if len(v) < 5 + 3 * 3:
            continue
        cx, cy, bw, bh = map(float, v[1:5])
        box = np.array([(cx - bw / 2) * W, (cy - bh / 2) * H,
                        (cx + bw / 2) * W, (cy + bh / 2) * H])
        kp = np.array([float(x) for x in v[5:]]).reshape(3, 3)
        kp_xy = kp[:, :2] * np.array([W, H])
        vis = kp[:, 2]
        out.append(dict(box=box, kp=kp_xy, vis=vis))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.path.join(ROOT, 'runs', 'pose_1280', 'weights', 'best.pt'))
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'pose', 'data.yaml'))
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'pose_pck.json'))
    ap.add_argument('--vis', type=int, default=6)
    args = ap.parse_args()

    img_dir = os.path.join(ROOT, 'data', 'pose', 'images', args.split)
    lab_dir = os.path.join(ROOT, 'data', 'pose', 'labels', args.split)
    model = YOLO(args.weights)
    # standard metrics
    try:
        r = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                      conf=0.001, iou=0.6, device=DEVICE, workers=0,
                      project=os.path.join(ROOT, 'runs'), name='pose_eval_' + args.split,
                      exist_ok=True, plots=True, verbose=False)
        val_metrics = {k: round(float(v), 4) for k, v in r.results_dict.items()}
    except Exception as e:
        print('val failed:', e)
        val_metrics = {}

    errs = {k: [] for k in KPT_NAMES}
    total_gt = matched = 0
    vis_dir = os.path.join(ROOT, 'outputs', 'pose_check')
    os.makedirs(vis_dir, exist_ok=True)
    shown = 0
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        stem = os.path.splitext(fn)[0]
        lp = os.path.join(lab_dir, stem + '.txt')
        if not os.path.exists(lp):
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(img_dir, fn), dtype=np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        gts = load_label(lp, W, H)
        total_gt += len(gts)
        pred = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=DEVICE,
                             verbose=False, max_det=20)[0]
        if pred.keypoints is None or len(pred.keypoints) == 0:
            continue
        pxy = pred.keypoints.xy.cpu().numpy()
        pconf = pred.keypoints.conf.cpu().numpy()
        pbox = pred.boxes.xyxy.cpu().numpy()
        used = set()
        draw = []
        for gt in gts:
            best, best_iou = None, 0.0
            for j, pb in enumerate(pbox):
                if j in used:
                    continue
                v = iou(gt['box'], pb)
                if v > best_iou:
                    best_iou, best = v, j
            if best is None or best_iou < 0.3:
                # count unmatched GT as a full miss (error = inf)
                for k in KPT_NAMES:
                    errs[k].append(1.0)  # unmatched GT counts as a miss
                continue
            used.add(best)
            matched += 1
            diag = max(1.0, float(np.linalg.norm(gt['box'][2:] - gt['box'][:2])))
            for k in range(3):
                if gt['vis'][k] <= 0:
                    continue
                e = float(np.linalg.norm(pxy[best, k] - gt['kp'][k]) / diag)
                errs[KPT_NAMES[k]].append(e)
            if shown < args.vis:
                draw.append((gt, pxy[best]))
        if draw and shown < args.vis:
            for gt, kp in draw:
                b = gt['box'].astype(int)
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 180, 0), 1)
                for k, (x, y) in enumerate(kp):
                    cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255) if k < 2 else (255, 0, 0), -1)
            out = os.path.join(vis_dir, f'pose_{shown:02d}_{stem[:22]}.jpg')
            cv2.imencode('.jpg', img)[1].tofile(out)
            shown += 1

    def summary(arr):
        a = np.array([x for x in arr if x < 1e8])
        if len(a) == 0:
            return dict(n=0, PCK05=0, PCK10=0, med=None)
        return dict(n=len(a), PCK05=round(float((a <= 0.05).mean()), 4),
                    PCK10=round(float((a <= 0.1).mean()), 4),
                    med=round(float(np.median(a)), 4))

    out = dict(weights=args.weights, split=args.split, conf=args.conf,
               total_gt=total_gt, matched=matched,
               val_metrics=val_metrics,
               per_kpt={k: summary(v) for k, v in errs.items()},
               all=summary([x for v in errs.values() for x in v]))
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print('saved', args.out)


if __name__ == '__main__':
    main()
