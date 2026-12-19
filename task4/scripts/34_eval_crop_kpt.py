# -*- coding: utf-8 -*-
"""PCK evaluation for the crop keypoint regressor (GT boxes as crops)."""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from crop_kpt import build_model, crop_params_from_box, make_crop, to_tensor

ROOT = r'D:/task_yolo/task4'


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def items_from(images_dir, labels_dir):
    out = []
    for fn in sorted(os.listdir(labels_dir)):
        if not fn.endswith('.txt'):
            continue
        stem = os.path.splitext(fn)[0]
        img = os.path.join(images_dir, stem + '.jpg')
        if not os.path.exists(img):
            continue
        for line in open(os.path.join(labels_dir, fn), encoding='utf-8'):
            v = line.split()
            if len(v) >= 5 + 9:
                out.append((img, line.strip()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=int, default=192)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(args.weights, map_location='cpu')
    state = ck.get('model', ck)
    size = ck.get('size', args.size)
    model = build_model(pretrained=False)
    model.load_state_dict(state)
    model.to(device).eval()
    items = items_from(args.images, args.labels)
    errs = {0: [], 1: [], 2: []}
    cache = {}
    for path, line in items:
        if path not in cache:
            cache[path] = imread_u(path)
        img = cache[path]
        H, W = img.shape[:2]
        v = line.split()
        cx, cy, bw, bh = map(float, v[1:5])
        box = [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H]
        kp = np.array([float(x) for x in v[5:]]).reshape(3, 3)
        kp_xy = kp[:, :2] * np.array([W, H])
        diag = max(1.0, math.hypot(box[2] - box[0], box[3] - box[1]))
        ccx, ccy, side = crop_params_from_box(box)
        crop, _ = make_crop(img, ccx, ccy, side, size)
        x = to_tensor(crop).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x).cpu().numpy().reshape(3, 2) * size
        pred = pred * side / size + np.array([ccx - side / 2, ccy - side / 2])
        for k in range(3):
            errs[k].append(float(np.linalg.norm(pred[k] - kp_xy[k]) / diag))
    out = {}
    for k, nm in enumerate(('tip1', 'tip2', 'center')):
        a = np.array(errs[k])
        out[nm] = dict(n=len(a), PCK05=round(float((a <= .05).mean()), 4),
                       PCK10=round(float((a <= .1).mean()), 4),
                       med=round(float(np.median(a)), 4))
    allv = np.array([x for v in errs.values() for x in v])
    out['all'] = dict(n=len(allv), PCK05=round(float((allv <= .05).mean()), 4),
                      PCK10=round(float((allv <= .1).mean()), 4),
                      med=round(float(np.median(allv)), 4))
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print('saved', args.out)


if __name__ == '__main__':
    main()
