# -*- coding: utf-8 -*-
"""Evaluate detect / OBB models on the held-out test family."""
import argparse
import json
import os

from ultralytics import YOLO
import torch

ROOT = r'D:/task_yolo/task4'
DEVICE = 0 if torch.cuda.is_available() else 'cpu'


def run_one(weights, data, imgsz, conf, name, task):
    model = YOLO(weights)
    r = model.val(data=data, split='test', imgsz=imgsz, conf=conf, iou=0.6,
                  device=DEVICE, workers=0, project=os.path.join(ROOT, 'runs'),
                  name=name, exist_ok=True, plots=True, verbose=True)
    d = dict(task=task, weights=weights, imgsz=imgsz, conf=conf,
             **{k: float(v) for k, v in r.results_dict.items()})
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--conf', type=float, default=0.001)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    out = {}
    out['detect'] = run_one(
        os.path.join(ROOT, 'runs', 'detect_1280', 'weights', 'best.pt'),
        os.path.join(ROOT, 'data', 'detect', 'data.yaml'),
        args.imgsz, args.conf, f'test_detect{args.tag}', 'detect')
    out['obb'] = run_one(
        os.path.join(ROOT, 'runs', 'obb_1280', 'weights', 'best.pt'),
        os.path.join(ROOT, 'data', 'obb', 'data.yaml'),
        args.imgsz, args.conf, f'test_obb{args.tag}', 'obb')
    path = os.path.join(ROOT, 'outputs', f'eval_detection{args.tag}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print('saved', path)


if __name__ == '__main__':
    main()
