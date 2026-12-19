# -*- coding: utf-8 -*-
"""Evaluate one detection/OBB weight file on the independent test split."""
import argparse
import json
import os

from ultralytics import YOLO
import torch

ROOT = r'D:/task_yolo/task4'
DEVICE = 0 if torch.cuda.is_available() else 'cpu'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['detect', 'obb'], required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--split', default='test')
    ap.add_argument('--conf', type=float, default=0.001)
    ap.add_argument('--name', default=None)
    ap.add_argument('--data', default=None)
    args = ap.parse_args()
    data = args.data or os.path.join(ROOT, 'data', args.task, 'data.yaml')
    m = YOLO(args.weights)
    r = m.val(data=data, split=args.split, imgsz=args.imgsz, conf=args.conf,
              iou=0.6, device=DEVICE, workers=0,
              project=os.path.join(ROOT, 'runs'),
              name=args.name or f"eval_{args.task}_{os.path.basename(os.path.dirname(os.path.dirname(args.weights)))}",
              exist_ok=True, plots=True, verbose=True)
    per_class = {}
    try:
        for i, ci in enumerate(r.box.ap_class_index):
            nm = m.names[int(ci)]
            per_class[nm] = dict(
                P=round(float(r.box.p[i]), 4),
                R=round(float(r.box.r[i]), 4),
                AP50=round(float(r.box.ap50[i]), 4),
                AP50_95=round(float(r.box.ap[i]), 4),
            )
    except Exception as e:
        print('per-class metrics unavailable:', e)
    d = dict(task=args.task, weights=args.weights, imgsz=args.imgsz, split=args.split,
             per_class=per_class,
             **{k: float(v) for k, v in r.results_dict.items()})
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print(json.dumps(d, ensure_ascii=False, indent=2))
    print('saved', args.out)


if __name__ == '__main__':
    main()
