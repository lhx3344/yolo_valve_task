# -*- coding: utf-8 -*-
"""Inference-side optimization comparison: imgsz and TTA on the independent test set."""
import argparse
import json
import os

from ultralytics import YOLO
import torch

ROOT = r'D:/task_yolo/task4'
DEVICE = 0 if torch.cuda.is_available() else 'cpu'


def run(weights, data, imgsz, augment, name, batch=4):
    model = YOLO(weights)
    r = model.val(data=data, split='test', imgsz=imgsz, augment=augment,
                  conf=0.001, iou=0.6, device=DEVICE, workers=0, batch=batch,
                  project=os.path.join(ROOT, 'runs'), name=name,
                  exist_ok=True, plots=False, verbose=False)
    return {k: round(float(v), 4) for k, v in r.results_dict.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'opt_inference.json'))
    args = ap.parse_args()
    res = {}
    configs = [
        ('detect', os.path.join(ROOT, 'runs/detect_1280/weights/best.pt'),
         os.path.join(ROOT, 'data/detect/data.yaml'),
         [(1280, False), (1280, True), (1536, False), (1920, False)]),
        ('obb', os.path.join(ROOT, 'runs/obb_1280/weights/best.pt'),
         os.path.join(ROOT, 'data/obb/data.yaml'),
         [(1280, False), (1280, True), (1536, False)]),
    ]
    for task, weights, data, combos in configs:
        res[task] = {}
        for imgsz, aug in combos:
            tag = f'test_{task}_opt_{imgsz}{"_tta" if aug else ""}'
            print(f'[{task}] imgsz={imgsz} tta={aug} ...')
            try:
                m = run(weights, data, imgsz, aug, tag)
                res[task][f'{imgsz}{"tta" if aug else ""}'] = m
                print('   ', m)
            except Exception as e:
                print('   FAILED:', e)
                res[task][f'{imgsz}{"tta" if aug else ""}'] = {'error': str(e)}
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print('saved', args.out)


if __name__ == '__main__':
    main()
