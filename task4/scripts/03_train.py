# -*- coding: utf-8 -*-
"""Train task-4 YOLO models.

  python scripts/03_train.py --task detect --imgsz 1280 --epochs 100 --batch 4
  python scripts/03_train.py --task obb    --imgsz 1280 --epochs 100 --batch 4
"""
import argparse
import os

from ultralytics import YOLO

ROOT = r'D:/task_yolo/task4'


def resolve_device(device):
    if device is None or (isinstance(device, str) and device.lower() == 'auto'):
        import torch
        return 0 if torch.cuda.is_available() else 'cpu'
    if isinstance(device, str) and device.isdigit():
        return int(device)
    return device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['detect', 'obb', 'pose'], required=True)
    ap.add_argument('--model', default=None)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--name', default=None)
    ap.add_argument('--data', default=None, help='override data.yaml')
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--no-val', action='store_true', help='skip validation (fixed-epoch training)')
    ap.add_argument('--lr0', type=float, default=None)
    ap.add_argument('--freeze', type=int, default=None)
    ap.add_argument('--device', default='auto', help="'auto' (CUDA if available), 0, or 'cpu'")
    args = ap.parse_args()
    device = resolve_device(args.device)
    if device == 'cpu':
        print('[warn] CUDA not available in this interpreter; training on CPU will be very slow.')

    if args.task == 'detect':
        model_path = args.model or 'yolo11n.pt'
        data = os.path.join(ROOT, 'data', 'detect', 'data.yaml')
        default_name = f'detect_{args.imgsz}'
    elif args.task == 'obb':
        model_path = args.model or 'yolo11n-obb.pt'
        data = os.path.join(ROOT, 'data', 'obb', 'data.yaml')
        default_name = f'obb_{args.imgsz}'
    else:
        model_path = args.model or 'yolo11n-pose.pt'
        data = os.path.join(ROOT, 'data', 'pose', 'data.yaml')
        default_name = f'pose_{args.imgsz}'
    data = args.data or data
    name = args.name or default_name

    print(f'[train] task={args.task} model={model_path} data={data} '
          f'imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} name={name}')
    model = YOLO(model_path)
    model.train(
        data=data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        project=os.path.join(ROOT, 'runs'),
        name=name,
        exist_ok=True,
        seed=0,
        patience=args.patience,
        save_period=20,
        plots=True,
        val=not args.no_val,
        pretrained=not model_path.endswith('.yaml'),
        **({} if args.lr0 is None else {'lr0': args.lr0}),
        **({} if args.freeze is None else {'freeze': args.freeze}),
    )
    print('[train] done:', name)


if __name__ == '__main__':
    main()
