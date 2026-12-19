# -*- coding: utf-8 -*-
"""Train a crop-based (192x192) jaw keypoint regressor.

base : train=data/pose/train, val=data/pose/val, test=data/pose/test
adapt: train=data/pose/train + data/pose_clipA, val=data/pose/val, test=data/pose_clipB
"""
import argparse
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from crop_kpt import (IMG_SIZE, build_model, crop_params_from_box, make_crop,
                      kp_to_crop, to_tensor)

ROOT = r'D:/task_yolo/task4'
POSE = os.path.join(ROOT, 'data', 'pose')


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def gather(split_dirs):
    """split_dirs: list of (images_dir, labels_dir)."""
    items = []
    for img_dir, lab_dir in split_dirs:
        if not os.path.isdir(lab_dir):
            continue
        for fn in sorted(os.listdir(lab_dir)):
            if not fn.endswith('.txt'):
                continue
            stem = os.path.splitext(fn)[0]
            img = os.path.join(img_dir, stem + '.jpg')
            if not os.path.exists(img):
                continue
            for line in open(os.path.join(lab_dir, fn), encoding='utf-8'):
                v = line.split()
                if len(v) < 5 + 9:
                    continue
                items.append((img, line.strip()))
    return items


class KptDataset(Dataset):
    def __init__(self, items, train=False, size=IMG_SIZE, cache=True):
        self.items = items
        self.train = train
        self.size = size
        self.cache = {} if cache else None

    def _image(self, path):
        if self.cache is not None:
            if path not in self.cache:
                self.cache[path] = imread_u(path)
            return self.cache[path]
        return imread_u(path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, line = self.items[idx]
        v = line.split()
        img = self._image(path)
        H, W = img.shape[:2]
        cx, cy, bw, bh = map(float, v[1:5])
        box = [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H]
        kp = np.array([float(x) for x in v[5:]]).reshape(3, 3)
        kp_xy = kp[:, :2] * np.array([W, H])
        diag = max(1.0, math.hypot(box[2] - box[0], box[3] - box[1]))

        ccx, ccy, side = crop_params_from_box(box)
        crop, _ = make_crop(img, ccx, ccy, side, self.size)
        kp_c = kp_to_crop(kp_xy, ccx, ccy, side, self.size)

        if self.train:
            # random affine (rotation / scale / translation)
            ang = random.uniform(-12, 12)
            sc = random.uniform(0.9, 1.1)
            M = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), ang, sc)
            M[0, 2] += random.uniform(-8, 8)
            M[1, 2] += random.uniform(-8, 8)
            crop = cv2.warpAffine(crop, M, (self.size, self.size), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            ones = np.ones((3, 1))
            kp_c = (np.hstack([kp_c, ones]) @ M.T)
            # horizontal flip + swap tips
            if random.random() < 0.5:
                crop = crop[:, ::-1].copy()
                kp_c[:, 0] = self.size - 1 - kp_c[:, 0]
                kp_c = kp_c[[1, 0, 2]]
            # color jitter
            crop = crop.astype(np.float32)
            crop = crop * random.uniform(0.8, 1.2) + random.uniform(-15, 15)
            crop = np.clip(crop, 0, 255).astype(np.uint8)

        target = (kp_c / self.size).reshape(-1).astype(np.float32)
        return to_tensor(crop), torch.from_numpy(target), torch.tensor(diag, dtype=torch.float32)


def weighted_loss(pred, target, beta=0.02):
    # pred/target normalized crop coords; weight tips 2x, center 1x
    d = pred - target
    w = torch.tensor([2.0, 2.0, 2.0, 2.0, 1.0, 1.0], device=pred.device)
    d = d * w
    return nn.functional.smooth_l1_loss(d, torch.zeros_like(d), beta=beta)


@torch.no_grad()
def evaluate(model, loader, size=IMG_SIZE, device='cpu'):
    model.eval()
    errs = {0: [], 1: [], 2: []}
    for x, y, diag in loader:
        x = x.to(device)
        pred = model(x).cpu().numpy() * size
        gt = y.numpy() * size
        for i in range(pred.shape[0]):
            # error in original pixels = crop error * side / size; side = crop from bbox
            # we didn't store side; use diag and relation? Instead normalize by GT bbox diag in original:
            # crop error / size * side / diag. side/diag is not directly available -> return side too is better.
            pass
    return None


def evaluate_pck(model, items, size=IMG_SIZE, device='cpu', cache=True):
    """PCK in original pixels normalized by GT bbox diagonal."""
    model.eval()
    img_cache = {}
    errs = {0: [], 1: [], 2: []}
    for path, line in items:
        if path not in img_cache:
            img_cache[path] = imread_u(path)
        img = img_cache[path]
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
        pred_orig = pred * side / size + np.array([ccx - side / 2, ccy - side / 2])
        for k in range(3):
            e = float(np.linalg.norm(pred_orig[k] - kp_xy[k]) / diag)
            errs[k].append(e)
    out = {}
    for k, name in enumerate(('tip1', 'tip2', 'center')):
        a = np.array(errs[k])
        out[name] = dict(n=len(a), PCK05=round(float((a <= .05).mean()), 4),
                         PCK10=round(float((a <= .1).mean()), 4),
                         med=round(float(np.median(a)), 4))
    allv = np.array([x for v in errs.values() for x in v])
    out['all'] = dict(n=len(allv), PCK05=round(float((allv <= .05).mean()), 4),
                      PCK10=round(float((allv <= .1).mean()), 4),
                      med=round(float(np.median(allv)), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['base', 'adapt'], default='base')
    ap.add_argument('--init', default=None)
    ap.add_argument('--name', default=None)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--size', type=int, default=IMG_SIZE)
    args = ap.parse_args()

    if args.mode == 'base':
        train_dirs = [(os.path.join(POSE, 'images/train'), os.path.join(POSE, 'labels/train'))]
        val_dirs = [(os.path.join(POSE, 'images/val'), os.path.join(POSE, 'labels/val'))]
        test_dirs = [(os.path.join(POSE, 'images/test'), os.path.join(POSE, 'labels/test'))]
        name = args.name or 'crop_kpt'
    else:
        train_dirs = [
            (os.path.join(POSE, 'images/train'), os.path.join(POSE, 'labels/train')),
            (os.path.join(ROOT, 'data/pose_clipA/images'), os.path.join(ROOT, 'data/pose_clipA/labels')),
        ]
        val_dirs = [(os.path.join(POSE, 'images/val'), os.path.join(POSE, 'labels/val'))]
        test_dirs = [(os.path.join(ROOT, 'data/pose_clipB/images'), os.path.join(ROOT, 'data/pose_clipB/labels'))]
        name = args.name or 'crop_kpt_adapt'
    train_items = gather(train_dirs)
    val_items = gather(val_dirs)
    test_items = gather(test_dirs)
    print(f'mode={args.mode} train={len(train_items)} val={len(val_items)} test={len(test_items)}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(pretrained=(args.init is None))
    if args.init:
        ckpt = torch.load(args.init, map_location='cpu')
        model.load_state_dict(ckpt.get('model', ckpt))
    model.to(device)

    train_ds = KptDataset(train_items, train=True, size=args.size, cache=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, drop_last=False)
    val_ds = KptDataset(val_items, train=False, size=args.size, cache=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    out_dir = os.path.join(ROOT, 'runs', name)
    os.makedirs(os.path.join(out_dir, 'weights'), exist_ok=True)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = weighted_loss(pred, y)
            loss.backward()
            opt.step()
            tot += float(loss) * x.size(0)
            n += x.size(0)
        sched.step()
        # quick val PCK (val loader not cached images across epochs; use items directly)
        vm = evaluate_pck(model, val_items, size=args.size, device=device)
        score = vm['all']['PCK05']
        if score > best:
            best = score
            torch.save(dict(model=model.state_dict(), size=args.size, val=vm), os.path.join(out_dir, 'weights', 'best.pt'))
        torch.save(dict(model=model.state_dict(), size=args.size, val=vm), os.path.join(out_dir, 'weights', 'last.pt'))
        print(f'ep {ep:3d} loss {tot / max(1, n):.5f} val PCK05 {score:.4f} PCK10 {vm["all"]["PCK10"]:.4f} '
              f'({time.time() - t0:.1f}s)')

    print('test:')
    test_metrics = evaluate_pck(model, test_items, size=args.size, device=device)
    print(test_metrics)
    torch.save(dict(model=model.state_dict(), size=args.size, test=test_metrics),
               os.path.join(out_dir, 'weights', 'final.pt'))


if __name__ == '__main__':
    main()
