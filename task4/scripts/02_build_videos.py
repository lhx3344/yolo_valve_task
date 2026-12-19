# -*- coding: utf-8 -*-
"""Rebuild the 720p test video (and its two temporal blocks) from Roboflow frames.

The original raw video is not shipped with the dataset; frames are sampled from
two temporal blocks of one 720p video. Sorting by the M field restores order.

Output:
  task4/data/videos/test_720_full.mp4, test_720_clipA.mp4, test_720_clipB.mp4
  task4/data/videos/test_720_manifest.csv  (video, frame_idx, stem, M, src_split)
"""
import argparse
import csv
import os
import re
from collections import Counter

import cv2
import numpy as np
from PIL import Image

NAME_RE = re.compile(r'frame_(\d+)(?:_(\d+))?_jpg\.rf\.', re.IGNORECASE)
CLIP_A_MAX_M = 5204
CLIP_B_MIN_M = 24033


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_video(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f'cannot open writer: {path}')
    for f in frames:
        vw.write(f)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=r'D:/task_yolo/考核任务数据/螺母对角拧紧')
    ap.add_argument('--out', default=r'D:/task_yolo/task4/data/videos')
    ap.add_argument('--fps', type=float, default=10.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = []
    for split in ('train', 'valid', 'test'):
        d = os.path.join(args.src, split, 'images')
        for fn in os.listdir(d):
            if not fn.lower().endswith('.jpg'):
                continue
            m = NAME_RE.search(fn)
            N = int(m.group(1)); M = int(m.group(2)) if m.group(2) else None
            if M is None:
                continue
            with Image.open(os.path.join(d, fn)) as im:
                w, h = im.size
            if w != 1280:
                continue
            items.append(dict(stem=os.path.splitext(fn)[0], path=os.path.join(d, fn),
                              N=N, M=M, split=split))
    if not items:
        raise SystemExit('no 720p frames found')
    items.sort(key=lambda x: x['M'])
    clipA = [x for x in items if x['M'] <= CLIP_A_MAX_M]
    clipB = [x for x in items if x['M'] >= CLIP_B_MIN_M]
    print('frames', len(items), 'clipA', len(clipA), 'clipB', len(clipB),
          'M range', items[0]['M'], items[-1]['M'])

    def load(xs):
        out = []
        for x in xs:
            im = imread_u(x['path'])
            if im is not None:
                out.append(im)
        return out

    part1 = clipB[:60]
    part2 = clipB[60:]
    videos = [('test_720_clipA', clipA), ('test_720_clipB', clipB),
              ('test_720_full', items),
              ('test_720_clipB_part1', part1), ('test_720_clipB_part2', part2)]
    for name, xs in videos:
        frames = load(xs)
        path = os.path.join(args.out, name + '.mp4')
        write_video(path, frames, fps=args.fps)
        print('wrote', path, len(frames), 'frames')

    with open(os.path.join(args.out, 'test_720_manifest.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['video', 'frame_idx', 'stem', 'M', 'src_split'])
        for name, xs in videos:
            for i, x in enumerate(xs):
                wr.writerow([name, i, x['stem'], x['M'], x['split']])
    print('manifest:', os.path.join(args.out, 'test_720_manifest.csv'))


if __name__ == '__main__':
    main()
