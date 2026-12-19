# -*- coding: utf-8 -*-
"""Build clipA -> clipB adaptation split for the pose keypoint model."""
import csv
import os
import shutil

ROOT = r'D:/task_yolo/task4'
POSE = os.path.join(ROOT, 'data', 'pose')
MANIFEST = os.path.join(ROOT, 'data', 'videos', 'test_720_manifest.csv')


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    rows = list(csv.DictReader(open(MANIFEST, encoding='utf-8-sig')))
    groups = {'test_720_clipA': [], 'test_720_clipB': []}
    for r in rows:
        if r['video'] in groups:
            groups[r['video']].append(r['stem'])
    for video, tag in (('test_720_clipA', 'pose_clipA'), ('test_720_clipB', 'pose_clipB')):
        n = 0
        for stem in groups[video]:
            img = os.path.join(POSE, 'images', 'test', stem + '.jpg')
            lab = os.path.join(POSE, 'labels', 'test', stem + '.txt')
            if not (os.path.exists(img) and os.path.exists(lab)):
                continue
            link_or_copy(img, os.path.join(ROOT, 'data', tag, 'images', stem + '.jpg'))
            link_or_copy(lab, os.path.join(ROOT, 'data', tag, 'labels', stem + '.txt'))
            n += 1
        print(tag, n, 'frames')
    yaml = '''path: "D:/task_yolo/task4/data"
train:
  - "pose/images/train"
  - "pose_clipA/images"
val: "pose/images/val"
test: "pose_clipB/images"
nc: 1
names:
  0: wrench_head
kpt_shape: [3, 3]
flip_idx: [1, 0, 2]
'''
    p = os.path.join(ROOT, 'data', 'pose_adapt.yaml')
    open(p, 'w', encoding='utf-8').write(yaml)
    print('wrote', p)


if __name__ == '__main__':
    main()
