# -*- coding: utf-8 -*-
"""Build a same-camera adaptation split: clipA -> train, clipB -> test.

Source OBB dataset: data/obb (test split contains all 720p annotated frames).
"""
import csv
import os
import shutil

ROOT = r'D:/task_yolo/task4'
MANIFEST = os.path.join(ROOT, 'data', 'videos', 'test_720_manifest.csv')
OBB = os.path.join(ROOT, 'data', 'obb')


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

    for name, tag in (('test_720_clipA', 'obb_clipA'), ('test_720_clipB', 'obb_clipB')):
        stems = []
        for stem in groups[name]:
            img = os.path.join(OBB, 'images', 'test', stem + '.jpg')
            lab = os.path.join(OBB, 'labels', 'test', stem + '.txt')
            if not (os.path.exists(img) and os.path.exists(lab)):
                continue
            link_or_copy(img, os.path.join(ROOT, 'data', tag, 'images', stem + '.jpg'))
            link_or_copy(lab, os.path.join(ROOT, 'data', tag, 'labels', stem + '.txt'))
            stems.append(stem)
        print(tag, len(stems), 'frames')

    yaml = '''path: "D:/task_yolo/task4/data"
train:
  - "obb/images/train"
  - "obb_clipA/images"
val: "obb/images/val"
test: "obb_clipB/images"
nc: 2
names:
  0: wrench_head
  1: valve_dot
'''
    path = os.path.join(ROOT, 'data', 'obb_adapt.yaml')
    open(path, 'w', encoding='utf-8').write(yaml)
    print('wrote', path)


if __name__ == '__main__':
    main()
