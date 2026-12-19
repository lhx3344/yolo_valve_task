# -*- coding: utf-8 -*-
"""PyCharm one-click launcher for task 4.

Right-click this file -> Run 'run_in_pycharm'. No arguments = correct-order demo.
For your own video:
    Run -> Edit Configurations -> Parameters:
        --video "D:/path/to/test.mp4"            # zero-shot weights
        --video "D:/path/to/test.mp4" --adapted  # weights fine-tuned on clipA camera
        --video ... --tta --dot-fallback         # extra robustness switches
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=os.path.join(ROOT, 'data', 'videos', 'test_720_clipB_part1.mp4'))
    ap.add_argument('--name', default=None)
    ap.add_argument('--adapted', action='store_true',
                    help='use the clipA-camera fine-tuned weights (runs/*_adapt_cmp/weights/last.pt)')
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--dot-fallback', action='store_true')
    ap.add_argument('--require-turn', action='store_true')
    ap.add_argument('--contact', action='store_true', help='crop keypoint contact gate (fallback mode)')
    ap.add_argument('--contact-strict', action='store_true', help='crop keypoint contact gate with no fallback')
    ap.add_argument('--device', default=None, help="'auto' (default), 0, or 'cpu'")
    ap.add_argument('--check', action='store_true', help='only print interpreter / torch / ultralytics status')
    ap.add_argument('--extra', default='', help='extra arguments forwarded to scripts/06_infer.py')
    args = ap.parse_args()

    if args.check:
        import platform
        print('python :', sys.executable)
        print('version:', platform.python_version())
        try:
            import torch
            print('torch  :', torch.__version__, 'cuda:', torch.cuda.is_available(),
                  torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
        except Exception as e:
            print('torch  :', e)
        try:
            import ultralytics
            print('ultra  :', ultralytics.__version__)
        except Exception as e:
            print('ultra  :', e)
        print('cwd    :', os.getcwd())
        print('root   :', ROOT)
        return

    if args.adapted:
        # new reproducible fine-tune (fixed 30 epochs); fall back to the older adapt run
        det = os.path.join(ROOT, 'runs', 'detect_adapt_cmp', 'weights', 'last.pt')
        obb = os.path.join(ROOT, 'runs', 'obb_adapt_cmp', 'weights', 'last.pt')
        if not os.path.exists(det):
            det = os.path.join(ROOT, 'runs', 'detect_adapt', 'weights', 'best.pt')
        if not os.path.exists(obb):
            obb = os.path.join(ROOT, 'runs', 'obb_adapt', 'weights', 'best.pt')
    else:
        det = os.path.join(ROOT, 'runs', 'detect_1280', 'weights', 'best.pt')
        obb = os.path.join(ROOT, 'runs', 'obb_1280', 'weights', 'best.pt')
    if not os.path.exists(det) or not os.path.exists(obb):
        raise SystemExit(f'missing weights:\n  {det}\n  {obb}')

    name = args.name
    if not name and args.adapted:
        name = os.path.splitext(os.path.basename(args.video))[0] + '_adapt'
    cmd = [sys.executable, os.path.join(ROOT, 'scripts', '06_infer.py'),
           '--video', args.video, '--detect', det, '--obb', obb]
    if name:
        cmd += ['--name', name]
    if args.contact or args.contact_strict:
        crop_w = os.path.join(ROOT, 'runs', 'crop_kpt_adapt', 'weights', 'last.pt')
        if os.path.exists(crop_w):
            cmd += ['--crop-kpt', crop_w]
        else:
            pose = os.path.join(ROOT, 'runs', 'pose_adapt', 'weights', 'last.pt')
            if not os.path.exists(pose):
                pose = os.path.join(ROOT, 'runs', 'pose_1280', 'weights', 'best.pt')
            cmd += ['--pose', pose]
        cmd += ['--contact-gate']
        if args.contact_strict:
            cmd += ['--no-contact-fallback']
    if args.device:
        cmd += ['--device', args.device]
    for flag, on in (('--tta', args.tta), ('--dot-fallback', args.dot_fallback),
                     ('--require-turn', args.require_turn)):
        if on:
            cmd.append(flag)
    if args.extra:
        cmd += args.extra.split()

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    print('RUN:', ' '.join(cmd))
    print('CWD:', ROOT)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print('done. results are in', os.path.join(ROOT, 'outputs'))


if __name__ == '__main__':
    main()
