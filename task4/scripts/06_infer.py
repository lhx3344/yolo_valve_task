# -*- coding: utf-8 -*-
"""Model-based video inference for task 4: detect -> track -> segment -> verdict."""
import argparse
import hashlib
import os
import shutil
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from models import ModelBundle
from event_logic import TemporalConfig
from pipeline import Pipeline


def _ascii_video_path(path):
    """cv2.VideoCapture/VideoWriter fail on non-ASCII Windows paths; hardlink/copy to ASCII cache."""
    try:
        path.encode('ascii')
        return path
    except UnicodeEncodeError:
        pass
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs', '_video_cache')
    os.makedirs(cache, exist_ok=True)
    h = hashlib.md5(os.path.abspath(path).encode('utf-8')).hexdigest()[:10]
    dst = os.path.join(cache, h + (os.path.splitext(path)[1] or '.mp4'))
    if not os.path.exists(dst):
        try:
            os.link(path, dst)
        except OSError:
            shutil.copy2(path, dst)
    return dst


def _safe_name(name):
    try:
        name.encode('ascii')
        return name
    except UnicodeEncodeError:
        return 'video_' + hashlib.md5(name.encode('utf-8')).hexdigest()[:8]


def video_fps(path, default=10.0):
    """Read the source frame rate; fall back to `default` when unavailable."""
    cap = cv2.VideoCapture(_ascii_video_path(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 0.0
    finally:
        cap.release()
    if not (1.0 <= fps <= 240.0):
        return default
    return fps


def frame_iter(path, max_frames=0):
    path = _ascii_video_path(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open video: {path}')
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
        n += 1
        if max_frames and n >= max_frames:
            break
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=r'D:/task_yolo/task4/data/videos/test_720_clipB.mp4')
    ap.add_argument('--detect', default=r'D:/task_yolo/task4/runs/detect_1280/weights/best.pt')
    ap.add_argument('--obb', default=r'D:/task_yolo/task4/runs/obb_1280/weights/best.pt')
    ap.add_argument('--out-dir', default=r'D:/task_yolo/task4/outputs')
    ap.add_argument('--name', default=None)
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--device', default='auto', help="'auto' (CUDA if available), 0, or 'cpu'")
    ap.add_argument('--det-conf', type=float, default=0.25)
    ap.add_argument('--obb-conf', type=float, default=0.15)
    ap.add_argument('--min-frames', type=int, default=2)
    ap.add_argument('--max-gap', type=int, default=6)
    ap.add_argument('--smooth', type=int, default=5)
    ap.add_argument('--require-turn', action='store_true')
    ap.add_argument('--min-observed', type=int, default=2)
    ap.add_argument('--min-obs-ratio', type=float, default=0.25)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--fps', type=float, default=0.0,
                    help='output video fps (0 = read from the source video)')
    ap.add_argument('--tta', action='store_true', help='TTA for the detect model (OBB does not support it)')
    ap.add_argument('--require-nut', action='store_true', help='require a detected nut near the engaged hole')
    ap.add_argument('--dot-fallback', action='store_true', help='initialise the valve quad from 4 nut centres if OBB dots fail')
    ap.add_argument('--roi-gate', action='store_true', help='drop nut/wrench/head detections outside the flange ROI')
    ap.add_argument('--roi-crop', action='store_true', help='re-run OBB on a cropped flange ROI for better small-object detection')
    ap.add_argument('--roi-margin', type=float, default=0.35, help='ROI expansion margin (fraction of quad size)')
    ap.add_argument('--no-wrench-box', action='store_true', help='do not use whole-wrench boxes for head pairing')
    ap.add_argument('--obb-refine', default=None, help='weights for the ROI-crop refine OBB model')
    ap.add_argument('--valve', default=None, help='weights for the valve_body/valve_cover anchor detector')
    ap.add_argument('--pose', default=None, help='weights for the jaw-keypoint YOLO-pose model')
    ap.add_argument('--pose-conf', type=float, default=0.25)
    ap.add_argument('--crop-kpt', default=None, help='weights for the crop-based jaw keypoint regressor')
    ap.add_argument('--contact-gate', action='store_true', help='require jaw-keypoint contact before recording an operation')
    ap.add_argument('--no-contact-fallback', action='store_true', help='reject when pose/contact is unavailable (strict)')
    ap.add_argument('--contact-near-frac', type=float, default=0.50)
    ap.add_argument('--contact-lat-frac', type=float, default=0.50)
    ap.add_argument('--contact-min-kconf', type=float, default=0.30)
    ap.add_argument('--jaw-match-frac', type=float, default=1.2)
    ap.add_argument('--contact-no-axis', action='store_true', help='keep OBB axis instead of the jaw axis')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    name = _safe_name(args.name or os.path.splitext(os.path.basename(args.video))[0])
    bundle = ModelBundle(args.detect, args.obb, device=args.device, imgsz=args.imgsz,
                         det_conf=args.det_conf, obb_conf=args.obb_conf,
                         det_tta=args.tta, roi_crop=args.roi_crop, roi_margin=args.roi_margin,
                         refine_weights=args.obb_refine, valve_weights=args.valve,
                         pose_weights=args.pose, pose_conf=args.pose_conf,
                         crop_kpt_weights=args.crop_kpt)
    print(f'[device] {bundle.device}')
    cfg = TemporalConfig(min_frames=args.min_frames, max_gap=args.max_gap,
                         smooth_window=args.smooth, require_turn=args.require_turn,
                         min_observed=args.min_observed, min_obs_ratio=args.min_obs_ratio)
    pipe = Pipeline(cfg, require_nut=args.require_nut, dot_fallback=args.dot_fallback,
                    roi_gate=args.roi_gate, use_wrench_box=not args.no_wrench_box,
                    valve_required=bool(args.valve),
                    contact_gate=args.contact_gate,
                    contact_fallback=not args.no_contact_fallback,
                    contact_near_frac=args.contact_near_frac,
                    contact_lat_frac=args.contact_lat_frac,
                    contact_min_kconf=args.contact_min_kconf,
                    jaw_match_frac=args.jaw_match_frac,
                    contact_use_axis=not args.contact_no_axis)

    def obs_iter():
        for fr in frame_iter(args.video, args.max_frames):
            yield bundle.detect(fr)

    result = pipe.analyze(obs_iter())
    out_video = os.path.join(args.out_dir, f'model_{name}.mp4')
    out_csv = os.path.join(args.out_dir, f'model_{name}.csv')
    out_json = os.path.join(args.out_dir, f'model_{name}.json')
    out_fps = args.fps if args.fps > 0 else video_fps(args.video)
    print(f'[fps] output {out_fps:g}')
    pipe.save(result, out_video=out_video, out_csv=out_csv, out_json=out_json,
              frames_iter=frame_iter(args.video, args.max_frames), fps=out_fps)

    print('sequence (1-based):', [n + 1 for n in result['sequence']])
    print('full:', [n + 1 for n in result['full_sequence']])
    print('verdict:', result['verdict'])
    for r in result['runs']:
        print(f"  frames {r['start']}-{r['end']} nut={r['nut']} {r['direction']} "
              f"{r['accum_deg']}deg conf={r['consistency']}")
    print('video:', out_video)
    print('csv  :', out_csv)
    print('json :', out_json, '  <- sequence / verdict / runs')


if __name__ == '__main__':
    main()
