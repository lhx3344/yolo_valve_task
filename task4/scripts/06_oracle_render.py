# -*- coding: utf-8 -*-
"""Run the full temporal pipeline on oracle annotations and render an annotated video.

This is the 'upper bound' demo: geometry/temporal logic without detector errors.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from event_logic import TemporalConfig
from pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='test_720_clipB')
    ap.add_argument('--out', default=r'D:/task_yolo/task4/outputs')
    ap.add_argument('--min-frames', type=int, default=2)
    ap.add_argument('--max-gap', type=int, default=6)
    ap.add_argument('--smooth', type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = TemporalConfig(min_frames=args.min_frames, max_gap=args.max_gap,
                         smooth_window=args.smooth)
    pipe = Pipeline(cfg)
    frames = []
    obs_list = []
    for frame, obs, r in oracle.iter_video(args.video):
        frames.append(frame)
        obs_list.append(obs)
    name = args.video
    out_video = os.path.join(args.out, f'oracle_{name}.mp4')
    out_csv = os.path.join(args.out, f'oracle_{name}.csv')
    out_json = os.path.join(args.out, f'oracle_{name}.json')
    result = pipe.run(iter(frames), iter(obs_list), out_video=out_video,
                      out_csv=out_csv, out_json=out_json, fps=10)
    print('sequence (0-based):', result['sequence'])
    print('sequence (1-based):', [n + 1 for n in result['sequence']])
    print('full:', [n + 1 for n in result['full_sequence']])
    print('verdict:', result['verdict'])
    for r in result['runs']:
        print(f"  frames {r['start']}-{r['end']} nut={r['nut']} {r['direction']} "
              f"{r['accum_deg']}deg conf={r['consistency']}")
    print('video:', out_video)


if __name__ == '__main__':
    main()
