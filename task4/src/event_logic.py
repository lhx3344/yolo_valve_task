# -*- coding: utf-8 -*-
"""Temporal smoothing and nut-operation segmentation.

Inputs are per-frame engagement labels (hole id or None) plus the wrench-head axis
angle observed while engaged. Outputs operation runs, direction statistics and the
first-occurrence nut sequence.
"""
import math
from dataclasses import dataclass, field

from geometry import unwrap_near, check_sequence


@dataclass
class TemporalConfig:
    min_frames: int = 2          # a run must last this many frames
    max_gap: int = 6             # fill gaps between equal labels up to this many frames
    smooth_window: int = 5       # majority filter window (frames, odd)
    max_step_deg: float = 60.0   # ignore per-step axis jumps larger than this (re-grip)
    min_angle_deg: float = 8.0   # minimum |accumulated| rotation to call a direction
    require_turn: bool = False   # if True, rejects dwell-only runs
    min_observed: int = 2        # minimum frames with an actual head detection
    min_obs_ratio: float = 0.25  # observed frames / run frames


def mode_filter(labels, window):
    if window <= 1:
        return list(labels)
    n = len(labels)
    half = window // 2
    out = list(labels)
    for i in range(n):
        seg = [x for x in labels[max(0, i - half):min(n, i + half + 1)] if x is not None]
        if not seg:
            continue
        counts = {}
        for x in seg:
            counts[x] = counts.get(x, 0) + 1
        best = max(counts, key=counts.get)
        if counts[best] / len(seg) >= 0.5:
            out[i] = best
    return out


def fill_gaps(labels, max_gap):
    lab = list(labels)
    n = len(lab)
    i = 0
    while i < n:
        if lab[i] is not None:
            i += 1
            continue
        j = i
        while j < n and lab[j] is None:
            j += 1
        if i > 0 and j < n and lab[i - 1] == lab[j] and (j - i) <= max_gap:
            for k in range(i, j):
                lab[k] = lab[i - 1]
        i = j
    return lab


def run_lengths(labels):
    runs = []
    n = len(labels)
    i = 0
    while i < n:
        if labels[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        runs.append((i, j, labels[i]))
        i = j + 1
    return runs


def direction_stats(axes, start, end, max_step_deg):
    ref = None
    acc = 0.0
    pos = neg = steps = 0
    for t in range(start, end + 1):
        ax = axes[t]
        if ax is None:
            continue
        if ref is None:
            ref = ax
            continue
        u = unwrap_near(ax, ref)
        d = math.degrees(u - ref)
        ref = u
        if abs(d) <= max_step_deg:
            acc += d
            pos += d > 0.5
            neg += d < -0.5
            steps += 1
    if steps == 0:
        direction, conf = 'unknown', 0.0
    else:
        conf = max(pos, neg) / max(1, pos + neg)
        if abs(acc) < 8.0:
            direction = 'unknown'
        else:
            direction = 'CW' if acc > 0 else 'CCW'
    return dict(accum_deg=round(acc, 1), pos=pos, neg=neg, steps=steps,
                direction=direction, consistency=round(conf, 2))


def extract(labels, axes, config: TemporalConfig, observed=None):
    """Return smoothed labels, runs and operations."""
    labels = mode_filter(labels, config.smooth_window)
    labels = fill_gaps(labels, config.max_gap)
    runs = []
    for a, b, k in run_lengths(labels):
        frames = b - a + 1
        if frames < config.min_frames:
            continue
        obs_n = frames
        if observed is not None:
            obs_n = int(sum(1 for t in range(a, b + 1) if observed[t]))
            if obs_n < config.min_observed or obs_n / max(1, frames) < config.min_obs_ratio:
                continue
        stats = direction_stats(axes, a, b, config.max_step_deg)
        accepted = frames >= config.min_frames
        if config.require_turn:
            accepted = accepted and abs(stats['accum_deg']) >= config.min_angle_deg
        if not accepted:
            continue
        runs.append(dict(start=a, end=b, frames=frames, observed=obs_n, nut=int(k), **stats))

    first, seen = [], set()
    for r in runs:
        if r['nut'] not in seen:
            seen.add(r['nut'])
            first.append(r['nut'])
    result = check_sequence(first)
    return dict(labels=labels, runs=runs, sequence=first,
                full_sequence=[r['nut'] for r in runs], verdict=result)
