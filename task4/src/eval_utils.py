# -*- coding: utf-8 -*-
"""Sequence alignment (square symmetries) and metrics."""
SYMMETRIES = [
    [0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2],
    [0, 3, 2, 1], [1, 0, 3, 2], [2, 1, 0, 3], [3, 2, 1, 0],
]


def map_sequence(seq, perm):
    return [perm[int(x)] for x in seq]


def align_to_gt(pred, gt):
    """Return (best_perm, mapped_pred, exact) under the 8 square symmetries."""
    if not pred:
        return None, [], False
    best = None
    for perm in SYMMETRIES:
        mapped = map_sequence(pred, perm)
        k = 0
        for a, b in zip(mapped, gt):
            if a == b:
                k += 1
            else:
                break
        if best is None or k > best[0]:
            best = (k, perm, mapped)
    k, perm, mapped = best
    return perm, mapped, mapped == list(gt)


def frame_agreement(gt_labels, pred_labels):
    """Best symmetry and agreement over frames where both are non-None."""
    n = min(len(gt_labels), len(pred_labels))
    best = None
    for perm in SYMMETRIES:
        mapped = [None if x is None else perm[int(x)] for x in pred_labels[:n]]
        both = [(g, p) for g, p in zip(gt_labels[:n], mapped) if g is not None and p is not None]
        agree = sum(1 for g, p in both if g == p)
        score = agree / max(1, len(both))
        if best is None or score > best[0]:
            best = (score, perm, agree, len(both), mapped)
    return best
