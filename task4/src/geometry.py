# -*- coding: utf-8 -*-
"""Geometry helpers: quad ordering, similarity transform, hole assignment, diagonal rule."""
import math

import numpy as np

# canonical unit square, clockwise from top-left
CANONICAL = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
DIAGONAL_PAIRS = {(0, 2), (1, 3)}


def order_quad(points):
    """Order 4 points clockwise on screen (image y down), starting from topmost-then-leftmost."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) != 4:
        raise ValueError('need 4 points')
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])  # increases clockwise on screen
    order = np.argsort(ang)
    pts = pts[order]
    # rotate so the topmost point (min y, then min x) is first
    k = int(np.lexsort((pts[:, 0], pts[:, 1]))[0])
    return np.roll(pts, -k, axis=0)


def similarity_fit(src, dst):
    """Least-squares 2D similarity (scale, rotation, translation): dst ~= s*R*src + t."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_s, dst - mu_d
    var = np.sum(a ** 2)
    if var < 1e-9:
        return np.eye(2) * 1.0, mu_d - mu_s
    # complex representation of similarity
    zs = a[:, 0] + 1j * a[:, 1]
    zd = b[:, 0] + 1j * b[:, 1]
    c = np.sum(zd * np.conj(zs)) / var
    A = np.array([[c.real, -c.imag], [c.imag, c.real]])
    t = mu_d - A @ mu_s
    return A, t


def apply_sim(A, t, pts):
    return (np.asarray(pts) @ A.T) + t


def quad_scale(quad):
    """Average side length of a quad."""
    quad = np.asarray(quad, dtype=np.float64)
    sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    return float(np.mean(sides))


def quad_diagonals(quad):
    quad = np.asarray(quad, dtype=np.float64)
    return float(np.linalg.norm(quad[0] - quad[2])), float(np.linalg.norm(quad[1] - quad[3]))


def canonical_position(point, quad):
    """Map an image point into the canonical unit square defined by quad (IDs 0..3)."""
    A, t = similarity_fit(quad, CANONICAL)
    return apply_sim(A, t, np.asarray(point, dtype=np.float64).reshape(1, 2))[0]


def nearest_hole(point, quad, max_dist_canonical=0.45):
    """Return (hole_index, canonical_distance)."""
    p = canonical_position(point, quad)
    d = np.linalg.norm(CANONICAL - p, axis=1)
    i = int(np.argmin(d))
    if d[i] > max_dist_canonical:
        return None, float(d[i])
    return i, float(d[i])


def canonical_center_distance(a, b, quad):
    pa = canonical_position(a, quad)
    pb = canonical_position(b, quad)
    return float(np.linalg.norm(pa - pb))


def is_diagonal_pair(a, b):
    return (a, b) in DIAGONAL_PAIRS or (b, a) in DIAGONAL_PAIRS


def check_sequence(seq):
    """Validate a 4-nut sequence against the diagonal rule.

    Valid if seq[0]-seq[1] is a diagonal pair, seq[2]-seq[3] is the other diagonal
    pair (order inside each pair may be either way). Accepts lengths < 4 as partial.
    """
    seq = [int(x) for x in seq if x is not None]
    if len(seq) < 2:
        return dict(ok=False, reason='fewer than 2 operations', complete=len(seq) == 4)
    if len(set(seq)) != len(seq):
        return dict(ok=False, reason='duplicate nut', complete=len(seq) == 4)
    if len(seq) == 2:
        ok = is_diagonal_pair(seq[0], seq[1])
        return dict(ok=ok, reason='' if ok else 'first two nuts are not diagonal', complete=False)
    if len(seq) == 3:
        ok12 = is_diagonal_pair(seq[0], seq[1])
        remaining = ({0, 1, 2, 3} - set(seq))
        ok = ok12 and len(remaining) == 1
        return dict(ok=ok, reason='' if ok else 'first two nuts are not diagonal', complete=False)
    if len(seq) > 4:
        return dict(ok=False, reason='more than 4 operations', complete=False)
    ok_first = is_diagonal_pair(seq[0], seq[1])
    ok_second = is_diagonal_pair(seq[2], seq[3])
    different_pairs = {seq[0], seq[1]} != {seq[2], seq[3]}
    ok = ok_first and ok_second and different_pairs and len(set(seq)) == 4
    reason = ''
    if not ok_first:
        reason = 'first pair not diagonal'
    elif not ok_second:
        reason = 'second pair not diagonal'
    elif not different_pairs:
        reason = 'two pairs are the same diagonal'
    return dict(ok=ok, reason=reason, complete=True)


def angle_of_long_edge(quad):
    """Undirected angle (mod pi) of the longest edge of an OBB quad."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    e0 = q[1] - q[0]
    e1 = q[2] - q[1]
    e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    return math.atan2(e[1], e[0])


def wrap_pi(a):
    while a >= math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def unwrap_near(angle, ref):
    """Return angle shifted by multiples of pi to be closest to ref (OBB axis is mod pi)."""
    a = angle
    while a - ref > math.pi / 2:
        a -= math.pi
    while ref - a > math.pi / 2:
        a += math.pi
    return a
