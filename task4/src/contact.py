# -*- coding: utf-8 -*-
"""Jaw-keypoint contact geometry.

jaw dict (pixels): tip1, tip2, center, kconf
hole: canonical hole index 0..3
quad: tracked valve_dot quad (image pixels, clockwise)
"""
import math

import numpy as np

from geometry import CANONICAL, similarity_fit, apply_sim


def _cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def contact_metrics(jaw, hole, quad,
                    near_frac=0.50, lat_frac=0.50,
                    depth_lo=-0.15, depth_hi=1.50,
                    min_kconf=0.30):
    """Return contact features and a boolean contact decision.

    t: hole projection on the tip1-tip2 mouth line (inside if 0..1)
    dcen: distance from hole to jaw center
    depth: hole projection along mouth->throat (jaw interior) direction
    lat: lateral distance from the mouth line
    """
    kc = jaw.get('kconf')
    if kc is not None and float(np.min(kc[:3])) < min_kconf:
        return None
    A, tvec = similarity_fit(quad, CANONICAL)
    to_can = lambda p: apply_sim(A, tvec, np.asarray(p, dtype=np.float64).reshape(1, 2))[0]
    p1, p2, pc = to_can(jaw['tip1']), to_can(jaw['tip2']), to_can(jaw['center'])
    mid = (p1 + p2) / 2
    v = p2 - p1
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return None
    u = pc - mid
    depthc = float(np.linalg.norm(u))
    inward = u / depthc if depthc > 1e-9 else np.array([0.0, 0.0])
    holec = CANONICAL[int(hole)]
    t = float(np.dot(holec - p1, v) / (L * L))
    lat = abs(_cross2(v, holec - p1)) / L
    dcen = float(np.linalg.norm(holec - pc))
    depth = float(np.dot(holec - mid, inward)) if depthc > 1e-9 else 0.0
    inside = 0.0 <= t <= 1.0
    near = dcen <= near_frac * L
    lat_ok = lat <= lat_frac * L
    depth_ok = True if depthc < 0.05 * L else (depth_lo * depthc <= depth <= depth_hi * depthc)
    ok = bool(inside and near and lat_ok and depth_ok)
    # continuous confidence in [0,1]
    score = 0.0
    if L > 0:
        score = max(0.0, 1.0 - dcen / max(1e-9, near_frac * L)) * \
                max(0.0, 1.0 - lat / max(1e-9, lat_frac * L))
        if not inside:
            score *= 0.0
        if depthc >= 0.05 * L and not depth_ok:
            score *= 0.3
    axis = math.atan2(float(p2[1] - p1[1]), float(p2[0] - p1[0]))
    return dict(ok=ok, score=round(float(score), 3),
                L=round(L, 4), depthc=round(depthc, 4), t=round(t, 3),
                lat=round(lat, 4), depth=round(depth, 4), dcen=round(dcen, 4),
                inside=bool(inside), near=bool(near), lat_ok=bool(lat_ok),
                depth_ok=bool(depth_ok), axis=axis,
                hole=int(hole))
