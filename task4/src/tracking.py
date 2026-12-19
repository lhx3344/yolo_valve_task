# -*- coding: utf-8 -*-
"""Trackers: valve-dot quad (fixed numbering), wrench heads, and occlusion helpers."""
import itertools
import math

import cv2

import numpy as np

from geometry import (CANONICAL, order_quad, similarity_fit, apply_sim, quad_scale,
                      unwrap_near)
from kalman import PointKF, AngleKF


def _greedy_match(cost, gate):
    """Greedy nearest matching; returns list of (row, col)."""
    pairs = []
    if cost.size == 0:
        return pairs
    used_r, used_c = set(), set()
    order = np.argsort(cost, axis=None)
    for flat in order:
        r, c = np.unravel_index(flat, cost.shape)
        if cost[r, c] > gate or r in used_r or c in used_c:
            continue
        pairs.append((int(r), int(c)))
        used_r.add(r)
        used_c.add(c)
    return pairs


class DotTracker:
    """Maintains 4 valve-dot tracks with stable IDs (clockwise from topmost at init).

    Dots are rigid on the valve body, so a similarity fit from the visible dots is
    used to reconstruct occluded ones.
    """

    def __init__(self, max_miss=200, gate_frac=0.55):
        self.max_miss = max_miss
        self.gate_frac = gate_frac
        self.kfs = []
        self.miss = []
        self.initialized = False
        self.scale = None
        self.age = 0

    @staticmethod
    def _select_quad(dets, frame_size=None, prefer=None, require_near=None):
        """Pick 4 detections that form a compact, plausible flange quad.

        Returns None when no combination passes the geometric constraints; the
        caller should wait for a better frame (avoids locking onto loose nuts or
        scattered false dots on the table).
        """
        if len(dets) <= 4:
            cand = list(dets)
            if frame_size is not None:
                if len(cand) < 4:
                    return None
                q = np.array(order_quad([d['xy'] for d in cand]))
                if not DotTracker._quad_ok(q, *frame_size):
                    return None
                if require_near:
                    c0 = q.mean(axis=0)
                    sides = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
                    dn = min(float(np.hypot(c0[0] - p[0], c0[1] - p[1])) for p in require_near)
                    if dn > 1.2 * sides.max():
                        return None
            return cand
        best = None
        W, H = frame_size if frame_size is not None else (None, None)
        for comb in itertools.combinations(dets, 4):
            pts = order_quad([d['xy'] for d in comb])
            sides = np.array([np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)])
            if sides.min() < 5:
                continue
            cv = float(sides.std() / max(1e-6, sides.mean()))
            d1 = np.linalg.norm(pts[0] - pts[2]); d2 = np.linalg.norm(pts[1] - pts[3])
            ratio = float((d1 + d2) / 2 / max(1e-6, sides.mean()))
            if W is not None:
                min_dim = min(W, H)
                if sides.max() > 0.35 * min_dim or sides.min() < 0.02 * min_dim:
                    continue
                if sides.max() / max(1e-6, sides.min()) > 1.8:
                    continue
                if require_near:
                    c0 = pts.mean(axis=0)
                    dn = min(float(np.hypot(c0[0] - p[0], c0[1] - p[1])) for p in require_near)
                    if dn > 1.2 * sides.max():
                        continue
                area = abs(cv2.contourArea(pts.astype(np.float32)))
                if area > 0.10 * W * H:
                    continue
                if area < 0.30 * sides.min() * sides.max():
                    continue
                if not (1.05 <= ratio <= 1.9):
                    continue
            mc = float(np.mean([d.get('conf', 1.0) for d in comb]))
            score = 2.0 * cv + 0.5 * abs(ratio - math.sqrt(2.0)) - 0.2 * mc
            if prefer and W is not None:
                c = pts.mean(axis=0)
                dmin = min(float(np.hypot(c[0] - p[0], c[1] - p[1])) for p in prefer)
                score += 2.0 * dmin / min_dim
            if best is None or score < best[0]:
                best = (score, comb)
        return list(best[1]) if best is not None else None

    @staticmethod
    def _quad_ok(quad, W, H):
        q = np.asarray(quad, dtype=np.float64)
        sides = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
        if sides.min() < 0.02 * min(W, H) or sides.max() > 0.35 * min(W, H):
            return False
        if sides.max() / max(1e-6, sides.min()) > 1.8:
            return False
        area = abs(cv2.contourArea(q.astype(np.float32)))
        if area > 0.10 * W * H or area < 0.30 * sides.min() * sides.max():
            return False
        return True

    def _init(self, dets, frame_size=None, prefer=None, require_near=None):
        dets = self._select_quad(dets, frame_size, prefer, require_near)
        if not dets:
            return None
        pts = order_quad([d['xy'] for d in dets])
        self.kfs = [PointKF(p, q=8.0, r=25.0) for p in pts]
        self.miss = [0, 0, 0, 0]
        self.initialized = True
        self.scale = quad_scale(pts)
        self.age = 0
        return pts

    def step(self, dets, frame_size=None, prefer=None, require_near=None):
        """dets: list of dicts with 'xy' (and optional 'conf'). Returns quad (4x2) or None."""
        self.age += 1
        if not self.initialized:
            if len(dets) >= 4:
                dets = sorted(dets, key=lambda d: d.get('conf', 1.0), reverse=True)[:12]
                return self._init(dets, frame_size, prefer, require_near)
            return None

        preds = np.array([kf.predict() for kf in self.kfs])
        for i in range(4):
            self.miss[i] += 1
        if dets and len(dets) > 0:
            cost = np.linalg.norm(preds[:, None, :] - np.array([d['xy'] for d in dets])[None, :, :], axis=2)
            gate = max(20.0, self.gate_frac * (self.scale or 100.0))
            for r, c in _greedy_match(cost, gate):
                self.kfs[r].update(dets[c]['xy'])
                self.miss[r] = 0

        if min(self.miss) > self.max_miss:
            self.initialized = False
            return None

        visible = [i for i in range(4) if self.miss[i] == 0]
        if len(visible) >= 2:
            src = CANONICAL[visible]
            dst = np.array([self.kfs[i].pos for i in visible])
            A, t = similarity_fit(src, dst)
            quad = apply_sim(A, t, CANONICAL)
            self.scale = quad_scale(quad)
        else:
            quad = np.array([kf.pos for kf in self.kfs])
            self.scale = quad_scale(quad) if np.all(np.isfinite(quad)) else self.scale
        if frame_size is not None and not self._quad_ok(quad, frame_size[0], frame_size[1]):
            self.initialized = False
            return None
        return quad

    @property
    def visible_count(self):
        return int(sum(1 for m in self.miss if m == 0))


class HeadTrack:
    def __init__(self, det):
        xy = det['xy']
        self.pos_kf = PointKF(xy, q=30.0, r=50.0)
        self.ang_kf = AngleKF(det['angle'], q=0.05, r=0.12)
        self.quad = det.get('quad')
        self.conf = det.get('conf', 1.0)
        self.miss = 0
        self.hits = 1
        self.angle = det['angle']
        self.last_observed = True


class HeadTracker:
    """Tracks wrench heads (OBB). Pairs heads that fall inside the same wrench box."""

    def __init__(self, max_miss=8, gate_frac=1.2):
        self.tracks = []
        self.max_miss = max_miss
        self.gate_frac = gate_frac

    def step(self, dets, wrench_boxes=None):
        for tr in self.tracks:
            tr.pos_kf.predict()
            tr.ang_kf.predict()
            tr.miss += 1
            tr.last_observed = False

        if dets:
            preds = np.array([tr.pos_kf.pos for tr in self.tracks]) if self.tracks else np.zeros((0, 2))
            costs = []
            if len(preds):
                costs = np.linalg.norm(preds[:, None, :] - np.array([d['xy'] for d in dets])[None, :, :], axis=2)
            matched_d = set()
            if len(preds):
                # gate scales with head size (diagonal of OBB)
                gate = 90.0
                for r, c in _greedy_match(costs, gate):
                    tr = self.tracks[r]
                    tr.pos_kf.update(dets[c]['xy'])
                    tr.ang_kf.update(dets[c]['angle'])
                    tr.angle = unwrap_near(dets[c]['angle'], tr.angle)
                    tr.quad = dets[c].get('quad')
                    tr.conf = dets[c].get('conf', 1.0)
                    tr.miss = 0
                    tr.hits += 1
                    tr.last_observed = True
                    matched_d.add(c)
            for c, d in enumerate(dets):
                if c not in matched_d:
                    self.tracks.append(HeadTrack(d))
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss]
        self._pair(wrench_boxes or [])
        return self.tracks

    def _pair(self, wrench_boxes):
        for tr in self.tracks:
            tr.pair = None
            tr.axis_angle = tr.angle

        def link(a, b):
            v = b.pos_kf.pos - a.pos_kf.pos
            axis = math.atan2(v[1], v[0])
            a.pair, b.pair = b, a
            a.axis_angle = b.axis_angle = axis

        # 1) heads inside the same wrench detection box
        paired = set()
        for box in wrench_boxes:
            inside = [t for t in self.tracks if box_contains(box, t.pos_kf.pos, margin=0.15)]
            inside = [t for t in inside if id(t) not in paired]
            if len(inside) >= 2:
                best = None
                for i in range(len(inside)):
                    for j in range(i + 1, len(inside)):
                        d = np.linalg.norm(inside[i].pos_kf.pos - inside[j].pos_kf.pos)
                        if best is None or d < best[0]:
                            best = (d, inside[i], inside[j])
                if best:
                    link(best[1], best[2])
                    paired.add(id(best[1])); paired.add(id(best[2]))

        # 2) fallback: pair the closest two fresh tracks (one visible wrench)
        rest = [t for t in self.tracks if t.pair is None and t.miss <= 2]
        if len(rest) >= 2:
            best = None
            for i in range(len(rest)):
                for j in range(i + 1, len(rest)):
                    d = np.linalg.norm(rest[i].pos_kf.pos - rest[j].pos_kf.pos)
                    if best is None or d < best[0]:
                        best = (d, rest[i], rest[j])
            if best:
                sizes = []
                for t in rest:
                    if t.quad is not None:
                        q = np.asarray(t.quad, dtype=np.float64)
                        sizes.append(np.linalg.norm(q.max(axis=0) - q.min(axis=0)))
                size = float(np.median(sizes)) if sizes else 80.0
                if best[0] < 8.0 * size:
                    link(best[1], best[2])


def box_contains(box, pt, margin=0.0):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (x1 - margin * w <= pt[0] <= x2 + margin * w and
            y1 - margin * h <= pt[1] <= y2 + margin * h)


def bbox_of_points(pts):
    p = np.asarray(pts).reshape(-1, 2)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def overlap_ratio(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a
