# -*- coding: utf-8 -*-
"""Task-4 video pipeline: detect -> track -> smooth/segment -> verdict -> annotated video."""
import csv
import json
import os

import cv2
import numpy as np

from geometry import CANONICAL, canonical_position, is_diagonal_pair
from tracking import DotTracker, HeadTracker, bbox_of_points, overlap_ratio
from event_logic import TemporalConfig, extract, direction_stats
from contact import contact_metrics

ENGAGE_CANONICAL_DIST = 0.35
COLORS = [(0, 200, 255), (0, 180, 0), (255, 160, 0), (200, 0, 200)]  # BGR per hole


def _chosen_head(quad, heads, max_miss=0):
    best = None
    for h in heads:
        if h.miss > max_miss:
            continue
        cp = canonical_position(h.pos_kf.pos, quad)
        d = np.linalg.norm(CANONICAL - cp, axis=1)
        k = int(np.argmin(d))
        if d[k] < ENGAGE_CANONICAL_DIST and (best is None or d[k] < best[1]):
            best = (k, float(d[k]), h)
    return best


class Pipeline:
    def __init__(self, config: TemporalConfig = None, max_obs_miss=1,
                 hand_bridge_miss=4, require_nut=False, nut_gate=0.30,
                 dot_fallback=False, fallback_after=5,
                 roi_gate=False, roi_margin=0.35, use_wrench_box=True,
                 valve_required=False, contact_gate=False, contact_fallback=True,
                 contact_near_frac=0.50, contact_lat_frac=0.50,
                 contact_min_kconf=0.30, jaw_match_frac=1.2, contact_use_axis=True):
        self.config = config or TemporalConfig()
        self.max_obs_miss = max_obs_miss
        self.hand_bridge_miss = hand_bridge_miss
        self.require_nut = require_nut
        self.nut_gate = nut_gate
        self.dot_fallback = dot_fallback
        self.fallback_after = fallback_after
        self.fallback_active = False
        self.roi_gate = roi_gate
        self.roi_margin = roi_margin
        self.use_wrench_box = use_wrench_box
        self.valve_required = valve_required
        self.contact_gate = contact_gate
        self.contact_fallback = contact_fallback
        self.contact_near_frac = contact_near_frac
        self.contact_lat_frac = contact_lat_frac
        self.contact_min_kconf = contact_min_kconf
        self.jaw_match_frac = jaw_match_frac
        self.contact_use_axis = contact_use_axis
        self.contact_stats = dict(accepted=0, rejected=0, missing=0, fallback=0)

    def _valve_filter(self, obs):
        valves = obs.get('valves') or []
        if not valves:
            if self.valve_required:
                out = dict(obs)
                out['dots'] = []
                out['nuts'] = []
                return out
            return obs
        boxes = []
        for v in valves:
            x1, y1, x2, y2 = v['box']
            w, h = x2 - x1, y2 - y1
            boxes.append([x1 - 0.15 * w, y1 - 0.15 * h, x2 + 0.15 * w, y2 + 0.15 * h])
        def inside(p):
            return any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in boxes)
        out = dict(obs)
        out['dots'] = [d for d in obs['dots'] if inside(d['xy'])]
        out['nuts'] = [n for n in obs['nuts'] if inside(n['xy'])]
        return out

    def _roi_of(self, quad):
        if quad is None:
            return None
        x1, y1 = quad.min(axis=0)
        x2, y2 = quad.max(axis=0)
        pad = self.roi_margin * max(x2 - x1, y2 - y1)
        return [float(x1 - pad), float(y1 - pad), float(x2 + pad), float(y2 + pad)]

    @staticmethod
    def _inside_roi(xy, roi):
        return roi[0] <= xy[0] <= roi[2] and roi[1] <= xy[1] <= roi[3]

    @staticmethod
    def _box_hits_roi(box, roi):
        return not (box[2] < roi[0] or box[0] > roi[2] or box[3] < roi[1] or box[1] > roi[3])

    def _filter_obs(self, obs, roi):
        if not self.roi_gate or roi is None:
            return obs
        out = dict(obs)
        out['nuts'] = [n for n in obs['nuts'] if self._inside_roi(n['xy'], roi)]
        out['wrenches'] = [w for w in obs['wrenches'] if self._box_hits_roi(w['box'], roi)]
        out['heads'] = [h for h in obs['heads'] if self._inside_roi(h['xy'], roi)]
        # dots define the ROI; hands are kept for occlusion bridging
        return out

    def _chosen(self, quad, heads, hands, nuts=None, jaws=None):
        best = _chosen_head(quad, heads, max_miss=self.max_obs_miss)
        if best is not None:
            if self._nut_ok(quad, best[0], nuts):
                return self._apply_contact(quad, best, jaws)
            best = None
        # allow KF coasting while a hand overlaps the predicted head
        for h in heads:
            if h.miss <= self.hand_bridge_miss and hands:
                hb = bbox_of_points(h.quad) if h.quad is not None else None
                if hb is not None:
                    if max(overlap_ratio(hb, hand['box']) for hand in hands) > 0.15:
                        cp = canonical_position(h.pos_kf.pos, quad)
                        d = np.linalg.norm(CANONICAL - cp, axis=1)
                        k = int(np.argmin(d))
                        if d[k] < ENGAGE_CANONICAL_DIST and (best is None or d[k] < best[1]):
                            if self._nut_ok(quad, k, nuts):
                                best = (k, float(d[k]), h)
        return self._apply_contact(quad, best, jaws) if best is not None else None

    def _apply_contact(self, quad, best, jaws):
        if not self.contact_gate:
            return best
        if not jaws:
            self.contact_stats['missing'] += 1
            return best if self.contact_fallback else None
        hx, hy = best[2].pos_kf.pos
        side = float(np.mean([np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]))
        maxd = self.jaw_match_frac * side
        jaw = min(jaws, key=lambda j: (j['center'][0] - hx) ** 2 + (j['center'][1] - hy) ** 2)
        dist = float(np.linalg.norm(np.asarray(jaw['center']) - np.asarray([hx, hy])))
        if dist > maxd:
            self.contact_stats['missing'] += 1
            return best if self.contact_fallback else None
        cm = contact_metrics(jaw, best[0], quad,
                             near_frac=self.contact_near_frac,
                             lat_frac=self.contact_lat_frac,
                             min_kconf=self.contact_min_kconf)
        try:
            best[2].jaw = jaw
            best[2].contact = cm
        except Exception:
            pass
        if cm is None:
            self.contact_stats['missing'] += 1
            return best if self.contact_fallback else None
        if cm['ok']:
            self.contact_stats['accepted'] += 1
            return best
        self.contact_stats['rejected'] += 1
        if self.contact_fallback:
            self.contact_stats['fallback'] += 1
            return best
        return None

    def _nut_ok(self, quad, hole, nuts):
        if not self.require_nut or not nuts:
            return True  # nut may be occluded; do not reject on missing detections
        for nut in nuts:
            cp = canonical_position(nut['xy'], quad)
            if int(np.argmin(np.linalg.norm(CANONICAL - cp, axis=1))) == hole:
                if np.linalg.norm(CANONICAL[hole] - cp) < self.nut_gate:
                    return True
        return False

    def analyze(self, obs_iter):
        """Run tracking/segmentation over observations only (no frames kept in memory)."""
        dots_t = DotTracker()
        heads_t = HeadTracker()
        labels, axes, dists, observed = [], [], [], []
        states = []
        fallback_frames = 0
        self.contact_stats = dict(accepted=0, rejected=0, missing=0, fallback=0)
        for idx, obs in enumerate(obs_iter):
            obs_v = self._valve_filter(obs)
            dot_dets = obs_v['dots']
            if self.dot_fallback:
                if (not dots_t.initialized and not self.fallback_active
                        and idx >= self.fallback_after and len(obs_v['nuts']) >= 4):
                    dot_dets = [dict(xy=n['xy'], conf=n.get('conf', 1.0)) for n in obs_v['nuts']]
                    self.fallback_active = True
                elif self.fallback_active:
                    if len(obs_v['nuts']) >= 4:
                        dot_dets = [dict(xy=n['xy'], conf=n.get('conf', 1.0)) for n in obs_v['nuts']]
                    elif len(obs_v['dots']) >= 2:
                        dot_dets = obs_v['dots']
                if self.fallback_active:
                    fallback_frames += 1
            heads_near = [h['xy'] for h in obs.get('heads', [])]
            prefer = heads_near + \
                     [((h['box'][0] + h['box'][2]) / 2, (h['box'][1] + h['box'][3]) / 2)
                      for h in obs.get('hands', [])]
            quad = dots_t.step(dot_dets, obs_v.get('frame_size'), prefer,
                               require_near=heads_near)
            roi = self._roi_of(quad)
            obs_f = self._filter_obs(obs_v, roi)
            wboxes = [w['box'] for w in obs_f['wrenches']] if self.use_wrench_box else []
            heads = heads_t.step(obs_f['heads'], wboxes)
            best = self._chosen(quad, heads, obs_f['hands'], obs_f.get('nuts', []), obs.get('jaws', [])) if quad is not None else None
            label = None if best is None else best[0]
            axis = None if best is None else best[2].axis_angle
            cm = None if best is None else getattr(best[2], 'contact', None)
            if cm is not None and cm.get('ok') and self.contact_use_axis:
                axis = cm.get('axis', axis)
            dist = None if best is None else best[1]
            labels.append(label)
            axes.append(axis)
            dists.append(dist)
            observed.append(bool(best is not None and best[2].miss == 0))
            states.append(dict(idx=idx, obs=obs_f, roi=roi, quad=None if quad is None else quad.copy(),
                               heads=heads, label=label, axis=axis, dist=dist,
                               head=None if best is None else best[2],
                               head_miss=None if best is None else int(best[2].miss),
                               head_xy=None if best is None else best[2].pos_kf.pos.copy(),
                               jaw=None if best is None else getattr(best[2], 'jaw', None),
                               contact=cm))
        result = extract(labels, axes, self.config, observed=observed)
        result['states'] = states

        # occlusion / bridging statistics
        n = len(states)
        engaged_kf = sum(1 for st in states if st.get('head_miss') is not None and st['head_miss'] > 0)
        dots_missing = sum(1 for st in states if len(st['obs']['dots']) < 4)
        heads_missing = sum(1 for st in states if len(st['obs']['heads']) == 0)
        result['contact_stats'] = dict(self.contact_stats)
        result['occlusion_stats'] = dict(
            frames=n,
            dot_fallback_active=self.fallback_active,
            dot_fallback_frames=int(fallback_frames),
            engaged_kf_frames=int(engaged_kf),
            dots_below4_frames=int(dots_missing),
            no_head_detection_frames=int(heads_missing),
        )

        # fixed-distance diagnostics from the tracked valve quad
        sides, diags = [], []
        for st in states:
            q = st['quad']
            if q is None:
                continue
            sides.extend([float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)])
            diags.extend([float(np.linalg.norm(q[0] - q[2])), float(np.linalg.norm(q[1] - q[3]))])
        if sides:
            side_mean = float(np.mean(sides))
            diag_mean = float(np.mean(diags))
            ratios = []
            for st in states:
                q = st['quad']
                if q is None:
                    continue
                sd = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))
                dd = float(np.mean([np.linalg.norm(q[0] - q[2]), np.linalg.norm(q[1] - q[3])]))
                ratios.append(dd / max(1e-6, sd))
            result['quad_stats'] = dict(frames=len(ratios), side_mean_px=round(side_mean, 2),
                                        diag_mean_px=round(diag_mean, 2),
                                        diag_side_ratio_mean=round(float(np.mean(ratios)), 4),
                                        diag_side_ratio_std=round(float(np.std(ratios)), 4))
        else:
            result['quad_stats'] = dict(frames=0)

        # canonical distance for the pairs used by the diagonal rule:
        # (seq[0], seq[1]) and (seq[2], seq[3])  -> 1.414 when diagonal, 1.0 when adjacent
        pair_d = []
        seq0 = result['sequence']
        pairs = []
        if len(seq0) >= 2:
            pairs.append((seq0[0], seq0[1]))
        if len(seq0) >= 4:
            pairs.append((seq0[2], seq0[3]))
        for a, b in pairs:
            pair_d.append(dict(a=int(a), b=int(b),
                               canonical_dist=round(float(np.linalg.norm(CANONICAL[int(a)] - CANONICAL[int(b)])), 4),
                               diagonal=is_diagonal_pair(int(a), int(b))))
        result['pair_distances'] = pair_d
        return result

    def run(self, frames_iter, obs_iter, out_video=None, out_csv=None,
            out_json=None, fps=10):
        """Convenience wrapper for in-memory iteration."""
        frames = list(frames_iter)
        result = self.analyze(obs_iter)
        self.save(result, out_video=out_video, out_csv=out_csv, out_json=out_json,
                  frames_iter=iter(frames), fps=fps)
        return result

    def save(self, result, out_video=None, out_csv=None, out_json=None,
             frames_iter=None, fps=10):
        """Render an already-computed result. frames_iter must yield the same frames."""
        if out_video and frames_iter is not None:
            self._render(frames_iter, result['states'], result, out_video, fps)
        if out_csv:
            self._write_csv(result['states'], result, out_csv)
        if out_json:
            with open(out_json, 'w', encoding='utf-8') as f:
                json.dump(dict(sequence=result['sequence'], full_sequence=result['full_sequence'],
                               verdict=result['verdict'], runs=result['runs'],
                               pair_distances=result.get('pair_distances', []),
                               quad_stats=result.get('quad_stats', {}),
                               occlusion_stats=result.get('occlusion_stats', {}),
                               contact_stats=result.get('contact_stats', {})), f,
                          ensure_ascii=False, indent=2)

    # ---------------- rendering ----------------
    def _render(self, frames_iter, states, result, out_video, fps):
        import itertools
        it = iter(frames_iter)
        first = next(it, None)
        if first is None:
            return
        img_h, img_w = first.shape[:2]
        vw = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (img_w, img_h))
        runs = result['runs']
        seq = result['sequence']
        verdict = result['verdict']
        for idx, (frame, st) in enumerate(zip(itertools.chain([first], it), states)):
            img = frame.copy()
            quad = st['quad']
            roi = st.get('roi')
            if roi is not None:
                cv2.rectangle(img, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])),
                              (80, 160, 80), 1)
            if quad is not None:
                q = quad.astype(np.int32)
                cv2.polylines(img, [q], True, (180, 180, 180), 1, cv2.LINE_AA)
                for k in range(4):
                    color = COLORS[k % len(COLORS)]
                    cv2.circle(img, tuple(q[k]), 5, color, -1)
                    cv2.putText(img, str(k + 1), tuple(q[k] + np.array([6, -6])),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            # nuts, mapped to hole ids
            for nut in st['obs']['nuts']:
                box = [int(v) for v in nut['box']]
                cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 220, 220), 1)
                if quad is not None:
                    cp = canonical_position(nut['xy'], quad)
                    k = int(np.argmin(np.linalg.norm(CANONICAL - cp, axis=1)))
                    if np.linalg.norm(CANONICAL[k] - cp) < 0.5:
                        cv2.putText(img, f'N{k+1}', (box[0], box[1] - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 1, cv2.LINE_AA)
            # hands / wrench boxes
            for hb in st['obs']['hands']:
                b = [int(v) for v in hb['box']]
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (120, 120, 120), 1)
            for wb in st['obs']['wrenches']:
                b = [int(v) for v in wb['box']]
                cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (100, 100, 255), 1)
            # heads: per-frame observations (never shared tracker state), plus KF prediction
            for h in st['obs']['heads']:
                if h.get('quad') is not None:
                    q = np.asarray(h['quad']).astype(np.int32)
                    cv2.polylines(img, [q], True, (0, 160, 255), 2, cv2.LINE_AA)
                p = tuple(np.round(np.asarray(h['xy'])).astype(int))
                cv2.circle(img, p, 4, (0, 160, 255), -1)
            if st.get('head_miss') is not None and st['head_miss'] > 0:
                p = tuple(np.round(st['head_xy']).astype(int))
                cv2.circle(img, p, 5, (0, 120, 255), -1)
                cv2.putText(img, 'KF', (p[0] + 6, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 120, 255), 1, cv2.LINE_AA)
            # current engagement
            label = st['label']
            run = next((r for r in runs if r['start'] <= idx <= r['end']), None)
            if label is not None:
                cp = canonical_position(st['head_xy'], quad) if quad is not None else None
                text = f'nuts: N{label + 1}'
                if st['dist'] is not None:
                    text += f'  d={st["dist"]:.2f}'
                cm = st.get('contact')
                if cm is not None:
                    text += f'  contact={"Y" if cm.get("ok") else "N"} {cm.get("score", 0):.2f}'
                if run is not None:
                    partial = direction_stats(self._axes_for(states, idx), run['start'], idx,
                                              self.config.max_step_deg)
                    text += f'  run angle={partial["accum_deg"]:.0f}deg'
                    color = (0, 255, 0) if run['nut'] in seq else (0, 255, 255)
                else:
                    color = (0, 255, 255)
                cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                            cv2.LINE_AA)
            # panel
            full = result['full_sequence']
            pd = result.get('pair_distances', [])
            pd_txt = ', '.join(f'{p["a"]+1}-{p["b"]+1}:{p["canonical_dist"]:.2f}' for p in pd[:4])
            lines = [
                f'sequence: {[n + 1 for n in seq]}',
                f'pair dist: {pd_txt}' if pd_txt else 'pair dist: -',
                f'verdict: {"OK (diagonal)" if verdict["ok"] else "WRONG"} {verdict["reason"]}',
            ]
            for i, line in enumerate(lines):
                cv2.putText(img, line, (20, img_h - 60 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2, cv2.LINE_AA)
            if run is not None:
                cv2.putText(img, f'RUN N{run["nut"]+1} {run["direction"]} '
                                 f'{run["accum_deg"]:.0f}deg',
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                            cv2.LINE_AA)
            vw.write(img)
        vw.release()

    @staticmethod
    def _axes_for(states, idx):
        return [None if s['axis'] is None else s['axis'] for s in states[:idx + 1]]

    def _write_csv(self, states, result, path):
        run_of = {}
        for ri, r in enumerate(result['runs']):
            for t in range(r['start'], r['end'] + 1):
                run_of[t] = ri
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            wr = csv.writer(f)
            wr.writerow(['idx', 'label0', 'label_plus1', 'canon_dist', 'axis_deg',
                         'run_id', 'n_dots', 'n_heads', 'n_nuts', 'contact_ok',
                         'contact_score', 'contact_t', 'contact_ratio', 'contact_depth'])
            for st in states:
                c = st.get('contact') or {}
                wr.writerow([st['idx'],
                             '' if st['label'] is None else st['label'],
                             '' if st['label'] is None else st['label'] + 1,
                             '' if st['dist'] is None else round(st['dist'], 3),
                             '' if st['axis'] is None else round(np.degrees(st['axis']), 1),
                             run_of.get(st['idx'], ''),
                             len(st['obs']['dots']), len(st['heads']), len(st['obs']['nuts']),
                             c.get('ok', ''), c.get('score', ''), c.get('t', ''),
                             round(c.get('dcen', 0) / c.get('L', 1), 3) if c and c.get('L') else '',
                             c.get('depth', '')])
