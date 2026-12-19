# -*- coding: utf-8 -*-
"""Thin wrappers around the detect and OBB YOLO models."""
import numpy as np

from geometry import angle_of_long_edge


def resolve_device(device):
    """'auto' -> CUDA:0 when available, otherwise CPU."""
    if device is None or (isinstance(device, str) and device.lower() == 'auto'):
        try:
            import torch
            return 0 if torch.cuda.is_available() else 'cpu'
        except Exception:
            return 'cpu'
    if isinstance(device, str) and device.isdigit():
        return int(device)
    return device


class ModelBundle:
    def __init__(self, detect_weights, obb_weights, device='auto', imgsz=1280,
                 det_conf=0.25, obb_conf=0.15, det_tta=False,
                 roi_crop=False, roi_margin=0.35, roi_min_frac=0.03, roi_max_frac=0.85,
                 refine_weights=None, valve_weights=None, pose_weights=None, pose_conf=0.25,
                 crop_kpt_weights=None):
        from ultralytics import YOLO
        self.det = YOLO(detect_weights)
        self.obb = YOLO(obb_weights)
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self.det_conf = det_conf
        self.obb_conf = obb_conf
        self.det_tta = det_tta
        self.roi_crop = roi_crop
        self.roi_margin = roi_margin
        self.roi_min_frac = roi_min_frac
        self.roi_max_frac = roi_max_frac
        self.refine = YOLO(refine_weights) if refine_weights else None
        self.valve = YOLO(valve_weights) if valve_weights else None
        self.pose = YOLO(pose_weights) if pose_weights else None
        self.pose_conf = pose_conf
        self.crop_kpt = None
        if crop_kpt_weights:
            from crop_kpt import load_model as _load_crop_kpt
            self.crop_kpt = _load_crop_kpt(crop_kpt_weights, device=self.device)
        self.valve_names = self.valve.names if self.valve is not None else {}
        self.det_names = self.det.names
        self.obb_names = self.obb.names
        # name -> id lookup
        self.det_id = {v: k for k, v in self.det_names.items()}
        self.obb_id = {v: k for k, v in self.obb_names.items()}

    def _predict(self, model, frame, conf, augment=False):
        r = model.predict(frame, imgsz=self.imgsz, conf=conf, device=self.device,
                          verbose=False, max_det=60, augment=augment)[0]
        return r

    def detect(self, frame):
        """Return observations for the geometric/temporal layer."""
        r = self._predict(self.det, frame, self.det_conf, augment=self.det_tta)
        obs = dict(nuts=[], wrenches=[], hands=[], dots=[], heads=[], valves=[], jaws=[],
                   frame_size=(frame.shape[1], frame.shape[0]))
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            for box, c, cf in zip(xyxy, cls, conf):
                name = self.det_names.get(int(c), str(c))
                item = dict(box=[float(v) for v in box], conf=float(cf),
                            xy=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
                if name == 'nut':
                    obs['nuts'].append(item)
                elif name == 'wrench':
                    obs['wrenches'].append(item)
                elif name == 'hand':
                    obs['hands'].append(item)

        r2 = self._predict(self.obb, frame, self.obb_conf)
        if getattr(r2, 'obb', None) is not None and len(r2.obb):
            self._collect_obb(r2, obs, 0.0, 0.0)

        if self.pose is not None:
            rp = self._predict(self.pose, frame, self.pose_conf)
            self._collect_pose(rp, obs, 0.0, 0.0)

        if self.crop_kpt is not None and obs['heads']:
            from crop_kpt import predict_jaws
            boxes = []
            for h in obs['heads']:
                q = h['quad']
                boxes.append([float(q[:, 0].min()), float(q[:, 1].min()),
                              float(q[:, 0].max()), float(q[:, 1].max())])
            jaws = predict_jaws(self.crop_kpt, frame, boxes, device=self.device)
            for j, b in zip(jaws, boxes):
                j['box'] = b
                obs['jaws'].append(j)

        if self.valve is not None:
            rv = self._predict(self.valve, frame, self.det_conf)
            if rv.boxes is not None and len(rv.boxes):
                for box, c, cf in zip(rv.boxes.xyxy.cpu().numpy(),
                                      rv.boxes.cls.cpu().numpy().astype(int),
                                      rv.boxes.conf.cpu().numpy()):
                    obs['valves'].append(dict(box=[float(v) for v in box], conf=float(cf),
                                              name=self.valve_names.get(int(c), str(c))))

        if self.roi_crop:
            roi = self._roi_from_obs(obs, frame.shape[1], frame.shape[0])
            if roi is not None:
                x1, y1, x2, y2 = [int(v) for v in roi]
                if max(1, x2 - x1) >= 64 and max(1, y2 - y1) >= 64:
                    crop = frame[y1:y2, x1:x2]
                    refine_model = self.refine or self.obb
                    rc = self._predict(refine_model, crop, self.obb_conf)
                    crop_obs = dict(dots=[], heads=[])
                    if getattr(rc, 'obb', None) is not None and len(rc.obb):
                        self._collect_obb(rc, crop_obs, float(x1), float(y1))
                    if len(crop_obs['dots']) >= len(obs['dots']) or len(crop_obs['heads']) >= len(obs['heads']):
                        if crop_obs['dots']:
                            obs['dots'] = crop_obs['dots']
                        if crop_obs['heads']:
                            obs['heads'] = crop_obs['heads']
                    obs['roi'] = [float(x1), float(y1), float(x2), float(y2)]
        return obs

    def _collect_pose(self, r, obs, ox, oy):
        if getattr(r, 'keypoints', None) is None or len(r.keypoints) == 0:
            return
        kxy = r.keypoints.xy.cpu().numpy().astype(np.float64)
        kcf = r.keypoints.conf.cpu().numpy() if getattr(r.keypoints, 'conf', None) is not None else None
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else None
        bcf = r.boxes.conf.cpu().numpy() if r.boxes is not None else None
        n = len(kxy)
        for i in range(n):
            kp = kxy[i].copy()
            kp[:, 0] += ox; kp[:, 1] += oy
            box = boxes[i].copy() if boxes is not None else None
            if box is not None:
                box[[0, 2]] += ox; box[[1, 3]] += oy
            obs['jaws'].append(dict(
                tip1=kp[0], tip2=kp[1], center=kp[2],
                kconf=kcf[i] if kcf is not None else np.ones(3),
                box=[float(v) for v in box] if box is not None else None,
                conf=float(bcf[i]) if bcf is not None else 1.0))

    def _collect_obb(self, r, obs, ox, oy):
        quads = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64)  # (N,4,2)
        quads[:, :, 0] += ox
        quads[:, :, 1] += oy
        cls = r.obb.cls.cpu().numpy().astype(int)
        conf = r.obb.conf.cpu().numpy()
        for quad, c, cf in zip(quads, cls, conf):
            name = self.obb_names.get(int(c), str(c))
            center = (float(quad[:, 0].mean()), float(quad[:, 1].mean()))
            if name == 'valve_dot':
                obs['dots'].append(dict(xy=center, conf=float(cf), quad=quad))
            elif name == 'wrench_head':
                obs['heads'].append(dict(xy=center, quad=quad.astype(np.float64),
                                         angle=angle_of_long_edge(quad),
                                         conf=float(cf)))

    def _roi_from_obs(self, obs, width, height):
        from tracking import DotTracker
        dets = None
        if len(obs['nuts']) >= 4:
            dets = obs['nuts']
        elif len(obs['dots']) >= 4:
            dets = obs['dots']
        if not dets:
            return None
        chosen = DotTracker._select_quad(dets, (width, height))
        pts = np.array([d['xy'] for d in chosen], dtype=np.float64)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad = self.roi_margin * max(x2 - x1, y2 - y1)
        x1 = max(0.0, x1 - pad); y1 = max(0.0, y1 - pad)
        x2 = min(float(width - 1), x2 + pad); y2 = min(float(height - 1), y2 + pad)
        frac = max(1.0, (x2 - x1) * (y2 - y1)) / float(width * height)
        if frac < self.roi_min_frac or frac > self.roi_max_frac:
            return None
        return [x1, y1, x2, y2]
