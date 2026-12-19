# -*- coding: utf-8 -*-
"""Crop-based jaw keypoint regressor (3 points) shared by training and inference."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

IMG_SIZE = 192


def _torch_device(device):
    if isinstance(device, int):
        return f'cuda:{device}'
    return device
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_model(pretrained=False):
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, 6)
    return m


def crop_params_from_box(box, margin=0.25):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    side = max(side, 8.0)
    return cx, cy, side


def make_crop(img, cx, cy, side, size=IMG_SIZE):
    A = np.array([[size / side, 0, size / 2 - cx * size / side],
                  [0, size / side, size / 2 - cy * size / side]], dtype=np.float32)
    crop = cv2.warpAffine(img, A, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return crop, A


def kp_to_crop(kp, cx, cy, side, size=IMG_SIZE):
    kp = np.asarray(kp, dtype=np.float64)
    out = kp.copy()
    out[:, 0] = (kp[:, 0] - (cx - side / 2)) * size / side
    out[:, 1] = (kp[:, 1] - (cy - side / 2)) * size / side
    return out


def to_tensor(crop):
    x = crop[:, :, ::-1].astype(np.float32) / 255.0  # BGR -> RGB
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


@torch.no_grad()
def predict_jaws(model, frame, head_boxes, device='cpu', size=IMG_SIZE):
    """head_boxes: list [x1,y1,x2,y2] (pixels). Returns jaw dicts in image pixels."""
    if not head_boxes:
        return []
    crops, params = [], []
    for box in head_boxes:
        cx, cy, side = crop_params_from_box(box)
        crop, _ = make_crop(frame, cx, cy, side, size)
        crops.append(to_tensor(crop))
        params.append((cx, cy, side))
    batch = torch.stack(crops).to(_torch_device(device))
    pred = model(batch).cpu().numpy().reshape(-1, 3, 2) * size
    jaws = []
    for kp, (cx, cy, side) in zip(pred, params):
        out = kp.copy()
        out[:, 0] = out[:, 0] * side / size + (cx - side / 2)
        out[:, 1] = out[:, 1] * side / size + (cy - side / 2)
        jaws.append(dict(tip1=out[0], tip2=out[1], center=out[2],
                         kconf=np.ones(3), source='crop_kpt'))
    return jaws


def load_model(weights, device='cpu'):
    device = _torch_device(device)
    ckpt = torch.load(weights, map_location=device)
    model = build_model(pretrained=False)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
