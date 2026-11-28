"""Find the power bank in the front camera picture by its outline. No markers.

A picture of the empty work area (arm at the start pose, nothing in the area) is saved once.
On every visit the bank, together with whatever it rests on, is the largest region where the
picture now differs from that one. Its pose is the centre and angle of the smallest rotated
rectangle around that region, in pixels and degrees of the front picture.

The angle is the direction of the long side, folded into [-90, 90), so it is only meaningful
compared with the same vehicle's earlier angle (see wrap).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

THRESH = 35      # colour difference (0-255, busiest channel) that counts as changed
MIN_PX = 1500    # smaller changed regions are noise or shadows


@dataclass
class Pose:
    x: float
    y: float
    angle: float
    length: float
    width: float
    area: float

    def as_dict(self) -> dict:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}


def wrap(angle: float) -> float:
    """Fold an angle difference into [-90, 90): a rectangle looks the same turned by 180 degrees."""
    return (angle + 90.0) % 180.0 - 90.0


def find(frame: np.ndarray, background: np.ndarray, area=None, thresh: int = THRESH, min_px: int = MIN_PX) -> Pose | None:
    """area = (x0, y0, x1, y1): only look inside this box (keeps the arm and the edge of the desk out)."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = area or (0, 0, w, h)
    a = cv2.GaussianBlur(frame[y0:y1, x0:x1], (5, 5), 0).astype(np.int16)
    b = cv2.GaussianBlur(background[y0:y1, x0:x1], (5, 5), 0).astype(np.int16)
    mask = (np.abs(a - b).max(axis=2) >= thresh).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    px = float(cv2.contourArea(c))
    if px < min_px:
        return None
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    if rw < rh:
        rw, rh, ang = rh, rw, ang + 90.0
    return Pose(cx + x0, cy + y0, wrap(ang), rw, rh, px)


def steady(frames: list, background: np.ndarray, area=None, **kw) -> tuple[Pose | None, dict]:
    """Median pose over several frames, and how much it moved between them (the G1 jitter check)."""
    poses = [p for p in (find(f, background, area, **kw) for f in frames) if p is not None]
    if not poses:
        return None, {"found": 0, "frames": len(frames)}
    x, y = np.array([p.x for p in poses]), np.array([p.y for p in poses])
    ref = poses[0].angle
    ang = np.array([ref + wrap(p.angle - ref) for p in poses])
    mid = Pose(float(np.median(x)), float(np.median(y)), wrap(float(np.median(ang))),
               float(np.median([p.length for p in poses])), float(np.median([p.width for p in poses])),
               float(np.median([p.area for p in poses])))
    spread = {"found": len(poses), "frames": len(frames), "x_std_px": round(float(x.std()), 2),
              "y_std_px": round(float(y.std()), 2), "angle_std_deg": round(float(ang.std()), 2)}
    return mid, spread
