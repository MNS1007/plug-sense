"""Find the power bank in the front camera picture by its outline. No markers.

A picture of the empty work area (arm at the start pose, nothing in the area) is saved once.
On every attempt the bank, together with whatever it rests on, is the largest region where the
picture now differs from that one. Its pose is the centre and angle of the smallest rotated
rectangle around that region, in pixels and degrees of the front picture.

The angle is the direction of the long side, folded into [-90, 90), so it is only meaningful
compared with the bank's earlier angle (see wrap).

Setup files (background.jpg, setup.json) live in data/loop/.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data" / "loop"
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


# ---------------------------------------------------------------- setup and display box (camera, no arm)

def place_box(box_offset, pose: Pose, shape) -> tuple[int, int, int, int]:
    """The display box moved with the bank's centre, kept inside the picture."""
    h, w = shape[:2]
    dx0, dy0, dx1, dy1 = box_offset
    x0, x1 = int(np.clip(pose.x + dx0, 0, w - 2)), int(np.clip(pose.x + dx1, 1, w - 1))
    y0, y1 = int(np.clip(pose.y + dy0, 0, h - 2)), int(np.clip(pose.y + dy1, 1, h - 1))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def pick_box(frame, title: str):
    """Drag a box around the power bank's display, then press Enter."""
    print(f"{title}: drag a box around the display, then press Enter (c cancels).")
    x, y, w, h = cv2.selectROI(title, frame, showCrosshair=False)
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return None if w == 0 or h == 0 else (x, y, x + w, y + h)


def load_setup():
    meta = ROOT / "setup.json"
    if not meta.exists():
        raise SystemExit("Run `python -m plugsense.loop setup` first.")
    d = json.loads(meta.read_text())
    return cv2.imread(str(ROOT / "background.jpg")), tuple(d["area"])


def grab(cam, n: int) -> list:
    frames = []
    for _ in range(n):
        f = cam.fresh(timeout=2.0)
        if f is not None:
            frames.append(f)
    return frames


def save_background(a):
    """The empty work area, once, with the arm at the start pose. Called by `plugsense.loop setup`."""
    from plugsense.cameras import Camera
    cam = Camera(a.front, 1280, 720, name="front")
    try:
        input("Arm at the start pose, NOTHING in the work area (bank and props off the plate). Press Enter.")
        frames = grab(cam, 15)
        bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
        area = pick_box(bg, "work area")
        if area is None:
            print("No area chosen; nothing saved.")
            return
        ROOT.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ROOT / "background.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 97])
        (ROOT / "setup.json").write_text(json.dumps({"area": area, "front": a.front}))
        print(f"saved {ROOT / 'background.jpg'} and the work area {area}")
    finally:
        cam.close()


def check_locate(a):
    """The bank sits still: its measured pose should barely jitter, and the outline should wrap it.
    Called by `plugsense.loop locate`."""
    from plugsense.cameras import Camera
    bg, area = load_setup()
    cam = Camera(a.front, 1280, 720, name="front")
    try:
        input("Put the bank in the work area, arm at the start pose. Press Enter.")
        frames = grab(cam, a.frames)
        pose, spread = steady(frames, bg, area)
        print("pose:", pose.as_dict() if pose else None)
        print("spread:", spread)
        if pose:
            f = frames[-1].copy()
            box = cv2.boxPoints(((pose.x, pose.y), (pose.length, pose.width), pose.angle)).astype(int)
            cv2.drawContours(f, [box], 0, (0, 255, 0), 2)
            cv2.rectangle(f, area[:2], area[2:], (255, 0, 0), 1)
            out = ROOT / "locate_check.jpg"
            cv2.imwrite(str(out), f)
            print(f"outline drawn on {out}")
            ok = spread["x_std_px"] < 1.5 and spread["y_std_px"] < 1.5 and spread["angle_std_deg"] < 0.5
            print("steady:", "PASS" if ok else "FAIL: average more frames (--frames) or tighten the work area")
    finally:
        cam.close()
