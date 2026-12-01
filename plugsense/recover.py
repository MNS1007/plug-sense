"""What happens when a grasp goes wrong, as pure functions the run loop calls. No hardware here.

Rule: ACT does all the moving. These only detect, clear the arm (open the jaws, a short move
toward the start pose), reset ACT and hand back, or call the person. Every threshold comes from
recordings, and every detector is scored against the person's labels, not against itself.

Caliper       the gripper's settled position separates nothing / the cable / the plug body
              (the cable is thinner than the plug body, so the jaws close further on it).
SlipWatch     while carrying, the jaws closing further than at the grasp means the plug fell out.
in_port       a slip right after pressing: the plug may be stuck in the port at an angle, so the
              jaws must NOT open; the person takes over.
Ladder        where to retry from: here (short clear move) -> the start pose -> the person.
clear_pose    the short move: part of the way from here toward the start pose, jaws open.
Stage         pick / carry / insert from the grasp and the load, so every failure gets its stage.
InHand        shadow only: the wrist camera is fixed to the jaws, so a plug that has not moved in
              the hand looks the same in the jaw region the whole carry. Distance to the picture
              at the grasp; its threshold is set later from good carries.
camera_shift  how far the front camera moved since the reference frame (a bumped camera fails ACT silently).
hot_motors    servos above a temperature (long sessions).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data" / "v4"
CALIPER = ROOT / "caliper.json"
FRONT_REF = ROOT / "front_ref.jpg"
INSERTIONS = ROOT / "insertions.json"


# ---------------------------------------------------------------- caliper: nothing / cable / plug body

@dataclass
class Caliper:
    empty_below: float            # settled position at or below this: nothing between the jaws
    body_above: float | None      # above this: the plug body. Between the two: the cable. None: no cable class
    groups: dict | None = None    # the recorded ranges it came from, for the write-up

    def read(self, pos: float) -> str:
        if pos <= self.empty_below:
            return "missed"
        if self.body_above is not None and pos <= self.body_above:
            return "cable"
        return "body"

    def save(self, path: Path = CALIPER) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path = CALIPER) -> "Caliper | None":
        return cls(**json.loads(path.read_text())) if path.exists() else None


def calibrate_caliper(empty: list[float], cable: list[float], body: list[float], min_gap: float = 2.0) -> tuple[Caliper | None, str]:
    """Each boundary sits halfway across a real gap between labelled groups, or is not set at all.
    Empty vs held is required; the cable class is added only if cable and body closes are clearly apart."""
    if not empty or not (cable or body):
        return None, f"need labelled closes: {len(empty)} missed, {len(cable)} on the cable, {len(body)} on the plug body"
    held = cable + body
    if min(held) - max(empty) < min_gap:
        return None, (f"missed closes reach {max(empty):.1f}, held ones go down to {min(held):.1f}: under {min_gap} apart, "
                      "so the gripper position cannot tell a miss from a hold")
    empty_below = round((max(empty) + min(held)) / 2, 1)
    groups = {k: [round(min(v), 1), round(max(v), 1), len(v)] for k, v in (("missed", empty), ("cable", cable), ("body", body)) if v}
    if not cable or not body:
        return Caliper(empty_below, None, groups), "miss vs hold only (no cable or no body closes labelled)"
    if min(body) - max(cable) < min_gap:
        return Caliper(empty_below, None, groups), (f"cable closes reach {max(cable):.1f}, body closes go down to {min(body):.1f}: "
                                                    "too close, so the cable class is left to the wrist classifier")
    return Caliper(empty_below, round((max(cable) + min(body)) / 2, 1), groups), "miss, cable and body all apart"


# ---------------------------------------------------------------- slips while carrying

class SlipWatch:
    """Armed at a grasp the arm went on from, with the settled gripper position at that moment.
    Reports once when the measured position stays `drop` below it (or at/below the caliper's empty
    level, if calibrated) for `settle_s`: the jaws closed on the space where the plug was."""

    def __init__(self, grasp_pos: float, caliper: Caliper | None = None, drop: float = 3.0, settle_s: float = 0.2):
        level = grasp_pos - drop
        if caliper is not None:
            level = max(level, caliper.empty_below)
        self.level, self.settle_s = level, settle_s
        self.since: float | None = None
        self.fired = False

    def update(self, t: float, pos: float) -> bool:
        if self.fired:
            return False
        if pos > self.level:
            self.since = None
            return False
        self.since = t if self.since is None else self.since
        if t - self.since >= self.settle_s:
            self.fired = True
            return True
        return False


def in_port(last_press_t: float | None, t: float, window_s: float = 1.0) -> bool:
    """The arm pressed (load above the guard's press level) within the last window_s: the plug may be
    part way into the port, so opening would leave it stuck at an angle."""
    return last_press_t is not None and t - last_press_t <= window_s


# ---------------------------------------------------------------- the retry ladder

class Ladder:
    """here (short clear move, ACT again) up to `here` times, then the start pose up to `home` times,
    then the person. Counts are per attempt."""

    def __init__(self, here: int = 2, home: int = 2):
        self.left = {"here": here, "home": home}
        self.used: list[str] = []

    def next(self) -> str:
        for rung in ("here", "home"):
            if self.left[rung] > 0:
                self.left[rung] -= 1
                self.used.append(rung)
                return rung
        self.used.append("person")
        return "person"


def clear_pose(current: dict, start: dict, frac: float = 0.3) -> dict:
    """Part of the way from here toward the start pose (raised over the pickup area), jaws as at the
    start (open). Joint space, so no kinematics and no guessing which way is up: the start pose is up."""
    out = {k: current[k] + frac * (start[k] - current[k]) for k in current if k in start}
    if "gripper.pos" in start:
        out["gripper.pos"] = start["gripper.pos"]
    return out


# ---------------------------------------------------------------- stage of the attempt

class Stage:
    """pick until a grasp the arm goes on from, carry after it, insert once it presses. A retry starts
    again at pick. The stage at the end of a failed attempt is where it failed."""

    def __init__(self):
        self.now = "pick"

    def grasped(self) -> None:
        self.now = "carry"

    def pressed(self) -> None:
        if self.now == "carry":
            self.now = "insert"

    def retry(self) -> None:
        self.now = "pick"


# ---------------------------------------------------------------- in-hand change (shadow)

def tiny(rgb: np.ndarray, crop=None, size: int = 32) -> np.ndarray:
    """A small grey picture of the jaw region, flattened and normalised: the fallback embedding when
    there is no trained classifier."""
    import cv2
    if crop:
        x0, y0, x1, y1 = crop
        rgb = rgb[y0:y1, x0:x1]
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
    return float(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


class InHand:
    def __init__(self, embed, ref_rgb: np.ndarray):
        self.embed = embed
        self.ref = embed(ref_rgb)

    def distance(self, rgb: np.ndarray) -> float:
        return cosine_distance(self.ref, self.embed(rgb))


def inhand_threshold(good_carry_distances: list[float], quantile: float = 0.95) -> float | None:
    """From carries that ended lit with no slip: the distance most good carries stay under."""
    return round(float(np.quantile(good_carry_distances, quantile)), 4) if len(good_carry_distances) >= 10 else None


# ---------------------------------------------------------------- setup checks

def camera_shift(ref_bgr: np.ndarray, now_bgr: np.ndarray, scale: float = 0.25) -> float:
    """Pixels (full resolution) the front picture moved against the reference, by phase correlation
    on small grey copies. Both taken with the arm at the start pose, so only the plug differs."""
    import cv2
    def small(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return np.float32(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    a, b = small(ref_bgr), small(now_bgr)
    if a.shape != b.shape:
        return float("inf")
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    return float(np.hypot(dx, dy) / scale)


def hot_motors(temps: dict, limit_c: float = 55.0) -> dict:
    return {m: v for m, v in temps.items() if v is not None and v > limit_c}


def count_insertion(path: Path = INSERTIONS) -> int:
    """Lit insertions so far on this plug and port (wear changes friction over hundreds of them)."""
    n = (json.loads(path.read_text())["lit"] if path.exists() else 0) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lit": n}))
    return n
