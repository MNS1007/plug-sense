"""A safety envelope around a learned policy: it limits how hard and how long the arm presses.

  python -m plugsense.guard calibrate      # thresholds from every logged push, written to data/guard.json
  python -m plugsense.guard calibrate data/v4/record/plug_pick   # from demos recorded by plugsense.record instead
  python -m plugsense.guard check          # replay the logged pushes through the guard and report
  python -m plugsense.guard headroom data/loop/round0   # how close ACT's own attempts came to each limit

The policy decides how to move. The guard never steers. It only decides when to stop
pressing, so a misaligned push cannot keep forcing the plug into the port. Peak load
alone cannot tell a latch from a jam: in the logged pushes, ones that lit the display and
ones that stayed dark reached the same loads on every joint (see `check`). So the guard
limits pressing in three ways:

  ceiling  any joint above the highest load seen in the logged pushes (none damaged the port),
           plus a margin: stop at once
  side     shoulder-pan load above what latched pushes ever needed: the plug is being forced
           sideways, as when the port is twisted away from it: stop at once
  press    pressing (summed load above `press`) without moving (`stall` counts over 0.4 s)
           for longer than `press_s`: stop and check, since a latch happens at the click, not
           by pressing longer

On a stop, the caller relaxes the arm (holds where it is, so the push force goes away),
looks at the display, and backs off if it is still dark.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"
CONFIG = ROOT / "guard.json"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]   # wrist twist left out
PAN = 0


@dataclass
class Limits:
    ceiling: list = field(default_factory=lambda: [185.0, 581.0, 414.0, 352.0])   # per joint, |load|; from `calibrate` on 49 pushes
    side: float = 176.0
    press: float = 379.0        # summed |load| of the four joints that counts as pressing
    stall: float = 6.0          # counts: less motion than this over the window is "not moving"
    window_s: float = 0.4
    press_s: float = 1.5

    def save(self, path: Path = CONFIG) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path = CONFIG) -> "Limits":
        return cls(**json.loads(path.read_text())) if path.exists() else cls()


class Guard:
    """Feed it every control tick. update() returns None, or the reason to stop pressing."""

    def __init__(self, limits: Limits | None = None, armed: bool = True):
        """armed=False: only the ceiling applies. Picking a loose plug off the table means pressing
        down and standing still under load, which is normal there, so the side and press rules are
        armed only once the plug is held (see plugsense.loop)."""
        self.lim = limits or Limits()
        self.armed = armed
        self.reset()

    def reset(self) -> None:
        self.hist: deque = deque()
        self.press_since: float | None = None
        self.stall_start: float | None = None

    def update(self, t: float, pos, load) -> str | None:
        pos = np.asarray(pos, float)[:4]
        load = np.abs(np.asarray(load, float)[:4])
        if np.any(load > np.asarray(self.lim.ceiling)):
            return "ceiling"
        if not self.armed:
            return None
        if load[PAN] > self.lim.side:
            return "side"
        self.hist.append((t, pos))
        # Keep one sample from before the window, so a gap in the ticks (the policy thinking for
        # 0.45 s while the arm holds its last command) is measured across, not forgotten.
        while len(self.hist) > 2 and t - self.hist[1][0] >= self.lim.window_s:
            self.hist.popleft()
        span = np.ptp(np.array([p for _, p in self.hist]), axis=0).max() if len(self.hist) > 1 else np.inf
        full = t - self.hist[0][0] >= 0.9 * self.lim.window_s
        pressing = load.sum() > self.lim.press and full and span < self.lim.stall
        if not pressing:
            self.press_since = None
            return None
        if self.press_since is None:
            self.press_since = t
            self.stall_start = self.hist[0][0]  # the arm was already still from the start of the window
        return "press" if t - self.press_since > self.lim.press_s else None


# ---------------------------------------------------------------- offline, from logged pushes

def logged_pushes(root: Path = ROOT) -> list[dict]:
    """Every push saved by gate.py / retry.py with servo signals: its label, times, poses and loads."""
    out = []
    for m in sorted(glob.glob(str(root / "pushes" / "*" / "*" / "meta.json")) + glob.glob(str(root / "retry" / "*" / "*" / "meta.json"))):
        meta = json.loads(Path(m).read_text())
        sig = Path(m).with_name("signals.csv")
        if not sig.exists():
            continue
        rows = list(csv.DictReader(open(sig)))
        if not rows:
            continue
        if meta.get("lit") is not None:
            label = "lit" if meta["lit"] else "dark"
        else:
            label = {"seated": "seated", "jammed": "jammed", "overrun": "overrun"}.get(meta.get("outcome") or meta.get("label"), "other")
        out.append({"path": str(sig.parent), "label": label,
                    "t": np.array([float(r["t"]) for r in rows]),
                    "pos": np.array([[float(r[f"pos_{j}"]) for j in JOINTS] for r in rows]),
                    "load": np.array([[float(r[f"load_{j}"]) for j in JOINTS] for r in rows])})
    return out


def calibrate(pushes: list[dict], margin: float = 1.1) -> Limits:
    """Ceiling: highest load in any logged push, plus a margin. Side: highest pan load in a push that
    lit the display (or seated, by depth), plus a margin. Press: 60% of the median summed peak of those."""
    good = [p for p in pushes if p["label"] in ("lit", "seated")] or pushes
    ceiling = (np.max([np.abs(p["load"]).max(0) for p in pushes], axis=0) * margin).round().tolist()
    side = float(round(max(np.abs(p["load"][:, PAN]).max() for p in good) * margin))
    press = float(round(0.6 * np.median([np.abs(p["load"]).sum(1).max() for p in good])))
    return Limits(ceiling=ceiling, side=side, press=press)


def replay(push: dict, lim: Limits) -> dict:
    """Run one logged push through the guard. Reports when it would have stopped and the pressing it saved."""
    g = Guard(lim)
    total = np.abs(push["load"]).sum(1)
    dt = np.diff(push["t"], prepend=push["t"][0])
    for i, (t, p, l) in enumerate(zip(push["t"], push["pos"], push["load"])):
        why = g.update(t, p, l)
        if why:
            pressed_after = float((total[i:] * dt[i:])[total[i:] > lim.press].sum())
            return {"stop": why, "at_s": round(float(t - push["t"][0]), 2), "load_time_saved": round(pressed_after, 1)}
    return {"stop": None, "at_s": None, "load_time_saved": 0.0}


def check(pushes: list[dict], lim: Limits) -> dict:
    by = {}
    for p in pushes:
        r = replay(p, lim)
        b = by.setdefault(p["label"], {"pushes": 0, "stopped": 0, "reasons": {}, "load_time_saved": 0.0, "peak_sum_median": []})
        b["pushes"] += 1
        b["peak_sum_median"].append(float(np.abs(p["load"]).sum(1).max()))
        if r["stop"]:
            b["stopped"] += 1
            b["reasons"][r["stop"]] = b["reasons"].get(r["stop"], 0) + 1
            b["load_time_saved"] += r["load_time_saved"]
    for b in by.values():
        b["peak_sum_median"] = round(float(np.median(b["peak_sum_median"])))
        b["load_time_saved"] = round(b["load_time_saved"], 1)
    return by


def rollout_attempts(folder: Path) -> list[dict]:
    """ACT's attempts saved by `plugsense.loop run`, in the same form as logged_pushes. Only the ticks
    where ACT had the arm (not holds, back-offs or the person's corrections)."""
    out = []
    for m in sorted(Path(folder).glob("ep*/meta.json")):
        meta = json.loads(m.read_text())
        sig = m.with_name("signals.csv")
        if meta.get("part") != "policy" or not sig.exists():
            continue
        rows = [r for r in csv.DictReader(open(sig)) if r.get("cmd", "policy") == "policy"]
        if not rows:
            continue
        out.append({"path": str(m.parent), "episode": meta["episode_index"], "label": "lit" if meta["lit"] else "dark",
                    "guard": meta.get("guard"),
                    "t": np.array([float(r["t"]) for r in rows]),
                    "pos": np.array([[float(r[f"pos_{j}"]) for j in JOINTS] for r in rows]),
                    "load": np.array([[float(r[f"load_{j}"]) for j in JOINTS] for r in rows])})
    return out


def recorded_demos(folder: Path) -> list[dict]:
    """Demos saved by `plugsense.record`, in the same form as logged_pushes. A whole demo (pick, line up,
    plug in) is one push: its highest loads are what a person needed, so they set the limits."""
    out = []
    for m in sorted(Path(folder).glob("ep*/meta.json")):
        meta = json.loads(m.read_text())
        sig = m.with_name("signals.csv")
        if not sig.exists():
            continue
        rows = list(csv.DictReader(open(sig)))
        if not rows:
            continue
        out.append({"path": str(m.parent), "episode": meta["episode"],
                    "label": {True: "lit", False: "dark"}.get(meta.get("lit"), "other"),
                    "t": np.array([float(r["t"]) for r in rows]),
                    "pos": np.array([[float(r[f"pos_{j}"]) for j in JOINTS] for r in rows]),
                    "load": np.array([[float(r[f"load_{j}"]) for j in JOINTS] for r in rows])})
    return out


def headroom(push: dict, lim: Limits) -> dict:
    """How close one attempt came to each limit: peak load as a share of the ceiling (per joint) and of
    the side limit, and the longest stretch of pressing without moving, in seconds. Above 1.0 (or above
    press_s) means the guard would have stopped it there."""
    open_lim = Limits(ceiling=[np.inf] * 4, side=np.inf, press=lim.press, stall=lim.stall, window_s=lim.window_s, press_s=np.inf)
    g = Guard(open_lim)
    longest = 0.0
    for t, p, l in zip(push["t"], push["pos"], push["load"]):
        g.update(t, p, l)
        if g.press_since is not None:
            longest = max(longest, float(t - g.press_since))
    peak = np.abs(push["load"]).max(0)
    return {"ceiling_share": [round(float(x), 2) for x in peak / np.asarray(lim.ceiling)],
            "side_share": round(float(peak[PAN] / lim.side), 2),
            "longest_press_s": round(longest, 2)}


def suggest(attempts: list[dict], lim: Limits, margin: float = 1.1) -> dict:
    """Limits loosened only as far as attempts that LIT the display needed: stopping those would have
    been wrong. Dark attempts never loosen anything. Nothing is tightened here."""
    lit = [p for p in attempts if p["label"] == "lit"]
    if not lit:
        return asdict(lim)
    peak = np.max([np.abs(p["load"]).max(0) for p in lit], axis=0) * margin
    press_s = max(headroom(p, lim)["longest_press_s"] for p in lit) * margin
    return {**asdict(lim),
            "ceiling": [float(round(max(c, x))) for c, x in zip(lim.ceiling, peak)],
            "side": float(round(max(lim.side, peak[PAN]))),
            "press_s": round(max(lim.press_s, press_s), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "check", "headroom"])
    ap.add_argument("rounds", nargs="*", help="headroom: data/loop/round<N> folders; calibrate: data/v4/record/<name> folders")
    a = ap.parse_args()
    if a.cmd == "headroom":
        lim = Limits.load()
        attempts = [p for r in a.rounds for p in rollout_attempts(Path(r))]
        print(f"{len(attempts)} ACT attempts, limits from {CONFIG if CONFIG.exists() else 'defaults'}")
        print(f"{'ep':>4} {'guard':>6} {'display':>7}  ceiling share (pan lift elbow wrist)  side  longest press s (limit {lim.press_s})")
        for p in attempts:
            h = headroom(p, lim)
            flag = " <- over" if max(h["ceiling_share"]) > 1 or h["side_share"] > 1 or h["longest_press_s"] > lim.press_s else ""
            print(f"{p['episode']:>4} {p['guard'] or '':>6} {p['label']:>7}  {h['ceiling_share']}  {h['side_share']:>4}  {h['longest_press_s']}{flag}")
        s = suggest(attempts, lim)
        if s != asdict(lim):
            print("\nLit attempts needed more room than the limits allow. To loosen only that far, save this as data/guard.json:")
            print(json.dumps(s, indent=1))
        else:
            print("\nNo lit attempt went over a limit: keep data/guard.json as it is.")
        return
    pushes = [p for r in a.rounds for p in recorded_demos(Path(r))] if a.cmd == "calibrate" and a.rounds else logged_pushes()
    if a.cmd == "calibrate":
        lim = calibrate(pushes)
        lim.save()
        print(f"{len(pushes)} {'recorded demos' if a.rounds else 'logged pushes'} -> {CONFIG}\n{json.dumps(asdict(lim), indent=1)}")
    else:
        lim = Limits.load()
        print(f"{len(pushes)} logged pushes, limits from {CONFIG if CONFIG.exists() else 'defaults'}")
        print(json.dumps(check(pushes, lim), indent=1))


if __name__ == "__main__":
    main()
