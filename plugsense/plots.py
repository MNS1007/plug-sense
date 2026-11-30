"""Figures for the write-up, from what `plugsense.loop run` saved. No hardware.

  python -m plugsense.loop plot data/loop/round0 data/loop/round1          # rounds.png
  python -m plugsense.loop plot data/loop/round0 --episode 4               # also ep004.png: one attempt over time

rounds.png   ACT alone (no takeover) per round, held-out and trained positions, with Wilson 95% intervals.
epNNN.png    one attempt: summed servo load over time, the pressing level, what had the arm
             (ACT, hold, back-off), each guard stop and why, and when the display lit.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STATE_FILL = {"hold": "#efefef", "backoff": "#cce3fd"}   # recessive fills behind the line
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_rounds(rounds: list[Path], out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plugsense.loop import load_episodes, summarize

    rows = [(Path(r).name, summarize(load_episodes(Path(r)))) for r in rounds]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for dx, key, color, name in ((-0.08, "held_out", BLUE, "held-out positions"), (0.08, "trained", ORANGE, "trained positions")):
        k = np.array([s[key]["act_alone"] for _, s in rows])
        n = np.array([s[key]["attempts"] for _, s in rows])
        rate = np.where(n > 0, k / np.maximum(n, 1), np.nan)
        lo = np.array([s[key]["act_alone_wilson95"][0] for _, s in rows])
        hi = np.array([s[key]["act_alone_wilson95"][1] for _, s in rows])
        ax.errorbar(x + dx, rate, yerr=[rate - lo, hi - rate], fmt="o", color=color, ms=7, lw=2, capsize=0, label=name)
        for xi, r, ki, ni in zip(x + dx, rate, k, n):
            if ni:
                ax.annotate(f"{ki}/{ni}", (xi, r), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [name for name, _ in rows])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("ACT alone, share of attempts", color=TEXT, fontsize=9)
    ax.set_title("Plugged in without a takeover (Wilson 95% intervals)", color=TEXT, fontsize=10, loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    _style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _spans(t, cmds):
    """Runs of the same command: (start, end, command)."""
    out, start = [], 0
    for i in range(1, len(cmds) + 1):
        if i == len(cmds) or cmds[i] != cmds[start]:
            out.append((t[start], t[min(i, len(t) - 1)], cmds[start]))
            start = i
    return out


def plot_attempt(folder: Path, episode: int, out: Path, press: float | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plugsense.guard import Limits

    side = Path(folder) / f"ep{episode:03d}"
    meta = json.loads((side / "meta.json").read_text())
    rows = list(csv.DictReader(open(side / "signals.csv")))
    t0 = float(rows[0]["t"])
    t = np.array([float(r["t"]) - t0 for r in rows])
    load = np.array([sum(abs(float(r[f"load_{j}"])) for j in JOINTS) for r in rows])
    cmds = [r.get("cmd") or "policy" for r in rows]
    press = press if press is not None else Limits.load().press

    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    for a, b, c in _spans(t, cmds):
        if c in STATE_FILL:
            ax.axvspan(a, b, color=STATE_FILL[c], lw=0)
            ax.text((a + b) / 2, 0.98, c, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=MUTED)
    ax.plot(t, load, color=BLUE, lw=2)
    ax.axhline(press, color=MUTED, lw=1, ls="--")
    ax.text(t[-1], press, " pressing", va="center", fontsize=7, color=MUTED)
    for s in meta.get("stops", []):
        ts = s["t"]   # the supervisor stores stop times from the start of the attempt
        ax.axvline(ts, color=TEXT, lw=1)
        label = f"{'would stop' if s.get('shadow') else 'stop'}: {s['reason']}"
        ax.text(ts, 0.88, f" {label}", transform=ax.get_xaxis_transform(), fontsize=7, color=TEXT)
    verdict = "display lit" if meta["lit"] else ("taken over" if meta.get("takeover") else "dark")
    ax.set_title(f"Attempt ep{episode:03d} at {meta['position']}: {verdict} after {meta['seconds']} s",
                 color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel("seconds", color=TEXT, fontsize=9)
    ax.set_ylabel("summed servo load", color=TEXT, fontsize=9)
    ax.set_ylim(0, max(load.max(), press) * 1.15)
    ax.set_xlim(0, t[-1])
    _style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
