"""Check one narrated episode by eye: voice, contact audio, servo load, camera motion and frame times on one axis.

  python -m plugsense.sync_check data/narrated/pilot            # the last episode
  python -m plugsense.sync_check data/narrated/pilot --episode 0 --show

Writes episodes/<NNN>/sync.png and prints a table of every stream: when it starts and ends
relative to the episode, its rate, and its gaps.

If the episode starts with a clap, the clap is found in each stream (the strongest sudden
event in the first few seconds) and the offsets from the voice track are printed. Streams on
one clock should agree to within a frame (33 ms). The head camera usually lags by a fixed
amount (Continuity Camera's delay); measure it here and subtract it later, it is not fixed in
the recording.
"""
from __future__ import annotations

import argparse
import csv
import json
import wave
from pathlib import Path

import numpy as np

from plugsense.arm import decode_load

ENV_STEP = 0.005  # seconds per audio envelope sample


def read_csv(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows])
        except ValueError:
            pass
    return out


def envelope(path: Path, t0: float, step: float = ENV_STEP) -> tuple[np.ndarray, np.ndarray]:
    """RMS level in short windows, and the monotonic time at the middle of each window."""
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
    n = int(rate * step)
    if len(x) < n:
        return np.zeros(0), np.zeros(0)
    x = x[: len(x) // n * n].reshape(-1, n)
    rms = np.sqrt((x ** 2).mean(axis=1))
    return t0 + (np.arange(len(rms)) + 0.5) * step, rms


def motion(frames) -> np.ndarray:
    """Mean absolute change between consecutive frames, on small grey images. One value per frame (the first is 0)."""
    import cv2

    out, prev = [], None
    for img in frames:
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        out.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    return np.array(out)


def decode(path: Path, t_from: float = 0.0, t_to: float = float("inf")):
    """Frames of a video file whose time stamps lie in [t_from, t_to), as RGB arrays."""
    import av
    import av.logging

    av.logging.set_level(av.logging.ERROR)  # swscaler prints a warning per file otherwise
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        if t_from > 0:
            c.seek(int(t_from / s.time_base), stream=s, backward=True, any_frame=False)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t < t_from - 1e-3:
                continue
            if t >= t_to - 1e-3:
                break
            yield f.to_ndarray(format="rgb24")


def dataset_videos(meta: dict, ep_dir: Path) -> tuple[dict, int]:
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    m = LeRobotDatasetMetadata(meta["repo_id"], root=meta["dataset_root"])
    ep = m.episodes[meta["episode_index"]]
    out = {}
    for key in m.video_keys:
        out[key.split(".")[-1]] = (Path(meta["dataset_root"]) / m.get_video_file_path(meta["episode_index"], key),
                                   ep[f"videos/{key}/from_timestamp"], ep[f"videos/{key}/to_timestamp"])
    return out, int(ep["length"])


def clap(t: np.ndarray, y: np.ndarray, t_start: float, window: float) -> float | None:
    """Time of the strongest sudden rise in the first `window` seconds: where the signal first crosses
    halfway from its quiet level to its peak. None if nothing stands out."""
    sel = (t >= t_start - 0.2) & (t <= t_start + window)
    if sel.sum() < 5:
        return None
    ts, ys = t[sel], y[sel]
    quiet, peak = np.percentile(ys, 20), ys.max()
    spread = np.median(np.abs(ys - np.median(ys))) + 1e-9
    if peak - quiet < 8 * spread:
        return None
    k = int(np.argmax(ys))
    above = np.nonzero(ys[: k + 1] < quiet + 0.5 * (peak - quiet))[0]
    i = above[-1] + 1 if len(above) else 0
    if i == 0 or i > k:
        return float(ts[k])
    # straight-line interpolation between the last quiet sample and the first loud one
    y0, y1, half = ys[i - 1], ys[i], quiet + 0.5 * (peak - quiet)
    return float(ts[i - 1] + (ts[i] - ts[i - 1]) * (half - y0) / max(y1 - y0, 1e-9))


def stream_row(name: str, t: np.ndarray, t_start: float, nominal: float | None = None, extra: str = "") -> str:
    t = t[np.isfinite(t)]
    if len(t) < 2:
        return f"  {name:<14} (none)"
    dt = np.diff(t)
    rate = (len(t) - 1) / (t[-1] - t[0])
    gaps = int((dt > 1.5 / (nominal or rate)).sum())
    return (f"  {name:<14} {t[0] - t_start:+8.3f} {t[-1] - t_start:+8.3f} {len(t):>8} {rate:>9.2f}"
            f" {gaps:>5} {dt.max() * 1e3:>8.1f}  {extra}")


def check(ep_dir: Path, window: float = 5.0, with_video: bool = True, out: Path | None = None, show: bool = False) -> dict:
    meta = json.loads((ep_dir / "meta.json").read_text())
    t0 = meta["t_start"]
    frames = read_csv(ep_dir / "frames.csv")
    sig = read_csv(ep_dir / "signals.csv")
    head_t = read_csv(ep_dir / "head_frames.csv").get("t", np.zeros(0))
    report = {"episode": meta["episode_index"], "problems": [], "clap": {}}

    audio = {}
    for label in ("voice", "contact"):
        if label in meta and (ep_dir / meta[label]["file"]).exists():
            audio[label] = envelope(ep_dir / meta[label]["file"], meta[label]["t0"])

    loads = {}
    for m in meta["motors"]:
        col = sig.get(f"Present_Load_{m}")
        if col is not None:
            loads[m] = np.array([decode_load(v) if np.isfinite(v) else np.nan for v in col])

    motion_t = {}
    if with_video:
        try:
            vids, length = dataset_videos(meta, ep_dir)
            if length != len(frames.get("frame_index", [])):
                report["problems"].append(f"dataset has {length} frames, frames.csv has {len(frames.get('frame_index', []))}")
            for cam, (path, a, b) in vids.items():
                e = motion(decode(path, a, b))
                ts = frames.get(f"t_{cam}", frames.get("t_obs"))
                n = min(len(e), len(ts))
                if len(e) != len(ts):
                    report["problems"].append(f"{cam}: {len(e)} video frames, {len(ts)} logged")
                motion_t[cam] = (ts[:n], e[:n])
        except Exception as exc:  # the plot is still useful without video
            report["problems"].append(f"could not read the dataset video: {exc}")
        if (ep_dir / "head.mp4").exists() and len(head_t):
            e = motion(decode(ep_dir / "head.mp4"))
            n = min(len(e), len(head_t))
            if len(e) != len(head_t):
                report["problems"].append(f"head: {len(e)} video frames, {len(head_t)} logged")
            motion_t["head"] = (head_t[:n], e[:n])

    # ---- the table
    print(f"\nepisode {meta['episode_index']}  {meta['position']}  {'held-out' if meta['held_out'] else 'training'}"
          f"  {meta['seconds']} s  started {meta['wall_start']}"
          + (f"  induced: {meta['induced_failure']}" if meta.get("induced_failure") else "") + (f"  note: {meta['note']}" if meta.get("note") else ""))
    print(f"  {'stream':<14} {'start s':>8} {'end s':>8} {'count':>8} {'rate /s':>9} {'gaps':>5} {'worst ms':>8}")
    print(stream_row("loop ticks", frames.get("t_tick", np.zeros(0)), t0, meta["fps"]))
    for cam in [k[2:] for k in frames if k.startswith("t_") and k not in ("t_tick", "t_obs", "t_signals")]:
        ts = frames[f"t_{cam}"]
        repeats = int((np.diff(ts) == 0).sum()) if len(ts) > 1 else 0
        print(stream_row(f"{cam} capture", ts, t0, meta["fps"], f"{repeats} frames reused" if repeats else ""))
        if repeats > 0.05 * len(ts):
            report["problems"].append(f"{cam}: {repeats} of {len(ts)} dataset frames repeat the previous camera frame")
    print(stream_row("servo reads", sig.get("t", np.zeros(0)), t0, meta["fps"]))
    if len(head_t):
        h = meta.get("head", {})
        print(stream_row("head camera", head_t, t0, None, f"{h.get('size')} dropped {h.get('dropped')}"))
        if h.get("dropped"):
            report["problems"].append(f"head: {h['dropped']} frames dropped (encoder behind)")
    for label, (ts, _) in audio.items():
        a = meta[label]
        short = a["expected_samples"] - a["samples"]
        print(stream_row(label, ts, t0, 1 / ENV_STEP,
                         f"peak {a['peak']}, callback delay p95 {a.get('callback_delay_p95_ms')} ms, drift {a.get('drift_ppm')} ppm"))
        if abs(short) > 0.05 * 16000:
            report["problems"].append(f"{label}: {short:+d} samples against the clock ({short / 16000 * 1e3:+.0f} ms): blocks lost or doubled")
        if a.get("overflows"):
            report["problems"].append(f"{label}: {a['overflows']} input overflows")
        if a["peak"] < 300:
            report["problems"].append(f"{label}: very quiet (peak {a['peak']} of 32767); check the input level")

    # ---- the clap
    marks = {}
    for label, (ts, y) in audio.items():
        marks[label] = clap(ts, y, t0, window)
    for cam, (ts, y) in motion_t.items():
        marks[cam] = clap(ts, y, t0, window)
    if loads:
        total = np.nansum(np.abs(np.diff(np.vstack(list(loads.values())), axis=1)), axis=0)
        marks["servo load"] = clap(sig["t"][1:], total, t0, window)
    ref = marks.get("voice")
    print(f"\n  clap, first {window:.0f} s (time after start; offset from the voice track):")
    for name, t in marks.items():
        if t is None:
            print(f"    {name:<12} not found")
            continue
        off = "" if ref is None or name == "voice" else f"{(t - ref) * 1e3:+7.0f} ms"
        print(f"    {name:<12} {t - t0:7.3f} s  {off}")
        report["clap"][name] = None if t is None else t - t0
    if ref is not None:
        for name, t in marks.items():
            if t is not None and name not in ("voice", "head", "servo load") and abs(t - ref) > 0.07:
                report["problems"].append(f"{name} is {(t - ref) * 1e3:+.0f} ms from the voice track at the clap (expected within about 1-2 frames)")
    print("\n  " + ("problems:\n    " + "\n    ".join(report["problems"]) if report["problems"] else "no problems found"))

    # ---- the plot
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    ax[0].set_ylabel("voice\n(none)")
    ax[1].set_ylabel("contact\n(none)")
    for label, (ts, y) in audio.items():
        i = 0 if label == "voice" else 1
        ax[i].plot(ts - t0, y, lw=0.6)
        ax[i].set_ylabel(f"{label}\nRMS")
    for m, y in loads.items():
        ax[2].plot(sig["t"] - t0, y, lw=0.8, label=m)
    ax[2].set_ylabel("servo load\n(raw)")
    ax[2].legend(fontsize=7, ncol=6, loc="upper right")
    for cam, (ts, y) in motion_t.items():
        ax[3].plot(ts - t0, y / (y.max() + 1e-9), lw=0.8, label=cam)
    ax[3].set_ylabel("camera motion\n(scaled)")
    ax[3].legend(fontsize=7, loc="upper right")
    intervals = {"loop": frames.get("t_tick")}
    intervals.update({cam: frames[f"t_{cam}"] for cam in motion_t if f"t_{cam}" in frames})
    if len(head_t):
        intervals["head"] = head_t
    for name, ts in intervals.items():
        if ts is not None and len(ts) > 1:
            ax[4].plot(ts[1:] - t0, np.diff(ts) * 1e3, ".", ms=2, label=name)
    ax[4].set_ylabel("frame interval\n(ms)")
    ax[4].set_ylim(0, 120)
    ax[4].legend(fontsize=7, loc="upper right")
    ax[4].set_xlabel("seconds since the episode started")
    for name, t in marks.items():
        if t is not None:
            for a_ in ax:
                a_.axvline(t - t0, color="k" if name == "voice" else "grey", lw=0.5, ls="--")
    fig.suptitle(f"episode {meta['episode_index']}  ({meta['position']}, {meta['seconds']} s)  dashed: clap per stream")
    fig.tight_layout()
    out = out or ep_dir / "sync.png"
    fig.savefig(out, dpi=110)
    print(f"\n  plot: {out}")
    if show:
        plt.show()
    report["plot"] = str(out)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", help="data/narrated/<name>")
    ap.add_argument("--episode", type=int, default=None, help="default: the last one")
    ap.add_argument("--window", type=float, default=5.0, help="seconds at the start to look for the clap in")
    ap.add_argument("--no-video", action="store_true", help="skip decoding the videos (faster, no motion traces)")
    ap.add_argument("--show", action="store_true", help="open the plot in a window")
    a = ap.parse_args()
    eps = sorted(p for p in (Path(a.session) / "episodes").glob("[0-9][0-9][0-9]"))
    if not eps:
        raise SystemExit(f"no saved episodes under {a.session}/episodes")
    ep = eps[-1] if a.episode is None else Path(a.session) / "episodes" / f"{a.episode:03d}"
    check(ep, a.window, not a.no_video, show=a.show)


if __name__ == "__main__":
    main()
