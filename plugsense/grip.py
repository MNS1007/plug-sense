"""The grip check: before the plug goes near the port, is it held, and is it held straight?

  python -m plugsense.grip closure data/v4/record/<session> [...]   # thresholds from recorded gripper traces
  python -m plugsense.grip label data/v4/record/<session> [...]     # label each close frame: g good, t tilted, c cable, m missed
  python -m plugsense.grip train data/v4/record/<session> [...]     # fine-tune the wrist classifier, split by episode
  python -m plugsense.grip eval data/v4/record/<session> [...]      # its accuracy on labelled frames it never saw

Two checks run when the gripper closes:
  closure     the gripper's measured position once it has settled. Closed nearly as far as it goes
              on nothing means it missed the plug. No learning: the threshold comes from recordings
              of empty closes and closes on the plug, and is only trusted if the two are clearly apart.
  classifier  a small image model (ResNet-18, ImageNet weights, new last layer) on the wrist frame at
              the close: is the plug held straight enough to plug in? Trained on my labels.

A close frame is the wrist picture `SETTLE_S` after the gripper command dropped below `CLOSED_BELOW`
and stayed there, saved by `plugsense.record` (and by the run loop) as ep###/close<k>.jpg with a
line in closes.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data" / "v4"
CONFIG = ROOT / "grip.json"
MODEL = Path(__file__).resolve().parent.parent / "outputs" / "grip"
CLOSED_BELOW = 15.0   # gripper command (0 closed .. 100 open) below this counts as closing
SETTLE_S = 0.4        # the jaws have stopped moving this long after the command closed
SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
LABELS = {"g": "good", "t": "tilted", "c": "cable", "m": "missed"}


# ---------------------------------------------------------------- when did the gripper close (no hardware)

def close_events(t, cmd, closed_below: float = CLOSED_BELOW, settle_s: float = SETTLE_S) -> list[int]:
    """Indices where a close has settled: the command went below `closed_below` and stayed there for
    `settle_s`. One index per close; reopening above the threshold ends it."""
    t, cmd = np.asarray(t, float), np.asarray(cmd, float)
    out, since = [], None
    for i in range(len(t)):
        if cmd[i] < closed_below:
            if since is None:
                since = i
            if since is not None and since >= 0 and t[i] - t[since] >= settle_s:
                out.append(i)
                since = -1      # reported; wait for the gripper to open again
        else:
            since = None
    return out


class CloseWatcher:
    """The same rule, tick by tick, for the live loop. It counts a close only after it has seen the
    gripper open (command above `open_above`), so a gripper that starts closed is not a grasp."""

    def __init__(self, closed_below: float = CLOSED_BELOW, settle_s: float = SETTLE_S, open_above: float = CLOSED_BELOW + 10):
        self.closed_below, self.settle_s, self.open_above = closed_below, settle_s, open_above
        self.since: float | None = None
        self.reported = False
        self.seen_open = False

    def update(self, t: float, cmd: float) -> bool:
        if cmd >= self.open_above:
            self.seen_open = True
        if cmd >= self.closed_below or not self.seen_open:
            self.since, self.reported = None, False
            return False
        if self.since is None:
            self.since = t
        if not self.reported and t - self.since >= self.settle_s:
            self.reported = True
            return True
        return False


# ---------------------------------------------------------------- closure: missed or holding (no hardware)

@dataclass
class Closure:
    held_above: float = 0.0       # settled gripper position above this means something is between the jaws
    empty_max: float | None = None
    held_min: float | None = None

    def holding(self, pos: float) -> bool:
        return pos > self.held_above

    def save(self, path: Path = CONFIG) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path = CONFIG) -> "Closure | None":
        return cls(**json.loads(path.read_text())) if path.exists() else None


def calibrate_closure(empty: list[float], held: list[float], min_gap: float = 2.0) -> tuple[Closure | None, str]:
    """Threshold halfway between the highest empty close and the lowest close on the plug. A thin plug
    may close the jaws almost as far as nothing does, so the check is only returned if the gap is real."""
    if not empty or not held:
        return None, f"need both: {len(empty)} empty closes and {len(held)} closes on the plug (label them, `m` = missed)"
    e, h = max(empty), min(held)
    if h - e < min_gap:
        return None, (f"empty closes reach {e:.1f} and closes on the plug go down to {h:.1f}: under {min_gap} apart, "
                      "so the gripper position cannot tell them apart; use the wrist classifier alone")
    return Closure(held_above=round((e + h) / 2, 1), empty_max=round(e, 1), held_min=round(h, 1)), f"gap {h - e:.1f}"


# ---------------------------------------------------------------- close frames and labels

def closes(sessions: list[Path]) -> list[dict]:
    """Every saved close: {path, session, episode, k, grip_pos, label (or None)}."""
    out = []
    for s in sessions:
        s = Path(s)
        f = s / "closes.jsonl"
        if not f.exists():
            continue
        labels = json.loads((s / "labels.json").read_text()) if (s / "labels.json").exists() else {}
        for line in f.read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                c["path"] = str(s / c["image"])
                c["session"] = s.name
                c["label"] = labels.get(c["image"])
                out.append(c)
    return out


def split_by_episode(items: list[dict], val_share: float = 0.25, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Frames from the same episode (a pick and its re-grasps) look alike, so they stay on one side."""
    groups = sorted({(c["session"], c["episode"]) for c in items})
    random.Random(seed).shuffle(groups)
    n_val = max(1, round(len(groups) * val_share)) if len(groups) > 1 else 0
    val = set(groups[:n_val])
    return [c for c in items if (c["session"], c["episode"]) not in val], [c for c in items if (c["session"], c["episode"]) in val]


# ---------------------------------------------------------------- the wrist classifier

def prep(rgb: np.ndarray, crop=None) -> np.ndarray:
    """The one preprocessing used in training and in the loop: RGB uint8 HxWx3 -> normalised 3x224x224.
    crop (x0, y0, x1, y1): the part of the wrist picture where the jaws hold the plug. The wrist
    camera moves with the jaws, so one crop fits every frame, and the plug gets more of the 224 pixels.
    Without a crop the whole frame is squashed, which may leave the plug only a few pixels wide."""
    import cv2
    if crop is not None:
        x0, y0, x1, y1 = crop
        rgb = rgb[y0:y1, x0:x1]
    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def read_rgb(path: str) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def target(label: str) -> int:
    """1 = good to plug in. Tilted and missed are both 'do not push'."""
    return 1 if label == "good" else 0


def make_model(pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def jitter(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Brightness and contrast only, plus a shift of a few pixels. No rotation or flip: a rotated
    picture of a straight plug is a picture of a tilted one."""
    x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
    dy, dx = rng.integers(-8, 9, size=2)
    return np.roll(x, (dy, dx), axis=(1, 2))


def train(items: list[dict], out: Path = MODEL, epochs: int = 12, device: str = "mps", pretrained: bool = True, seed: int = 0,
          crop=None) -> dict:
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labelled = [c for c in items if c["label"]]
    tr, val = split_by_episode(labelled, seed=seed)
    if not tr:
        raise SystemExit("no labelled close frames: run `python -m plugsense.grip label <session>` first")
    X = {c["path"]: prep(read_rgb(c["path"]), crop) for c in labelled}
    model = make_model(pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    ys = np.array([target(c["label"]) for c in tr])
    # the two classes are unlikely to be balanced; weight the loss so the rare one still counts
    w = torch.tensor([len(ys) / max(1, (ys == k).sum()) / 2 for k in (0, 1)], dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        for b in range(0, len(order), 16):
            batch = [tr[i] for i in order[b:b + 16]]
            x = torch.tensor(np.stack([jitter(X[c["path"]], rng) for c in batch]), dtype=torch.float32, device=device)
            y = torch.tensor([target(c["label"]) for c in batch], device=device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "meta.json").write_text(json.dumps({"crop": crop}))
    report = {"train_frames": len(tr), "val_frames": len(val),
              "train_episodes": len({(c['session'], c['episode']) for c in tr}),
              "val_episodes": len({(c['session'], c['episode']) for c in val}),
              "val": evaluate(GripClassifier(out, device, model=model), val) if val else None}
    (out / "meta.json").write_text(json.dumps({"size": SIZE, "classes": ["not_good", "good"], "epochs": epochs, "crop": crop,
                                               "val_episodes": sorted(f"{s}/{e}" for s, e in {(c['session'], c['episode']) for c in val}),
                                               **report}, indent=1))
    return report


class GripClassifier:
    def __init__(self, folder: Path = MODEL, device: str = "mps", model=None):
        import torch
        self.device = device
        meta = Path(folder) / "meta.json"
        self.crop = json.loads(meta.read_text()).get("crop") if meta.exists() else None
        if model is None:
            model = make_model(pretrained=False)
            model.load_state_dict(torch.load(Path(folder) / "model.pt", map_location="cpu"))
            model = model.to(device)
        self.model = model.eval()

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        """The backbone's 512 features before the last layer: what the in-hand check compares."""
        import torch
        if not hasattr(self, "_body"):
            self._body = torch.nn.Sequential(*list(self.model.children())[:-1]).eval()
        with torch.no_grad():
            x = torch.tensor(prep(rgb, self.crop)[None], dtype=torch.float32, device=self.device)
            return self._body(x).flatten().cpu().numpy()

    def p_good(self, rgb: np.ndarray) -> float:
        import torch
        with torch.no_grad():
            x = torch.tensor(prep(rgb, self.crop)[None], dtype=torch.float32, device=self.device)
            return float(torch.softmax(self.model(x), 1)[0, 1])


def evaluate(clf: GripClassifier, items: list[dict], threshold: float = 0.5) -> dict:
    """Counts on labelled frames. The number that matters for the port: bad grips it called good."""
    rows = [(target(c["label"]), clf.p_good(read_rgb(c["path"]))) for c in items if c["label"]]
    good_ok = sum(1 for y, p in rows if y == 1 and p >= threshold)
    bad_ok = sum(1 for y, p in rows if y == 0 and p < threshold)
    return {"frames": len(rows), "good_frames": sum(y for y, _ in rows), "bad_frames": sum(1 - y for y, _ in rows),
            "good_called_good": good_ok, "bad_called_bad": bad_ok,
            "bad_called_good": sum(1 for y, p in rows if y == 0 and p >= threshold),
            "accuracy": round((good_ok + bad_ok) / len(rows), 3) if rows else None, "threshold": threshold}


# ---------------------------------------------------------------- labelling (opens a window, no arm)

def label(sessions: list[Path]) -> None:
    import cv2
    for s in sessions:
        s = Path(s)
        path = s / "labels.json"
        labels = json.loads(path.read_text()) if path.exists() else {}
        todo = [c for c in closes([s]) if c["image"] not in labels]
        print(f"{s.name}: {len(todo)} to label. Keys: g good, t tilted, c on the cable, m missed, s skip, q quit.")
        for c in todo:
            img = cv2.imread(c["path"])
            cv2.putText(img, f"ep{c['episode']} close {c['k']} grip {c.get('grip_pos', '?')}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imshow("grip", img)
            key = chr(cv2.waitKey(0) & 0xFF)
            if key == "q":
                break
            if key in LABELS:
                labels[c["image"]] = LABELS[key]
                path.write_text(json.dumps(labels, indent=1))
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["closure", "label", "train", "eval"])
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--crop", help="x0,y0,x1,y1 of the wrist picture around the jaws (train only; look at the close pictures first)")
    a = ap.parse_args()
    sessions = [Path(s) for s in a.sessions]
    if a.cmd == "label":
        label(sessions)
    elif a.cmd == "closure":
        items = [c for c in closes(sessions) if c["label"]]
        empty = [c["grip_pos"] for c in items if c["label"] == "missed"]
        held = [c["grip_pos"] for c in items if c["label"] != "missed"]
        closure, why = calibrate_closure(empty, held)
        print(why)
        if closure:
            closure.save()
            print(f"saved {CONFIG}: {asdict(closure)}")
        from plugsense.recover import CALIPER, calibrate_caliper   # the same closes, with the cable as its own group
        cable = [c["grip_pos"] for c in items if c["label"] == "cable"]
        body = [c["grip_pos"] for c in items if c["label"] in ("good", "tilted")]
        caliper, why = calibrate_caliper(empty, cable, body)
        print(f"caliper: {why}")
        if caliper:
            caliper.save()
            print(f"saved {CALIPER}: {asdict(caliper)}")
    elif a.cmd == "train":
        crop = [int(v) for v in a.crop.split(",")] if a.crop else None
        print(json.dumps(train(closes(sessions), epochs=a.epochs, device=a.device, crop=crop), indent=1))
    else:
        meta = json.loads((MODEL / "meta.json").read_text())
        held_out = set(meta["val_episodes"])
        items = [c for c in closes(sessions) if f"{c['session']}/{c['episode']}" in held_out]
        print(f"{len(items)} close frames from episodes the classifier never trained on")
        print(json.dumps(evaluate(GripClassifier(MODEL, a.device), items, a.threshold), indent=1))


if __name__ == "__main__":
    main()
