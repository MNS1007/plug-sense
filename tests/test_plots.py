"""The figures draw from saved rounds without hardware."""
import json

from plugsense import plots
from plugsense.guard import JOINTS


def fake_round(folder, lits):
    folder.mkdir()
    with open(folder / "episodes.jsonl", "w") as f:
        for i, (pos, lit) in enumerate(lits):
            rec = {"episode_index": i, "part": "policy", "position": pos, "held_out": pos in ("P2", "P4"), "lit": lit,
                   "seconds": 12.0, "stops": [{"t": 101.0, "reason": "press", "shadow": False}], "peak_load_sum": 600,
                   "takeover": None if lit else "stops"}
            f.write(json.dumps(rec) + "\n")
            side = folder / f"ep{i:03d}"
            side.mkdir()
            (side / "meta.json").write_text(json.dumps(rec))
            head = ["t", "source", "cmd"] + [f"pos_{j}" for j in JOINTS] + [f"load_{j}" for j in JOINTS]
            rows = [[100 + k / 30, "policy", "hold" if 30 <= k < 45 else "backoff" if 45 <= k < 60 else "policy"]
                    + [2000] * 4 + [k * 3, k * 2, k, 10] for k in range(90)]
            (side / "signals.csv").write_text("\n".join(",".join(map(str, r)) for r in [head] + rows))


def test_plots_draw(tmp_path):
    r0, r1 = tmp_path / "round0", tmp_path / "round1"
    fake_round(r0, [("P0", True), ("P2", False), ("P4", False)])
    fake_round(r1, [("P0", True), ("P2", True), ("P4", False)])
    assert plots.plot_rounds([r0, r1], tmp_path / "out" / "rounds.png").stat().st_size > 10_000
    assert plots.plot_attempt(r0, 1, tmp_path / "out" / "ep001.png", press=379).stat().st_size > 10_000
