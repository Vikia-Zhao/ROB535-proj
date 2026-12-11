"""Loading recorded CARLA episodes (stage 1 output) as data-source-agnostic runs."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import AgentSpec, Config
from .scenario import make_observation

SPLITS = {
    "train": range(1000, 1040),
    "cal": range(4000, 4100),
    "test": range(10000, 10030),
}


def split_of(seed):
    for name, seeds in SPLITS.items():
        if seed in seeds:
            return name
    raise ValueError(f"seed {seed} is not in any split")


@dataclass
class Recording:
    root: Path
    meta: dict
    times: np.ndarray  # (T,)
    positions: np.ndarray  # (T, N, 2) road frame, read back from CARLA
    ego: np.ndarray  # (T, 4) x, y, speed, yaw
    config: Config

    @property
    def seed(self):
        return int(self.meta["seed"])

    @property
    def agents(self):
        out = []
        for a in self.meta["agents"]:
            out.append(AgentSpec(int(a["index"]), a["kind"], a["role"], tuple(a["half_size"])))
        return tuple(out)

    @property
    def labels(self):
        return self.meta["episode"]["labels"]

    def truth(self, times):
        """(len(times), N, 2) positions linearly interpolated from the CARLA readback."""
        times = np.atleast_1d(np.asarray(times, dtype=float))
        n = self.positions.shape[1]
        out = np.empty(times.shape + (n, 2))
        for j in range(n):
            for a in range(2):
                out[..., j, a] = np.interp(times, self.times, self.positions[:, j, a])
        return out

    def ego_at(self, t):
        return np.array([np.interp(t, self.times, self.ego[:, k]) for k in range(4)])

    def observe(self, t):
        ego = self.ego_at(t)
        return make_observation(t, self.agents, self.truth, self.seed, self.config, ego[:2], ego[2])

    def clip(self, t, annotated=True):
        sub = "clips_annot" if annotated else "clips"
        return self.root / sub / f"t_{t:04.1f}.mp4"


def load_recording(path, config: Config | None = None) -> Recording:
    root = Path(path)
    meta = json.loads((root / "meta.json").read_text())
    with np.load(root / "states.npz") as z:
        times, positions, ego = z["times"], z["positions"], z["ego"]
    return Recording(root, meta, times, positions, ego, config or Config())


def load_split(split, root="data/recordings", config=None):
    out = []
    for seed in SPLITS[split]:
        path = Path(root) / f"seed_{seed:05d}"
        if (path / "meta.json").exists() and (path / "states.npz").exists():
            out.append(load_recording(path, config))
    return out
