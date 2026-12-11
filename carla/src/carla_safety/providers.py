"""Behavior providers for `motion.BehaviorPredictor`.

- `CachedVLMProvider`: replays Code-as-World answers cached by `vlm.py` (stage 2) for one seed.
- `OracleProvider`: true behaviors from the hidden episode parameters. EVALUATION ONLY: an
  upper bound for what a perfect behavior estimator could achieve with the same motion
  model, conformal calibration and Gatekeeper.
"""

import hashlib
import json

from .config import Config
from .motion import PARAM_RANGES, AgentBehavior, BehaviorSet, parse_behaviors
from .scenario import PedestrianParams, _crossing_window
from .vlm import VARIANTS, load_cache


def sanitize(text, obs):
    """Lenient repair of a model answer before strict validation.

    Numbers outside the declared ranges are clipped, and an agent entry with an unknown
    behavior is dropped (that agent then falls back to constant velocity, flagged as
    "unknown"). Returns (dict | None, n_repairs). Unparseable text returns (None, 0).
    """
    from .motion import ALLOWED, _extract_object

    try:
        data = _extract_object(text) if isinstance(text, str) else text
    except (ValueError, TypeError):
        return None, 0
    if not isinstance(data, dict) or not isinstance(data.get("agents"), list):
        return None, 0
    kinds = {a.index: a.kind for a in obs.agents}
    repairs, entries = 0, []
    for entry in data["agents"]:
        if not isinstance(entry, dict):
            repairs += 1
            continue
        agent_id = entry.get("id")
        if isinstance(agent_id, str) and agent_id.lstrip("VP").isdigit():
            agent_id = int(agent_id.lstrip("VP"))
            repairs += 1
        if not isinstance(agent_id, int) or agent_id not in kinds:
            continue
        behavior = str(entry.get("behavior", "")).strip().lower()
        if behavior not in ALLOWED[kinds[agent_id]]:
            repairs += 1
            continue
        clean = {"id": agent_id, "behavior": behavior}
        for key, (low, high) in PARAM_RANGES.items():
            value = entry.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                if value is not None:
                    repairs += 1
                continue
            if value != value:  # NaN
                repairs += 1
                continue
            clipped = min(max(float(value), low), high)
            repairs += clipped != value
            clean[key] = clipped
        entries.append(clean)
    return {"agents": entries}, repairs


class CachedVLMProvider:
    def __init__(self, variant, seed, root="data/vlm", lenient=True):
        self.variant, self.seed, self.root, self.lenient = variant, seed, root, lenient
        self.rows = load_cache(root, variant, seed)
        self.stats = {"queries": 0, "invalid": 0, "repairs": 0, "unknown_agents": 0}

    def descriptor(self):
        prompt_hashes = sorted({r.get("prompt_sha256", "") for r in self.rows.values()})
        return {
            "provider": "code-as-world-4b-cached",
            "variant": self.variant,
            "variant_config": VARIANTS[self.variant],
            "lenient": self.lenient,
            "prompts_sha256": hashlib.sha256(json.dumps(prompt_hashes).encode()).hexdigest(),
        }

    def reset(self):
        pass

    def __call__(self, obs):
        key = round(obs.time, 1)
        row = self.rows.get(key)
        self.stats["queries"] += 1
        if row is None or not row.get("raw"):
            self.stats["invalid"] += 1
            return None
        try:
            if self.lenient:
                data, repairs = sanitize(row["raw"], obs)
                if data is None:
                    raise ValueError("no JSON object")
                self.stats["repairs"] += repairs
                result = parse_behaviors(data, obs, source=f"vlm:{self.variant}")
            else:
                result = parse_behaviors(row["raw"], obs, source=f"vlm:{self.variant}")
        except (ValueError, TypeError):
            self.stats["invalid"] += 1
            return None
        self.stats["unknown_agents"] += sum(a.behavior == "unknown" for a in result.agents)
        return result


class OracleProvider:
    """True behaviors at query time from the hidden episode description (evaluation only)."""

    def __init__(self, episode_dict, config: Config):
        self.config = config
        self.vehicles = episode_dict["vehicles"]
        self.peds = [PedestrianParams(**p) for p in episode_dict["pedestrians"]]

    def descriptor(self):
        return {"provider": "oracle-hidden-parameters"}

    def reset(self):
        pass

    def __call__(self, obs):
        t, out = obs.time, []
        for i, v in enumerate(self.vehicles):
            if v["t_brake"] is None:
                out.append(AgentBehavior(i, "proceed"))
            elif t >= v["t_resume"] + v["speed"] / 1.6:
                out.append(AgentBehavior(i, "proceed"))
            else:
                out.append(
                    AgentBehavior(
                        i,
                        "yield",
                        reaction_s=min(3.0, max(0.0, v["t_brake"] - t)),
                        decel_mps2=min(9.0, max(1.0, v["decel"])),
                        resume_after_s=min(20.0, max(0.0, v["t_resume"] - t)),
                    )
                )
        nv = len(self.vehicles)
        for j, p in enumerate(self.peds):
            idx = nv + j
            window = _crossing_window(p, self.config)
            if p.mode in ("cross", "pause", "jaywalk"):
                t_enter, t_exit = window
                if t >= t_exit:
                    out.append(AgentBehavior(idx, "stand", speed_mps=0.0))
                elif p.mode == "jaywalk" and t < p.t_start + p.wait - 0.5:
                    # still walking along: true intent is to cross later
                    out.append(
                        AgentBehavior(idx, "cross", entry_delay_s=min(20.0, t_enter - t),
                                      speed_mps=p.walking_speed)
                    )
                else:
                    out.append(
                        AgentBehavior(
                            idx,
                            "pause" if p.mode == "pause" else "cross",
                            entry_delay_s=min(20.0, max(0.0, t_enter - t)),
                            speed_mps=p.walking_speed,
                            pause_s=min(8.0, p.pause),
                        )
                    )
            elif p.mode == "sidewalk":
                out.append(AgentBehavior(idx, "sidewalk", speed_mps=p.walking_speed))
            elif p.mode == "along":
                out.append(AgentBehavior(idx, "along", speed_mps=p.approach_speed))
            else:
                out.append(AgentBehavior(idx, "stand", speed_mps=0.0))
        return BehaviorSet(tuple(out), "oracle", True)


class SeedSwitch:
    """One provider object for many episodes: `activate(seed)` selects the per-seed provider.

    Lets a single `BehaviorPredictor` (and therefore one pipeline identity) be calibrated
    across episodes whose behavior sources differ per seed (cached VLM answers, oracle).
    """

    def __init__(self, factory, descriptor):
        self.factory, self._descriptor = factory, descriptor
        self.current, self.cache = None, {}

    def activate(self, seed):
        if seed not in self.cache:
            self.cache[seed] = self.factory(seed)
        self.current = self.cache[seed]

    def descriptor(self):
        return self._descriptor

    def reset(self):
        pass

    def __call__(self, obs):
        if self.current is None:
            raise ValueError("SeedSwitch: no active seed")
        return self.current(obs)


def switching_run(run, seed, switch):
    """Wrap a (truth_fn, observe_fn, agents) run so observing activates `seed` first."""
    truth_fn, observe_fn, agents = run

    def observe(t):
        switch.activate(seed)
        return observe_fn(t)

    return truth_fn, observe, agents
