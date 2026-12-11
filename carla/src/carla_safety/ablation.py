"""Ablation controllers: the VLM forecast drives the car with parts of the safety stack removed.

VLMOnlyPlanner: no conformal prediction, no Gatekeeper. Every decision step it predicts the
agents with the (VLM-driven) motion model and drives the nominal cruise plan unless that plan's
swept ego box overlaps a predicted agent box (mean +- footprint + hypothesis spread) within the
horizon, in which case it brakes. No calibrated margin, no backup certificate, no
retain / hold logic; if the forecast is unavailable it keeps its previous plan.

no_conformal(calibration): the Gatekeeper with q = 0, i.e. the conformal margin removed while
the Gatekeeper's search / verification / backup logic stays.
"""

from dataclasses import replace

import numpy as np

from .gatekeeper import _ego_half, rollout
from .types import Decision


class VLMOnlyPlanner:
    def __init__(self, config, predictor):
        self.config, self.predictor = config, predictor
        self.last = None

    def reset(self):
        self.last = None
        if hasattr(self.predictor, "reset"):
            self.predictor.reset()

    def _conflict(self, plan, forecast, agents):
        c = self.config
        ego_half = _ego_half(c)
        foot = np.array([a.half_size for a in agents], dtype=float)
        times = forecast.issued_at + forecast.offsets
        for k, t in enumerate(times):
            ex = plan.x_at(t)
            ego = np.array([ex, c.lane_y])
            half = foot + forecast.spread[k] + ego_half
            sep = np.abs(forecast.mean[k] - ego) - half
            hit = np.all(sep <= 0, axis=1)
            if hit.any():
                return float(t - forecast.issued_at), int(np.argmax(hit))
        return None

    def decide(self, ego, obs):
        c, now = self.config, obs.time
        try:
            forecast = self.predictor.predict(obs)
        except (ValueError, RuntimeError) as error:
            if self.last is not None:
                return replace(self.last, action=self.last.plan.acceleration_at(now),
                               reason=f"forecast unavailable ({error}); keeping plan")
            plan = rollout(ego, now, c.horizon, c)
            return Decision(plan.acceleration_at(now), "VLM_CRUISE", plan, None, c.horizon,
                            "no forecast yet; cruising", False)
        cruise = rollout(ego, now, c.horizon, c)
        hit = self._conflict(cruise, forecast, obs.agents)
        if hit is None:
            d = Decision(cruise.acceleration_at(now), "VLM_CRUISE", cruise, None, c.horizon,
                         "predicted paths clear of the cruise plan", False)
        else:
            plan = rollout(ego, now, 0, c)
            d = Decision(plan.acceleration_at(now), "VLM_BRAKE", plan, None, 0,
                         f"cruise plan meets agent {hit[1]} at +{hit[0]:.1f}s", False)
        self.last = d
        return d


def no_conformal(calibration):
    """Same calibration object with the conformal quantile set to zero (no CP margin)."""
    return type(calibration)(calibration.scales, 0.0,
                             {**calibration.metadata, "ablation": "q=0 (no conformal margin)"})
