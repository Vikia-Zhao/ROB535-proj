"""Kinsim upper bound: Gatekeeper with ORACLE behaviors (hidden params) vs CV / semantic."""

import json
import sys

import numpy as np

from carla_safety import conformal, kinsim
from carla_safety.config import Config
from carla_safety.motion import BehaviorPredictor
from carla_safety.providers import OracleProvider, SeedSwitch, switching_run
from carla_safety.scenario import sample_episode

config = Config()
alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
switch = SeedSwitch(lambda s: OracleProvider(sample_episode(s, config).to_dict(), config), {"provider": "oracle"})
pred = BehaviorPredictor(config, switch, name="oracle")
runs = lambda seeds: [switching_run(kinsim.make_run(s, config), s, switch) for s in seeds]
cal = conformal.fit(runs(range(1000, 1040)), runs(range(4000, 4100)), pred, config, alpha)
cov = conformal.evaluate_coverage(runs(range(10000, 10030)), pred, cal, config)
res = []
for s in range(10000, 10030):
    switch.activate(s)
    res.append(kinsim.run(s, config, pred, cal))
ttg = [r["time_to_goal"] for r in res if r["goal_reached"]]
print(json.dumps({"q": cal.q, "coverage": cov["coverage"], "collisions": sum(r["collision"] for r in res),
                  "goal_rate": np.mean([r["goal_reached"] for r in res]), "ttg": float(np.mean(ttg)) if ttg else None,
                  "lost": sum(r["certificate_lost"] for r in res)}))
