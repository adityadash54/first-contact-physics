"""Tune the classical controller properly, so that beating it means something."""
import json

import numpy as np

from common import OUT, save
from rl_common import TUNE, ForceController, evaluate, summary

rng = np.random.default_rng(0)
trials = [dict(kp=10 ** rng.uniform(-2, -0.3), kd=rng.choice([0, 10 ** rng.uniform(-2.5, -0.3)]),
               approach=rng.uniform(0.3, 1), smooth=rng.uniform(0, 1)) for _ in range(200)]
score = [evaluate(ForceController(**p), TUNE, 128)["reward"].mean() for p in trials]
best = [trials[i] for i in np.argsort(score)[::-1][:12]]
best += [{k: float(np.clip(v * rng.uniform(0.75, 1.3), 0, 1)) for k, v in best[i % 6].items()} for i in range(36)]
score = [evaluate(ForceController(**p), TUNE + 1000, 512)["reward"].mean() for p in best]
p = {k: float(v) for k, v in best[int(np.argmax(score))].items()}
save("baseline", dict(params=p, on_tuning_scenarios=summary(evaluate(ForceController(**p), TUNE + 1000, 512))))
