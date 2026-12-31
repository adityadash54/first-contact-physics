"""Fit skin from data/press.csv, then test both controllers on that skin. Use ROUND=2."""
import importlib
import json
import sys

import numpy as np

from common import OUT, save
from first_contact import VecPressEnv
from first_contact.arm import build_sim
from first_contact.skin import fit, load
from rl_common import ROUND, ForceController, evaluate, summary
import rl_common

path = sys.argv[1] if len(sys.argv) > 1 else "data/press.csv"
s = fit(*load(path))
# Test on a range around the fit. With only a few sessions the resampled range is too narrow, so use at least +-20%.
k = [min(s["k"] * 0.8, s.get("k_90", [1e9])[0]), max(s["k"] * 1.2, s.get("k_90", [0, 0])[1])]
k2 = [min(s["k2"] * 0.8, s.get("k2_90", [1e12])[0]), max(s["k2"] * 1.2, s.get("k2_90", [0, 0])[1])]
r = rl_common.task()
r.k_lo, r.k_hi, r.k2_lo, r.k2_hi = k[0], max(k[1], k[0] + 1), k2[0], max(k2[1], k2[0] + 1)
rl_common.task = lambda name="train", gains=None: r
load_rl = importlib.import_module("8_compare").load
who = {"classical": ForceController(**json.loads((OUT / "baseline.json").read_text())["params"])}
who |= {f"rl_seed{i}": load_rl(i) for i in range(3)}
save("my_skin", dict(source=path, round=ROUND, skin=s, controllers={n: summary(evaluate(c, 11_000_000, 1000)) for n, c in who.items()}))
