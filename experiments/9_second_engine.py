"""Does the policy survive a different physics engine? 1000 test scenarios, MuJoCo doing all the physics.

Also replays 200 of them without sensor noise in both engines, to compare the contact forces directly.
"""
import importlib
import json
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from common import OUT, save
from first_contact.arm import N as JOINTS
from first_contact.mujoco_press import MujocoArm, OwnArm, run
from rl_common import TEST, ForceController, make, summary, task

N, PAIR = 1000, 200


def controllers():
    load = importlib.import_module("8_compare").load
    c = {"classical": ForceController(**json.loads((OUT / "baseline.json").read_text())["params"])}
    return c | {f"rl_seed{s}": load(s) for s in range(3)}


def chunk(ids):
    import torch
    torch.set_num_threads(1)
    who, r = controllers(), task()
    env = make(len(ids)); env.reset([TEST + i for i in ids])
    out = []
    for j, i in enumerate(ids):
        c, sim = env.scenario(j), env.sim(j)
        links, skin = [sim.get_link(k) for k in range(JOINTS)], sim.surfaces()[0]
        go = lambda arm, ctl, noise: run(arm, ctl, c["target"], c["delay"], noise, i, cap=r.cap, retreat=r.retreat)
        mj = lambda: MujocoArm(links, skin, c["sway"], c["omega"], c["phase"])
        row = {}
        for name, ctl in who.items():
            if hasattr(ctl, "reset"):
                ctl.reset()
            f = go(mj(), ctl, 0.3)
            row[name] = (np.abs(f[1000:].reshape(-1, 20).mean(1) - c["target"]).mean(), f.max())
        if i < PAIR:
            a = go(OwnArm(sim.copy(), c["sway"], c["omega"], c["phase"]), who["rl_seed0"], 0.0)
            b = go(mj(), who["rl_seed0"], 0.0)
            row["pair"] = (np.sqrt(np.mean((a - b) ** 2)), a.max(), b.max())
        out.append(row)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        rows = sum(pool.map(chunk, np.array_split(np.arange(N), 20)), [])
    out = {}
    for name in [k for k in rows[0] if k != "pair"]:
        err, peak = np.array([r[name] for r in rows]).T
        s = summary(dict(ok=(err < 2) & (peak < 25), err=err, peak=peak, reward=np.zeros(N), touch=np.zeros(N)))
        out[name] = {k: s[k] for k in ("pass_pct", "pass_95ci", "mean_force_error_N", "over_limit", "p99_peak_N")}
    rms, a, b = np.array([r["pair"] for r in rows if "pair" in r]).T
    save("second_engine", dict(scenarios=N, engine="MuJoCo with contact, 0.25 ms steps", controllers=out,
         same_policy_both_engines=dict(scenarios=PAIR, median_force_difference_N=round(float(np.median(rms)), 3),
             p95_force_difference_N=round(float(np.percentile(rms, 95)), 3),
             median_peak_difference_N=round(float(np.median(np.abs(a - b))), 2), p95_peak_difference_N=round(float(np.percentile(np.abs(a - b), 95)), 2))))
