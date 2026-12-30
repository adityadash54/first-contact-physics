import os

import numpy as np

from first_contact import TaskRange, VecPressEnv
from first_contact.arm import build_sim

FRAME = 6
# Scenario numbers are random seeds. Tuning, training and testing never share one.
TUNE, TEST, HARD, TRAIN = 1_000_000, 4_000_000, 5_000_000, 10_000_000


ROUND = int(os.environ.get("ROUND", "1"))
if ROUND == 2:
    TEST, HARD, TRAIN = 8_000_000, 9_000_000, 40_000_000


def task(name="train"):
    """Round 1: skin up to 10,000 N/m, no safety layer. Round 2: see below."""
    r = TaskRange()
    if ROUND == 1:
        if name == "harder":           # outside what anything was tuned or trained on
            r.log_k_lo, r.log_k_hi, r.sway, r.sway_hz, r.delay_ms = 2.4, 4.4, 0.015, 0.8, 40
        return r
    # Round 2. ISO/TS 15066 gives a whole forearm 40 N/mm, four times stiffer than round 1 ever saw.
    r.log_k_lo, r.log_k_hi, r.stiffen = float(np.log10(500)), float(np.log10(60000)), 200.0
    r.cap, r.retreat = 0.4, 20.0
    if name == "harder":
        r.log_k_hi, r.sway, r.sway_hz, r.delay_ms = 5.0, 0.015, 0.8, 40
    elif name == "soft":
        r.log_k_hi, r.stiffen = 4.0, 0.0
    elif name == "iso_forearm":
        r.log_k_lo = r.log_k_hi = float(np.log10(40000)); r.stiffen = 0.0
    return r


def make(n, name="train"):
    return VecPressEnv(build_sim(), n, task(name), os.cpu_count())


class ForceController:
    """Classical force control: tool speed = proportional + integral + trend of the force error.

    The integral matters: following an arm that moves steadily needs a steady tool speed, and
    without it that speed can only come from a lasting force error.
    """
    def __init__(self, kp, kd, approach, smooth, ki=0.0):
        self.p = dict(kp=kp, kd=kd, approach=approach, smooth=smooth, ki=ki)
        self.reset()

    def reset(self):
        self.sum = 0.0

    def act(self, obs):
        f = obs[:, 0::FRAME] * 10                       # last 5 force readings, oldest first
        w = self.p["smooth"] ** np.arange(4, -1, -1)
        target = obs[:, -1] * 10
        err = target - (f * w).sum(1) / w.sum()
        trend = (f[:, -1] - f[:, 0]) / 4
        touching = f.min(1) > 1.0
        self.sum = np.where(touching, np.clip(self.sum + self.p["ki"] * (target - f[:, -1]), -0.5, 0.5), 0.0)
        a = -self.p["kp"] * err + self.p["kd"] * trend - self.sum
        return np.clip(np.where(f.max(1) < 1.0, -self.p["approach"], a), -1, 1)


def evaluate(controller, first, n, name="train"):
    env = make(n, name)
    obs = env.reset(list(range(first, first + n)))
    if hasattr(controller, "reset"):
        controller.reset()
    total, errs, touch = np.zeros(n), [], np.full(n, np.nan)
    for t in range(env.HORIZON):
        obs = env.step(controller.act(obs))
        total += env.reward
        touch = np.where(np.isnan(touch) & (env.peak > 0.5), (t + 1) * 0.02, touch)
        if t >= 50:                                     # after the first second
            errs.append(np.abs(env.force - env.target))
    err = np.mean(errs, axis=0)
    return dict(reward=total / env.HORIZON, err=err, peak=env.peak, touch=touch, ok=(err < 2.0) & (env.peak < env.LIMIT))


def summary(r):
    n, k = len(r["ok"]), int(r["ok"].sum())
    p, z = k / n, 1.96
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return dict(pass_pct=round(100 * p, 1), pass_95ci=[round(100 * (c - h), 1), round(100 * (c + h), 1)],
                mean_force_error_N=round(float(r["err"].mean()), 2), over_limit=int((r["peak"] >= 25).sum()),
                p99_peak_N=round(float(np.percentile(r["peak"], 99)), 1), mean_reward=round(float(r["reward"].mean()), 3),
                median_touch_s=round(float(np.nanmedian(r["touch"])), 2))
