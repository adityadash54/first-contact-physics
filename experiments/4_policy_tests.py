"""Gate a new policy: 2000 randomised scenarios of touching a soft, forearm-like capsule."""
import os
import time

import numpy as np

from first_contact import press_batch
from first_contact.arm import LAST, PRESS_GAINS, TIP, TIP_RADIUS, add_payload, build_sim, spec
from common import save

LIMIT = 25.0        # N, chosen for the demo; not a safety standard
N, SECONDS = 2000, 3.0
rng = np.random.default_rng(7)
nominal = build_sim()
z = nominal.point(LAST, TIP)[2] - TIP_RADIUS
x = nominal.point(LAST, TIP)[0]
robots, latency, info = [], [], []
for _ in range(N):
    links = spec()
    for l in links:
        k = rng.uniform(0.9, 1.1)
        l.update(mass=l["mass"] * k, inertia=[k * a for a in l["inertia"]], damping=rng.uniform(0.5, 2.5), friction=rng.uniform(0, 1.5))
    payload, stiff, height, late = rng.uniform(0, 0.5), 10 ** rng.uniform(2.7, 4), rng.uniform(-0.02, 0.02), int(rng.integers(0, 11))
    sim = build_sim(add_payload(links, payload))
    top = z - 0.05 + height
    sim.add_capsule([x, -0.15, top - 0.04], [x, 0.15, top - 0.04], 0.04, mu=rng.uniform(0.2, 0.9), k=stiff, d=0.01 * stiff)
    robots.append(sim); latency.append(late); info.append((payload, stiff, height, late))
info = np.array(info)


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


out = dict(scenarios=N, force_limit_N=LIMIT, threads=os.cpu_count())
for name, kp, kd in PRESS_GAINS:        # joint stiffness, N m/rad: stiff, medium, soft
    t = time.perf_counter()
    res = press_batch(robots, nominal, kp, kd, 0.05, 0.08, SECONDS, latency, os.cpu_count())
    wall = time.perf_counter() - t
    peak = np.array([r.peak_force for r in res]); touched = np.array([r.touched for r in res]); ok = np.array([r.ok for r in res])
    good = ok & touched & (peak < LIMIT)
    out[name] = dict(kp=kp, pass_pct=round(100 * good.mean(), 1), pass_95ci=wilson(int(good.sum()), N),
                     failed_too_hard=int((ok & (peak >= LIMIT)).sum()), failed_never_touched=int((ok & ~touched).sum()),
                     failed_unstable=int((~ok).sum()), median_peak_N=round(float(np.median(peak[ok])), 1),
                     steps_per_s=int(N * SECONDS * 1000 / wall), times_real_time=int(N * SECONDS / wall))
save("policy_tests", out)
