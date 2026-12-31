"""Can the engine keep a 1 kHz deadline while the arm presses on a surface?"""
import os

import numpy as np

from first_contact.arm import HOME, LAST, N, TIP, TIP_RADIUS, build_sim
from common import KD, KP, save

sim = build_sim()
z = sim.point(LAST, TIP)[2]
sim.add_plane([0, 0, z - TIP_RADIUS + 0.01], [0, 0, 1], mu=0.6, k=2e4, d=200)
for i in range(N):
    sim.set_link(i, friction=0.5)
r = sim.run_realtime(HOME, KP, KD, 60.0, spin_us=300)
c, l = np.array(r["compute_us"]), np.array(r["late_us"])
pct = lambda a: {k: round(float(np.percentile(a, p)), 2) for k, p in (("median", 50), ("p99", 99), ("p99_9", 99.9), ("max", 100))}
save("realtime", dict(rate_hz=1000, simulated_s=r["sim_s"], wall_s=round(r["wall_s"], 3), steps=len(c),
                      missed_deadlines=r["missed"], compute_us=pct(c), start_late_us=pct(l),
                      in_contact=len(sim.contacts()) > 0, cpu_cores=os.cpu_count()))
