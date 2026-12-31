"""Measure the sim-to-robot gap, identify parameters, measure the gap again on NEW motion."""
import numpy as np

from first_contact import sysid
from first_contact.arm import HOME, LAST, N, TIP, build_sim
from first_contact.robot import StandInRobot
from common import Policy, save, wave


def record(body, seed, seconds, delay=0):
    policy, q, tau, tip = Policy(), [], [], []
    first = policy(HOME, np.zeros(N))
    queue = [first] * delay                       # commands still travelling to the arm
    for k in range(int(seconds * 1000)):
        queue.append(policy(*wave(seed, k * 1e-3)))
        body.command(*queue.pop(0))               # identical call for simulator and robot
        robot = isinstance(body, StandInRobot)
        q.append(body.q); tau.append(body.torque if robot else body.tau)
        tip.append(body.tip if robot else body.point(LAST, TIP))
    return map(np.array, (q, tau, tip))


runs, rms = [], lambda x: float(np.sqrt(np.mean(np.sum(x**2, axis=-1))))
for seed in range(5):                             # five different hidden robots
    robot = StandInRobot(seed)
    q, tau, _ = record(robot, 100 + seed, 30)
    p = sysid.fit(q, tau)
    robot = StandInRobot(seed)
    _, tau_r, tip_r = record(robot, 200 + seed, 15)      # held-out path
    row = dict(robot=seed)
    for name, links, delay in (("before", None, 0), ("after", sysid.apply(p), 0), ("after_plus_delay", sysid.apply(p), 2)):
        _, tau_s, tip_s = record(build_sim(links), 200 + seed, 15, delay)
        row[f"tip_gap_mm_{name}"] = round(1000 * rms(tip_s - tip_r), 3)
        row[f"torque_gap_Nm_{name}"] = round(rms(tau_s - tau_r), 3)
    row["payload_true_kg"], row["payload_found_kg"] = robot.payload, round(float(p["payload"]), 3)
    row["friction_max_error_Nm"] = round(float(np.abs(p["friction"] - [l["friction"] for l in robot.truth]).max()), 3)
    row["damping_max_error"] = round(float(np.abs(p["damping"] - [l["damping"] for l in robot.truth]).max()), 3)
    runs.append(row)
mean = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in runs[0] if "gap" in k}
save("gap", dict(mean=mean, robots=runs))
