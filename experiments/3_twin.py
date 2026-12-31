"""Someone pushes the robot. Does the running simulation follow, with late 100 Hz measurements?"""
import numpy as np

from first_contact.arm import LAST, TIP, build_sim
from first_contact.robot import StandInRobot
from first_contact.twin import Twin
from common import Policy, save, wave

LATENCY = 20                                       # ms


def run(gain, latency_aware=True):
    robot, twin, policy = StandInRobot(0), Twin(build_sim(), gain, gain), Policy()
    err, inbox = [], []
    for k in range(10000):
        cmd = policy(*wave(300, k * 1e-3))
        robot.push = np.array([0, 40.0, 0]) if 4000 <= k < 6000 else np.zeros(3)
        robot.command(*cmd); twin.command(*cmd)
        if gain and k % 10 == 0:
            inbox.append((twin.tick, robot.q, robot.v))
        while inbox and inbox[0][0] <= twin.tick - LATENCY:
            tick, q, v = inbox.pop(0)
            twin.measurement(tick if latency_aware else twin.tick, q, v)
        err.append(1000 * np.linalg.norm(np.array(twin.sim.point(LAST, TIP)) - robot.tip))
    return np.array(err)


out = {}
for name, args in (("free_running", (0,)), ("synced_ignoring_delay", (0.5, False)), ("synced", (0.5, True))):
    e = run(*args)
    out[name] = dict(tip_error_mm_rms=round(float(np.sqrt(np.mean(e**2))), 2), tip_error_mm_max=round(float(e.max()), 2))
save("twin", dict(measurement_hz=100, latency_ms=LATENCY, push_N=40, **out))
