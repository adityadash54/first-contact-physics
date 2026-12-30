"""A stand-in for the physical robot: MuJoCo with hidden parameters, noisy sensors and delay.

It is NOT hardware. It plays the part of hardware so the sim-to-real tools can be tested where the
right answer is known. It takes the same `command(...)` call as first_contact.Sim, so a driver for a real
arm could replace it.
"""
import mujoco
import numpy as np

from .arm import HOME, TIP, add_payload, build_mjcf, spec


class StandInRobot:
    SUB = 5                                       # physics substeps per 1 ms control tick

    def __init__(self, seed=0, noise=1e-4, torque_noise=0.05, delay_ticks=2):
        rng = np.random.default_rng(seed)
        links = spec()
        for l in links:                           # reality is never what the CAD file says
            k = rng.uniform(0.88, 1.12)
            l["mass"] *= k
            l["inertia"] = [k * x for x in l["inertia"]]
            l["damping"] = rng.uniform(0.5, 2.5)
            l["friction"] = rng.uniform(0.3, 1.5)
        self.payload = 0.6
        add_payload(links, self.payload)
        self.truth = links
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(links, 1e-3 / self.SUB))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = HOME
        mujoco.mj_forward(self.model, self.data)
        self.noise, self.torque_noise, self.rng = noise, torque_noise, rng
        self.queue = [None] * delay_ticks
        self.tau = np.zeros(6)
        self.push = np.zeros(3)                   # outside force on the tool, N

    @property
    def q(self):
        return self.data.qpos + self.rng.normal(0, self.noise, 6)

    @property
    def v(self):
        return self.data.qvel + self.rng.normal(0, 10 * self.noise, 6)

    @property
    def torque(self):
        return self.tau + self.rng.normal(0, self.torque_noise, 6)

    @property
    def tip(self):
        return self.data.site("tip").xpos.copy()

    def command(self, q, v, kp, kd, ff):
        self.queue.append((q, v, kp, kd, ff))
        cmd = self.queue.pop(0)
        if cmd is None:
            cmd = (HOME, np.zeros(6), kp, kd, ff)
        q, v, kp, kd, ff = cmd
        self.tau = np.asarray(ff) + kp * (q - self.q) + kd * (v - self.v)
        self.data.ctrl[:] = self.tau
        self.data.xfrc_applied[-1, :3] = self.push
        r = self.data.site("tip").xpos - self.data.xipos[-1]
        self.data.xfrc_applied[-1, 3:] = np.cross(r, self.push)
        mujoco.mj_step(self.model, self.data, self.SUB)
