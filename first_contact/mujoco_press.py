"""The forearm task again, with MuJoCo doing ALL the physics, contact included.

Same scenarios, same controllers, a different engine. If a policy only works because of some quirk
of our own solver, it fails here. MuJoCo's contact is set so that force = k * depth + d * speed, the
same skin model, but its equations, solver and time step (0.25 ms) are its own.
"""
from collections import deque

import mujoco
import numpy as np

from .arm import HOME, JOINT_KD, JOINT_KP, LAST, N, TIP, TIP_RADIUS, build_mjcf, build_sim

KP, KD, MAX_SPEED = np.full(N, JOINT_KP), np.full(N, JOINT_KD), 0.10
SUB, IMP = 4, 0.05


class MujocoArm:
    def __init__(self, links, skin, sway, omega, phase):
        self.skin, self.sway, self.omega, self.phase, self.time = skin, sway, omega, phase, 0.0
        a, b = np.array(skin["a"]), np.array(skin["b"])
        self.home = (a + b) / 2
        half = (b - a)[1] / 2
        links = [dict(l, offset=n["offset"], axis=n["axis"]) for l, n in zip(links, _nominal())]
        c = f'friction="{skin["mu"]} 0 0" condim="3" solimp="{IMP} {IMP} .001" priority="1" solref="-1 -1"'
        arm = (f'<body name="forearm" pos="{self.home[0]} 0 {self.home[2]}" gravcomp="1"><joint name="sway" type="slide" axis="0 0 1"/><inertial pos="0 0 0" mass="1e5" diaginertia="1e3 1e3 1e3"/>'
               f'<geom name="skin" type="capsule" fromto="0 {-half} 0 0 {half} 0" size="{skin["radius"]}" {c}/></body>')
        xml = build_mjcf(links, 1e-3 / SUB, scene=arm)
        xml = xml.replace('<flag contact="disable"/>', "").replace('integrator="implicitfast"', 'integrator="implicitfast" cone="elliptic"')
        xml = xml.replace('<site name="tip"', f'<geom name="tool" type="sphere" pos="0 0 {TIP[2]}" size="{TIP_RADIUS}" mass="0"/><site name="tip"')
        self.m = mujoco.MjModel.from_xml_string(xml)
        for g in range(self.m.ngeom):                   # only the tool tip and the skin may touch
            on = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) in ("tool", "skin")
            self.m.geom_contype[g] = self.m.geom_conaffinity[g] = int(on)
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:N] = HOME
        self.g = self.m.geom("skin").id
        # MuJoCo's contact force is (aref - a) / R. Choose aref so that this equals k * depth + d * speed.
        inv = self.m.body_invweight0[self.m.body(f"l{LAST}").id, 0] + self.m.body_invweight0[self.m.body("forearm").id, 0]
        self.R = (1 - IMP) / IMP * inv
        self._set_skin(0.0)
        mujoco.mj_forward(self.m, self.d)
        self.force = self.depth = 0.0

    def _set_skin(self, depth):
        k = self.skin["k"] + self.skin["k2"] * depth
        self.m.geom_solref[self.g] = [-k * IMP * self.R, -self.skin["d"] * IMP * self.R]

    @property
    def q(self): return self.d.qpos[:N].copy()

    @property
    def v(self): return self.d.qvel[:N].copy()

    def step(self, tau):
        self.d.ctrl[:] = tau
        for _ in range(SUB):
            w = self.omega * self.time + self.phase
            self.d.qpos[N] = self.sway * (np.sin(w) - np.sin(self.phase))
            self.d.qvel[N] = self.sway * self.omega * np.cos(w)
            self._set_skin(self.depth)
            mujoco.mj_step(self.m, self.d)
            self.time += self.m.opt.timestep
            self.force = self.depth = 0.0
            for i in range(self.d.ncon):
                f = np.zeros(6); mujoco.mj_contactForce(self.m, self.d, i, f)
                self.force += f[0]; self.depth = max(self.depth, -self.d.contact[i].dist)


class OwnArm:
    """Our engine behind the same three calls, to check that this file reproduces the C++ task."""
    def __init__(self, sim, sway, omega, phase):
        self.s, self.sway, self.omega, self.phase = sim, sway, omega, phase
        self.force = 0.0

    q = property(lambda self: self.s.q.copy())
    v = property(lambda self: self.s.v.copy())

    def step(self, tau):
        self.s.set_surface_velocity(0, [0, 0, self.sway * self.omega * np.cos(self.omega * self.s.time + self.phase)])
        self.s.tau = tau
        self.s.step()
        self.force = sum(float(np.dot(c["force"], c["normal"])) for c in self.s.contacts())


def _nominal():
    from .arm import ARM
    return ARM


def run(arm, controller, target, delay, noise=0.3, seed=0, horizon=200, cap=1.0, retreat=1e9):
    """One episode. Returns the force every millisecond. Mirrors PressEnv in src/env.hpp."""
    rng = np.random.default_rng(seed)
    belief, look = build_sim(), build_sim()
    zero = np.zeros(N)

    def tip():
        look.q = arm.q
        return look.point(LAST, TIP)[2]
    qref = arm.q; zref = z0 = tip()
    readings = deque([0.0] * (delay + 1), maxlen=delay + 1)
    obs, last, trace = np.zeros((1, 30)), 0.0, []

    def observe():
        look.q = arm.q
        eps, q = 1e-6, arm.q
        look.q = q + eps * arm.v; up = look.point(LAST, TIP)[2]
        look.q = q - eps * arm.v; vz = (up - look.point(LAST, TIP)[2]) / (2 * eps)
        f = readings[0] + noise * rng.normal()
        obs[0, :-6] = obs[0, 6:].copy()
        obs[0, -6:] = [f / 10, (target - f) / 10, vz / 0.1 + 0.02 * (noise > 0) * rng.normal(), (zref - tip()) / 0.02, last, target / 10]
    for _ in range(5):
        observe()
    for _ in range(horizon):
        a = float(controller.act(obs)[0])
        if obs[0, 0::6].max() * 10 < 1.0:              # the same safety layer as src/env.hpp
            a = max(a, -cap)
        if obs[0, -6] * 10 > retreat:
            a = 1.0
        for _ in range(20):
            vz, z = a * MAX_SPEED, tip()
            nxt = zref + vz * 1e-3
            if (nxt < z - 0.08 and vz < 0) or (nxt > z + 0.08 and vz > 0) or (zref > z0 and vz > 0):
                vz = 0.0
            belief.q = qref
            qd = belief.tool_velocity([0, 0, vz])
            qref = qref + 1e-3 * qd; zref += vz * 1e-3
            belief.q = arm.q
            arm.step(belief.inverse_dynamics(zero, zero) + KP * (qref - arm.q) + KD * (qd - arm.v))
            readings.append(arm.force); trace.append(arm.force)
        last = a
        observe()
    return np.array(trace)
