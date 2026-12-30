"""A generic 6-joint arm, described once and built twice: in first_contact and in MuJoCo.

The arm is invented (about 1 m reach, 15 kg). It is not a model of any commercial robot.
"""
import copy

import numpy as np

from ._core import Sim

# name, offset from parent, axis, mass, com, inertia about com, torque limit
ARM = [
    dict(offset=[0, 0, 0.15], axis=[0, 0, 1], mass=4.0, com=[0, 0, 0.07], inertia=[0.020, 0.020, 0.010], tau_max=150),
    dict(offset=[0, 0, 0.15], axis=[0, 1, 0], mass=4.5, com=[0, 0, 0.20], inertia=[0.070, 0.070, 0.008], tau_max=150),
    dict(offset=[0, 0, 0.42], axis=[0, 1, 0], mass=3.0, com=[0, 0, 0.17], inertia=[0.035, 0.035, 0.005], tau_max=100),
    dict(offset=[0, 0, 0.38], axis=[0, 1, 0], mass=1.3, com=[0, 0, 0.04], inertia=[0.003, 0.003, 0.002], tau_max=40),
    dict(offset=[0, 0, 0.09], axis=[0, 0, 1], mass=1.2, com=[0, 0.02, 0.03], inertia=[0.002, 0.002, 0.002], tau_max=40),
    dict(offset=[0, 0, 0.08], axis=[0, 1, 0], mass=0.8, com=[0, 0, 0.05], inertia=[0.001, 0.001, 0.001], tau_max=40),
]
for _l in ARM:
    _l.update(damping=1.0, friction=0.0, armature=0.05)

TIP = [0.0, 0.0, 0.14]   # tool tip in the last link's frame
TIP_RADIUS = 0.015
HOME = np.array([0.0, 0.55, 1.35, 1.2416, 0.0, 0.0])   # tool points straight down


def spec():
    return copy.deepcopy(ARM)


def add_payload(links, mass, com=(0, 0, 0.10)):
    """Bolt a point mass to the last link (a tool the model may not know about)."""
    last = links[-1]
    m0, c0 = last["mass"], np.array(last["com"], float)
    c1 = np.array(com, float)
    m = m0 + mass
    c = (m0 * c0 + mass * c1) / m
    inertia = np.array(last["inertia"], float)
    for mi, ci in ((m0, c0), (mass, c1)):
        d = ci - c
        inertia += mi * (d @ d - d**2)      # d lies on one axis here, so inertia stays diagonal
    last.update(mass=m, com=c.tolist(), inertia=inertia.tolist())
    return links


def build_sim(links=None, dt=1e-3):
    sim = Sim()
    sim.dt = dt
    for link in links or ARM:
        sim.add_link(**link)
    sim.add_ball(len(links or ARM) - 1, TIP, TIP_RADIUS)
    sim.q = HOME
    return sim


def build_mjcf(links=None, dt=1e-3, integrator="implicitfast", scene=None):
    """The same arm as MuJoCo XML, with contacts off. `scene` adds visible shapes plus that XML, for drawing only."""
    s = lambda a: " ".join(f"{x:.10g}" for x in a)
    xml, close = "", ""
    for i, l in enumerate(links or ARM):
        xml += (f'<body name="l{i}" pos="{s(l["offset"])}">'
                f'<joint name="j{i}" type="hinge" axis="{s(l["axis"])}" damping="{l["damping"]}" '
                f'frictionloss="{l["friction"]}" armature="{l["armature"]}"/>'
                f'<inertial pos="{s(l["com"])}" mass="{l["mass"]}" diaginertia="{s(l["inertia"])}"/>')
        if scene is not None:
            end = ARM[i + 1]["offset"] if i + 1 < len(ARM) else TIP
            size = TIP_RADIUS if i + 1 == len(ARM) else 0.055 - 0.006 * i
            xml += f'<geom type="capsule" fromto="0 0 0 {s(end)}" size="{size}" mass="0" rgba="{".85 .87 .9 1" if i % 2 else ".25 .45 .75 1"}"/>'
        close += "</body>"
    act = "".join(f'<motor joint="j{i}"/>' for i in range(len(links or ARM)))
    return (f'<mujoco><option timestep="{dt}" gravity="0 0 -9.81" integrator="{integrator}">'
            f'<flag contact="disable"/></option><compiler angle="radian" inertiafromgeom="false"/><worldbody>{xml}'
            f'<site name="tip" pos="{s(TIP)}"/>{close}{scene or ''}</worldbody><actuator>{act}</actuator></mujoco>')
