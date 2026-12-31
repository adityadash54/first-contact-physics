"""Robot arms, each described once and built twice: in first_contact and in MuJoCo.

Both arms are invented. Neither is a model of a commercial robot.

- "industrial" (default): 6 joints, about 1 m reach, 15 kg. A base twist and three parallel pitch
  joints, like a factory or collaborative arm, reaching up and over from a pedestal.
- "human": 7 joints laid out like a human arm, on a fixed shoulder 1.35 m up. Three
  shoulder joints meet at one point (forward/back, out to the side, upper-arm twist), then the elbow,
  forearm twist and two wrist joints. Upper arm 0.30 m, forearm 0.28 m, hand 0.17 m, 4.65 kg.

Pick one with the ARM environment variable, e.g. `ARM=human python experiments/8_compare.py`.
Functions take `name=` to build a specific arm regardless of ARM.

In both arms q = 0 points every link straight up, and each link's +z axis runs towards the tip.
"""
import copy
import os

import numpy as np

from ._core import Sim


def _links(rows):
    """(offset from parent, axis, mass, com, inertia about com, torque limit) per joint."""
    links = [dict(offset=o, axis=a, mass=m, com=c, inertia=i, tau_max=t) for o, a, m, c, i, t in rows]
    for l in links:
        l.update(damping=1.0, friction=0.0, armature=0.05)
    return links


ARMS = {
    "industrial": dict(
        links=_links([
            ([0, 0, 0.15], [0, 0, 1], 4.0, [0, 0, 0.07], [0.020, 0.020, 0.010], 150),     # base twist
            ([0, 0, 0.15], [0, 1, 0], 4.5, [0, 0, 0.20], [0.070, 0.070, 0.008], 150),     # shoulder
            ([0, 0, 0.42], [0, 1, 0], 3.0, [0, 0, 0.17], [0.035, 0.035, 0.005], 100),     # elbow
            ([0, 0, 0.38], [0, 1, 0], 1.3, [0, 0, 0.04], [0.003, 0.003, 0.002], 40),      # wrist bend
            ([0, 0, 0.09], [0, 0, 1], 1.2, [0, 0.02, 0.03], [0.002, 0.002, 0.002], 40),   # wrist twist
            ([0, 0, 0.08], [0, 1, 0], 0.8, [0, 0, 0.05], [0.001, 0.001, 0.001], 40),      # wrist bend
        ]),
        tip=[0.0, 0.0, 0.14], tip_radius=0.015,
        home=np.array([0.0, 0.55, 1.35, 1.2416, 0.0, 0.0]),          # tool points straight down
        kp=np.array([400, 400, 300, 120, 60, 60.0]), kd=np.array([40, 40, 30, 10, 5, 5.0]),   # experiments 1-3
        joint_kp=200.0, joint_kd=35.0,                                # low-level gains in the RL task
        press_gains=(("stiff", 600, 60), ("medium", 200, 35), ("soft", 60, 20)),             # experiment 4
        draw_radii=[0.055 - 0.006 * i for i in range(5)] + [0.015],
        camera='<camera name="side" pos="0.55 -1.75 0.75" xyaxes="1 0 0 0 0.15 1"/>',
        backdrop="",
    ),
    "human": dict(
        links=_links([
            ([0, 0, 1.35], [0, 1, 0], 0.4, [0, 0, 0], [0.0008, 0.0008, 0.0008], 80),      # shoulder forward/back
            ([0, 0, 0], [1, 0, 0], 0.4, [0, 0, 0], [0.0008, 0.0008, 0.0008], 80),         # shoulder out to the side
            ([0, 0, 0], [0, 0, 1], 1.8, [0, 0, 0.13], [0.013, 0.013, 0.002], 40),         # upper-arm twist + upper arm
            ([0, 0, 0.30], [0, -1, 0], 1.1, [0, 0, 0.12], [0.006, 0.006, 0.001], 50),     # elbow (+ = bend) + forearm
            ([0, 0, 0.25], [0, 0, 1], 0.3, [0, 0, 0.02], [0.0003, 0.0003, 0.0003], 20),   # forearm twist
            ([0, 0, 0.03], [0, 1, 0], 0.2, [0, 0, 0.01], [0.0002, 0.0002, 0.0002], 20),   # wrist up/down
            ([0, 0, 0], [1, 0, 0], 0.45, [0, 0, 0.07], [0.0012, 0.0012, 0.0004], 20),     # wrist side to side + hand
        ]),
        tip=[0.0, 0.0, 0.17], tip_radius=0.015,
        # Reaching forward: upper arm 60 deg forward of hanging, elbow bent 40 deg, wrist bent 70 deg, so the
        # tool points down and 30 deg forward. With the hand pointing straight down (wrist right above the pad),
        # pad friction wedged the arm and constant-speed presses reached 200 N; this pose avoids that.
        home=np.array([2.094395, 0.0, 0.0, 0.698132, 0.0, 1.22173, 0.0]),
        kp=np.array([400, 400, 120, 300, 60, 60, 60.0]), kd=np.array([40, 40, 10, 30, 5, 5, 5.0]),
        # Gains chosen so the tool is as stiff vertically as the industrial arm's at HOME (430 N/m); kd scaled by
        # sqrt(kp). experiments/12_joint_gains.py compares this with 200/35 and with a much softer 90/24.
        joint_kp=225.0, joint_kd=37.0,
        press_gains=(("stiff", 675, 64), ("medium", 225, 37), ("soft", 68, 21)),
        draw_radii=[0.05, 0.05, 0.045, 0.04, 0.032, 0.03, 0.015],
        camera='<camera name="side" pos="0.35 -1.75 1.41" xyaxes="1 0 0 0 0.15 1"/>',
        backdrop=('<geom type="box" pos="-0.03 0.22 1.12" size="0.1 0.17 0.3" rgba=".8 .82 .86 1" contype="0" conaffinity="0"/>'
                  '<geom type="sphere" pos="-0.03 0.22 1.6" size="0.1" rgba=".8 .82 .86 1" contype="0" conaffinity="0"/>'),
    ),
}

NAME = os.environ.get("ARM", "industrial")
if NAME not in ARMS:
    raise ValueError(f"ARM={NAME!r}: choose one of {sorted(ARMS)}")
_A = ARMS[NAME]
ARM, TIP, TIP_RADIUS, HOME = _A["links"], _A["tip"], _A["tip_radius"], _A["home"]
N, LAST = len(ARM), len(ARM) - 1                 # number of joints, index of the link carrying the tool
KP, KD = _A["kp"], _A["kd"]
JOINT_KP, JOINT_KD = _A["joint_kp"], _A["joint_kd"]
PRESS_GAINS, CAMERA, BACKDROP = _A["press_gains"], _A["camera"], _A["backdrop"]


def get(name=None):
    """Everything about one arm (default: the one picked by ARM)."""
    if name is not None and name not in ARMS:
        raise ValueError(f"unknown arm {name!r}: choose one of {sorted(ARMS)}")
    return ARMS[name or NAME]


def spec(name=None):
    return copy.deepcopy(get(name)["links"])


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


def build_sim(links=None, dt=1e-3, name=None):
    a = get(name)
    links = links or a["links"]
    sim = Sim()
    sim.dt = dt
    for link in links:
        sim.add_link(**link)
    sim.add_ball(len(links) - 1, a["tip"], a["tip_radius"])
    sim.q = a["home"]
    return sim


def build_mjcf(links=None, dt=1e-3, integrator="implicitfast", scene=None, name=None):
    """The same arm as MuJoCo XML, with contacts off. `scene` adds visible shapes plus that XML, for drawing only."""
    a = get(name)
    nominal = a["links"]
    s = lambda v: " ".join(f"{x:.10g}" for x in v)
    xml, close = "", ""
    for i, l in enumerate(links or nominal):
        xml += (f'<body name="l{i}" pos="{s(l["offset"])}">'
                f'<joint name="j{i}" type="hinge" axis="{s(l["axis"])}" damping="{l["damping"]}" '
                f'frictionloss="{l["friction"]}" armature="{l["armature"]}"/>'
                f'<inertial pos="{s(l["com"])}" mass="{l["mass"]}" diaginertia="{s(l["inertia"])}"/>')
        if scene is not None:
            end = nominal[i + 1]["offset"] if i + 1 < len(nominal) else a["tip"]
            size, rgba = a["draw_radii"][i], ".85 .87 .9 1" if i % 2 else ".25 .45 .75 1"
            if any(end):
                xml += f'<geom type="capsule" fromto="0 0 0 {s(end)}" size="{size}" mass="0" rgba="{rgba}"/>'
            else:                                # joints that share a point (shoulder, wrist): draw a ball
                xml += f'<geom type="sphere" size="{size}" mass="0" rgba="{rgba}"/>'
        close += "</body>"
    act = "".join(f'<motor joint="j{i}"/>' for i in range(len(links or nominal)))
    return (f'<mujoco><option timestep="{dt}" gravity="0 0 -9.81" integrator="{integrator}">'
            f'<flag contact="disable"/></option><compiler angle="radian" inertiafromgeom="false"/><worldbody>{xml}'
            f'<site name="tip" pos="{s(a["tip"])}"/>{close}{scene or ''}</worldbody><actuator>{act}</actuator></mujoco>')
