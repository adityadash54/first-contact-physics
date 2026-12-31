"""Checks specific to the human-like arm: layout, HOME pose, and that the task runs on it."""
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from first_contact import TaskRange, VecPressEnv, arm
from first_contact.arm import build_mjcf, build_sim

H = arm.get("human")


def test_layout_is_human_like():
    links = H["links"]
    assert len(links) == 7
    # Three shoulder joints meet at one point, then elbow, forearm twist, and a two-joint wrist.
    assert links[1]["offset"] == [0, 0, 0] and links[2]["offset"] == [0, 0, 0]
    assert [l["axis"] for l in links] == [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]]
    assert 3.5 < sum(l["mass"] for l in links[2:]) < 4.5        # moving arm about as heavy as a human arm


def test_home_reaches_forward_with_the_tool_tilted_30_degrees():
    sim = build_sim(name="human")
    last = len(H["links"]) - 1
    tip = np.array(sim.point(last, H["tip"]))
    wrist = np.array(sim.point(last, [0, 0, 0]))
    np.testing.assert_allclose(tip, [0.6206, 0, 1.1014], atol=1e-3)
    np.testing.assert_allclose((tip - wrist) / np.linalg.norm(tip - wrist), [0.5, 0, -np.sqrt(0.75)], atol=1e-5)


def test_gravity_feed_forward_holds_home():
    sim = build_sim(name="human")
    n, home = len(H["home"]), H["home"]
    for _ in range(2000):
        sim.command(home, np.zeros(n), np.full(n, H["joint_kp"]), np.full(n, H["joint_kd"]),
                    sim.inverse_dynamics(np.zeros(n), np.zeros(n)))
    assert np.abs(sim.q - home).max() < 1e-9


def test_energy_is_conserved_without_damping():
    """The shoulder and wrist have joints sharing one point; a free swing must still conserve energy."""
    links = arm.spec("human")
    for l in links:
        l["damping"] = 0.0
    sim = build_sim(links, name="human")
    e0, drift, swing = sim.energy(), 0.0, 0.0
    for _ in range(100):
        sim.step(100)
        drift = max(drift, abs(sim.energy() - e0))
        swing = max(swing, np.abs(sim.q - H["home"]).max())
    assert np.isfinite(sim.q).all() and swing > 0.5                                     # it really swung
    assert drift < 5e-3 * e0                                                              # over 10 s


def test_task_runs_and_presses():
    r = TaskRange()
    r.joint_kp, r.joint_kd = H["joint_kp"], H["joint_kd"]
    e = VecPressEnv(build_sim(name="human"), 4, r)
    e.reset([1, 2, 3, 4])
    for _ in range(100):                          # 2 s pressing down at 40% speed
        obs = e.step(np.full(4, -0.4))
    assert np.isfinite(obs).all() and (e.peak > 1).all()


def test_mjcf_builds_with_and_without_scene():
    for scene in (None, ""):
        m = mujoco.MjModel.from_xml_string(build_mjcf(scene=scene, name="human"))
        assert m.nq == 7


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError):
        arm.get("octopus")
    env = dict(os.environ, ARM="octopus")
    r = subprocess.run([sys.executable, "-c", "import first_contact.arm"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "octopus" in r.stderr
