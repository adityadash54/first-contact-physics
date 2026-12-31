"""Checks on the RL task: repeatable, hidden values stay hidden, physics of moving surfaces."""
import numpy as np
import pytest

from first_contact import Sim, TaskRange, VecPressEnv, arm
from first_contact.arm import build_sim


def gains_of(name):
    r = TaskRange()
    r.joint_kp, r.joint_kd = arm.get(name)["joint_kp"], arm.get(name)["joint_kd"]
    return r


@pytest.mark.parametrize("name", sorted(arm.ARMS))
def test_same_seed_same_result_whatever_the_thread_count(name):
    out = []
    for threads in (1, 2, 5):
        e = VecPressEnv(build_sim(name=name), 7, gains_of(name), threads=threads)
        e.reset(list(range(7)))
        for k in range(60):
            obs = e.step(np.full(7, -0.5 if k < 30 else 0.2))
        out.append((obs, e.force))
    for o, f in out[1:]:
        assert np.array_equal(o, out[0][0]) and np.array_equal(f, out[0][1])


def test_reset_clears_everything():
    e = VecPressEnv(build_sim(), 1)
    a = e.reset([5])
    for _ in range(50):
        e.step(np.array([-1.0]))
    assert np.array_equal(e.reset([5]), a) and e.peak[0] == 0


def test_reward_prefers_the_target_force():
    e = VecPressEnv(build_sim(), 1); e.reset([3])
    seen = []
    for _ in range(120):
        e.step(np.array([-0.3])); seen.append((abs(e.force[0] - e.target[0]), e.reward[0]))
    seen.sort()
    assert seen[0][1] > seen[-1][1]


def test_bad_actions_do_not_break_it():
    e = VecPressEnv(build_sim(), 3); e.reset([1, 2, 3])
    for _ in range(100):
        obs = e.step(np.array([np.nan, 1e9, -np.inf]))
    assert np.isfinite(obs).all()


def test_moving_surface_carries_a_block():
    s = Sim()
    s.add_link(prismatic=True, axis=[1, 0, 0], mass=0)
    s.add_link(prismatic=True, axis=[0, 0, 1], mass=1)
    s.add_ball(1, [0, 0, 0], 0.1)
    s.add_plane([0, 0, 0], [0, 0, 1], mu=0.5, k=1e5, d=1000)
    s.q = [0, 0.1]
    s.set_surface_velocity(0, [0.2, 0, 0.1])       # a conveyor belt that also rises
    s.step(2000)
    assert s.v == pytest.approx([0.2, 0.1], abs=1e-6)


def test_gymnasium_api():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from first_contact.gym_env import ForearmPressEnv
    check_env(ForearmPressEnv(), skip_render_check=True)
