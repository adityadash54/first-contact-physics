"""Physics checks. Each one compares the engine with MuJoCo or with an answer known exactly."""
import mujoco
import numpy as np
import pytest

from first_contact import Sim, arm
from first_contact.arm import add_payload, build_mjcf, build_sim, spec

G = 9.81
ARMS = sorted(arm.ARMS)


def mj(links=None, dt=1e-3, name=None):
    m = mujoco.MjModel.from_xml_string(build_mjcf(links, dt, name=name))
    return m, mujoco.MjData(m)


@pytest.mark.parametrize("name", ARMS)
def test_mass_matrix_and_bias_match_mujoco(name):
    rng = np.random.default_rng(0)
    links = add_payload(spec(name), 0.7)
    sim = build_sim(links, name=name)
    m, d = mj(links, name=name)
    n = len(links)
    full = np.zeros((n, n))
    for _ in range(200):
        q, v = rng.uniform(-3, 3, n), rng.uniform(-3, 3, n)
        sim.q, sim.v = q, v
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(m, d)
        for i in range(n):                       # M column by column: M @ e_i
            e = np.zeros(n); e[i] = 1
            mujoco.mj_mulM(m, d, full[i], e)
        np.testing.assert_allclose(sim.mass_matrix(), full, atol=1e-9)
        np.testing.assert_allclose(sim.inverse_dynamics(v, np.zeros(n)), d.qfrc_bias, atol=1e-9)


# Torque pattern per arm: sines plus a constant push, sized to each arm's motors.
DRIVE = {"industrial": (8.0, [.5, .7, .9, 1.1, 1.3, 1.5], [0, 0, 20, 5, 0, 0]),
         "human": (2.0, [.5, .7, .9, 1.1, 1.3, 1.5, 1.7], [3, 0, 0, 2, 0, 0, 0])}


@pytest.mark.parametrize("name", ARMS)
def test_trajectory_matches_mujoco(name):
    home = arm.get(name)["home"]
    amp, freq, push = DRIVE[name]
    sim = build_sim(name=name)
    m, d = mj(name=name)
    d.qpos[:] = home
    for k in range(2000):
        tau = amp * np.sin(2 * np.pi * np.array(freq) * k * 1e-3) + np.array(push, float)
        sim.tau, d.ctrl[:] = tau, tau
        sim.step(); mujoco.mj_step(m, d)
    assert np.abs(sim.q - home).max() > 1         # it really moved
    assert np.abs(sim.q - d.qpos).max() < 1e-9    # same step equations, two separate implementations


def pendulum(dt):
    s = Sim(); s.dt = dt
    s.add_link(axis=[0, 1, 0], mass=1, com=[0, 0, -1], inertia=[1e-9] * 3)
    s.q = [0.5]
    return s


def test_energy_does_not_drift():
    s = pendulum(1e-3)
    e0 = s.energy()
    e = []
    for _ in range(600):
        s.step(100); e.append(s.energy())
    assert np.abs(np.array(e) - e0).max() < 5e-3 * G   # 60 s, no damping


def test_integrator_is_first_order():
    def end(dt):
        s = pendulum(dt); s.step(round(1 / dt)); return s.q[0]
    ref = end(1e-5)
    ratio = abs(end(2e-3) - ref) / abs(end(1e-3) - ref)
    assert 1.8 < ratio < 2.3


def block(slope_deg, mu, k=1e6, d=2000):
    """A 1 kg sphere that can slide along x and z, on a plane, with gravity tilted."""
    s = Sim()
    s.add_link(prismatic=True, axis=[1, 0, 0], mass=0)
    s.add_link(prismatic=True, axis=[0, 0, 1], mass=1)
    s.add_ball(1, [0, 0, 0], 0.1)
    s.add_plane([0, 0, 0], [0, 0, 1], mu=mu, k=k, d=d)
    a = np.radians(slope_deg)
    s.gravity = [G * np.sin(a), 0, -G * np.cos(a)]
    s.q = [0, 0.1]
    return s


def test_block_sticks_below_friction_angle():
    s = block(20, 0.5)            # tan 20 = 0.36 < 0.5
    s.step(2000)
    assert abs(s.v[0]) < 1e-6 and abs(s.q[0]) < 1e-3


def test_block_slides_at_the_right_acceleration():
    s = block(40, 0.5)            # tan 40 = 0.84 > 0.5
    s.step(500); v0 = s.v[0]; s.step(1000)
    a = np.radians(40)
    assert s.v[0] - v0 == pytest.approx(G * (np.sin(a) - 0.5 * np.cos(a)), rel=1e-3)


def test_soft_contact_rests_at_f_over_k():
    s = block(0, 0.5, k=2000, d=40)
    s.step(5000)
    c = s.contacts()[0]
    assert c["force"][2] == pytest.approx(G, rel=1e-6)
    assert c["depth"] == pytest.approx(G / 2000, rel=1e-6)


def test_stiffening_skin_rests_where_it_should():
    s = block(0, 0.5, k=300, d=20)
    s.set_surface(0, 0.5, 300, 20, 40000)
    s.step(8000)
    depth = (-300 + np.sqrt(300**2 + 4 * 40000 * G)) / (2 * 40000)     # solves k x + k2 x^2 = m g
    assert s.contacts()[0]["depth"] == pytest.approx(depth, rel=1e-6)


def test_stiff_contact_is_stable_at_1khz():
    s = block(0, 0.5, k=1e8, d=1e4)
    s.q = [0, 0.3]                # drop from 20 cm
    s.step(5000)
    assert abs(s.v[1]) < 1e-6 and s.contacts()[0]["force"][2] == pytest.approx(G, rel=1e-3)


def test_dry_joint_friction_holds_then_slips():
    for tau, moves in ((0.9, False), (1.1, True)):
        s = Sim(); s.gravity = [0, 0, 0]
        s.add_link(mass=1, inertia=[1, 1, 1], friction=1.0)
        s.tau = [tau]; s.step(1000)
        assert s.v[0] == pytest.approx(0.1 if moves else 0.0, abs=1e-9)


def test_joint_limit():
    s = Sim()
    s.add_link(axis=[0, 1, 0], mass=1, com=[0, 0, -1], lo=-0.2, hi=0.2)
    s.q = [0.19]; s.v = [3.0]
    qs = []
    for _ in range(2000):
        s.step(); qs.append(s.q[0])
    assert max(qs) < 0.2 + 1e-9 and min(qs) > -0.2 - 1e-9


def point_jacobian(sim, link, p):
    """d(world position of the material point at p)/dq, by central differences on a copy of sim."""
    probe = sim.copy()
    o = np.array(probe.point(link, [0, 0, 0]))
    R = np.column_stack([np.array(probe.point(link, e.tolist())) - o for e in np.eye(3)])
    local = (R.T @ (np.asarray(p) - o)).tolist()
    q0, eps = np.array(probe.q), 1e-6
    J = np.zeros((3, len(q0)))
    for j in range(len(q0)):
        dq = np.zeros(len(q0)); dq[j] = eps
        probe.q = q0 + dq; plus = np.array(probe.point(link, local))
        probe.q = q0 - dq; minus = np.array(probe.point(link, local))
        J[:, j] = (plus - minus) / (2 * eps)
    return J


@pytest.mark.parametrize("name", ARMS)
def test_pressing_arm_is_in_force_balance(name):
    """At rest, motor torque beyond gravity must equal the torque the contact force puts on each joint."""
    a = arm.get(name)
    sim, home, last = build_sim(name=name), a["home"], len(a["links"]) - 1
    tip = np.array(sim.point(last, a["tip"]))
    sim.add_plane([0, 0, tip[2] - a["tip_radius"] + 0.02], [0, 0, 1], mu=0.8, k=2e4, d=200)  # 2 cm too high
    n = len(home)
    kp, zero = np.full(n, 300.0), np.zeros(n)
    for _ in range(5000):
        sim.command(home, zero, kp, np.full(n, 30.0), sim.inverse_dynamics(zero, zero))
    contact = sim.contacts()[0]
    f, p = np.array(contact["force"]), np.array(contact["point"])
    assert f[2] > 10
    contact_tau = point_jacobian(sim, last, p).T @ f          # J^T f: the contact force seen at every joint
    gravity, limit = sim.inverse_dynamics(zero, zero), np.array([l["tau_max"] for l in a["links"]])
    motor = np.clip(gravity + kp * (home - sim.q), -limit, limit) - gravity     # motors saturate at tau_max
    np.testing.assert_allclose(motor + contact_tau, 0, atol=1e-3)


def test_solver_is_close_to_converged():
    """The default iteration cap must give nearly the same contact force as running far longer."""
    def forces(iterations=None):
        a = arm.get("industrial")                # thresholds below were measured on this arm
        sim = build_sim(name="industrial")
        if iterations:
            sim.iterations = iterations
        sim.add_plane([0, 0, sim.point(5, a["tip"])[2] - a["tip_radius"] + 0.01], [0, 0, 1], mu=0.6, k=2e4, d=200)
        for i in range(6):
            sim.set_link(i, friction=0.5)
        out, zero = [], np.zeros(6)
        for k in range(1000):
            goal = a["home"] + np.array([0.1 * np.sin(k / 200), 0, 0, 0, 0, 0])
            sim.command(goal, zero, np.full(6, 300.0), np.full(6, 30.0), sim.inverse_dynamics(zero, zero))
            out.append(sim.contacts()[0]["force"] if sim.contacts() else [0, 0, 0])
        return np.array(out)
    exact = forces(5000)
    rms = lambda a: np.sqrt(np.mean((a - exact) ** 2))
    assert rms(forces()) < 0.02 and rms(forces(1)) > 0.05     # N


def test_rejects_bad_input():
    with pytest.raises(RuntimeError):
        Sim().add_ball(0, [0, 0, 0], 0.1)
    with pytest.raises(RuntimeError):
        build_sim().q = [0, 0]
