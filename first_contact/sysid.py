"""Find the robot's real parameters from its own motion.

Newton-Euler torque is linear in link masses, viscous damping and dry friction:
    tau = Y(q, v, a) * theta
so the fit is one weighted least-squares solve, with a weak pull towards the nominal values for
combinations the motion cannot reveal (e.g. the mass of the base, which only spins).
"""
import numpy as np
from scipy.signal import butter, filtfilt

from .arm import N, add_payload, build_sim, spec


def _smooth(x, dt, cutoff):
    b, a = butter(4, cutoff * 2 * dt)
    return filtfilt(b, a, x, axis=0)


def fit(q, tau, dt=1e-3, cutoff=8.0, every=10, min_speed=0.05):
    """q, tau: logged joint angles and motor torques, shape (T, N) for an arm with N joints."""
    q = _smooth(q, dt, cutoff)
    v = np.gradient(q, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    tau = _smooth(tau, dt, cutoff)              # same filter on both sides, or the fit is biased
    keep = np.arange(500, len(q) - 500, every)

    # One simulator per unknown mass, with every other mass set to zero.
    probes = []
    for i in range(N + 1):
        links = spec()
        for j, l in enumerate(links):
            if j != i:
                l.update(mass=0.0, inertia=[0, 0, 0])
        if i == N:                              # last unknown: 1 kg payload at a known mounting point
            add_payload(links, 1.0)
        for l in links:
            l["armature"] = 0.0
        probes.append(build_sim(links))

    prior = np.r_[np.ones(N), 0.0, [l["damping"] for l in spec()], np.zeros(N)]
    arm = np.array([l["armature"] for l in spec()])
    rows, rhs = [], []
    for k in keep:
        Y = np.zeros((N, 3 * N + 1))
        for i, p in enumerate(probes):
            p.q = q[k]
            Y[:, i] = p.inverse_dynamics(v[k], a[k])
        Y[:, N + 1:2 * N + 1] = np.diag(v[k])
        Y[:, 2 * N + 1:] = np.diag(np.sign(v[k]))
        ok = np.abs(v[k]) > min_speed           # the friction sign is unreliable near standstill
        rows.append(Y[ok]); rhs.append((tau[k] - arm * a[k])[ok])
    A, b = np.vstack(rows), np.concatenate(rhs)
    sigma = np.r_[np.full(N, 0.2), 1.0, np.full(N, 2.0), np.full(N, 2.0)]   # how far each may move
    lam = 0.1                                    # torque error we expect, N m
    A2 = np.vstack([A / lam, np.diag(1 / sigma)])
    b2 = np.r_[(b - A @ prior) / lam, np.zeros(len(prior))]
    d, *_ = np.linalg.lstsq(A2, b2, rcond=None)
    theta = prior + d
    return dict(mass_scale=theta[:N], payload=theta[N], damping=np.maximum(theta[N + 1:2 * N + 1], 0),
                friction=np.maximum(theta[2 * N + 1:], 0), rms_before=float(np.sqrt(np.mean((b - A @ prior) ** 2))),
                rms_after=float(np.sqrt(np.mean((b - A @ theta) ** 2))))


def apply(params):
    links = spec()
    for i, l in enumerate(links):
        k = params["mass_scale"][i]
        l.update(mass=l["mass"] * k, inertia=[k * x for x in l["inertia"]],
                 damping=float(params["damping"][i]), friction=float(params["friction"][i]))
    return add_payload(links, max(params["payload"], 0.0))
