"""Turn a home press test into skin parameters: force = k * depth + k2 * depth^2.

Input: a CSV with columns depth_mm, scale_g, session. The fit finds k and k2 (both >= 0) and a
small zero offset in depth, and resamples whole sessions to say how uncertain they are.
"""
import csv

import numpy as np

G = 9.80665e-3          # newtons per gram of scale reading


def load(path):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith("#")) if r["depth_mm"]]
    if len(rows) < 6:
        raise ValueError("need at least 6 readings")
    x = np.array([float(r["depth_mm"]) for r in rows]) * 1e-3
    f = np.array([float(r["scale_g"]) for r in rows]) * G
    if (x < 0).any() or (x > 0.03).any() or (f < 0).any() or (f > 30).any():
        raise ValueError("check units: depth in mm (0 to 30), scale in grams (0 to 3000)")
    return x, f, np.array([r["session"] for r in rows])


def _depth(p, f):
    """Depth at which skin (k, k2) pushes back with force f, plus a zero offset."""
    k, k2, x0 = p
    return x0 + 2 * f / (k + np.sqrt(k * k + 4 * k2 * f))


def _fit(x, f):
    # You read the depth at a chosen scale value, so the depth carries the error: fit depth, not force.
    from scipy.optimize import least_squares
    r = least_squares(lambda p: (_depth((p[0] * 1e3, p[1] * 1e5, p[2] * 1e-3), f) - x) * 1e3,
                      [1.0, 0.5, 0.0], bounds=([0.02, 0, -5], [200, 1000, 5]))
    return r.x[0] * 1e3, r.x[1] * 1e5, r.x[2] * 1e-3


def fit(x, f, session, draws=400, seed=0):
    k, k2, x0 = _fit(x, f)
    rng, names, boot = np.random.default_rng(seed), np.unique(session), []
    for _ in range(draws if len(names) > 1 else 0):
        pick = np.concatenate([np.flatnonzero(session == s) for s in rng.choice(names, len(names))])
        boot.append(_fit(x[pick], f[pick]))
    line = np.polyval(np.polyfit(f, x, 1), f)
    deep = float(x.max() - x0)
    out = dict(k=k, k2=k2, zero_offset_mm=x0 * 1e3, readings=len(x), sessions=len(names),
               rms_error_mm=float(1e3 * np.sqrt(np.mean((_depth((k, k2, x0), f) - x) ** 2))),
               straight_line_rms_error_mm=float(1e3 * np.sqrt(np.mean((line - x) ** 2))),
               deepest_mm=1e3 * deep, stiffness_at_deepest=float(k + 2 * k2 * deep))
    if boot:
        lo, hi = np.percentile(np.array(boot)[:, :2], [5, 95], axis=0)
        out.update(k_90=[float(lo[0]), float(hi[0])], k2_90=[float(lo[1]), float(hi[1])])
    return out
