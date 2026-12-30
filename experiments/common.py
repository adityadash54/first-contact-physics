import json
import os
import pathlib

import numpy as np

from first_contact.arm import HOME, build_sim

OUT = pathlib.Path(__file__).resolve().parent.parent / "results"
if os.environ.get("ROUND") == "2":
    OUT = OUT / "round2"
KP = np.array([400, 400, 300, 120, 60, 60.0])
KD = np.array([40, 40, 30, 10, 5, 5.0])


def wave(seed, t, amp=0.35, fmax=0.7):
    """Smooth random joint motion around HOME (sum of sines, starts at rest)."""
    rng = np.random.default_rng(seed)
    f, ph = rng.uniform(0.1, fmax, (3, 6)), rng.uniform(0, 2 * np.pi, (3, 6))
    ramp, dramp = np.minimum(t / 2, 1), (0.5 if t < 2 else 0.0)
    w = 2 * np.pi * f
    s, c = (amp / 3 * np.sin(w * t + ph)).sum(0), (amp / 3 * w * np.cos(w * t + ph)).sum(0)
    return HOME + ramp * s, ramp * c + dramp * s


class Policy:
    """Nominal-model controller: follows a joint path, feeds forward gravity. Knows nothing about truth."""
    def __init__(self):
        self.model = build_sim()

    def __call__(self, qref, vref):
        self.model.q = qref
        return qref, vref, KP, KD, self.model.inverse_dynamics(np.zeros(6), np.zeros(6))


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
