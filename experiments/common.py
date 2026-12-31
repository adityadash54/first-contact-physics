import json
import os
import pathlib

import numpy as np

from first_contact import arm
from first_contact.arm import HOME, KD, KP, N, build_sim  # noqa: F401  (KP, KD: experiment gains for this arm)

OUT = pathlib.Path(__file__).resolve().parent.parent / "results"
if arm.NAME != "industrial":                       # e.g. ARM=human writes to results/human/
    OUT = OUT / arm.NAME
if os.environ.get("ROUND") == "2":
    OUT = OUT / "round2"


def wave(seed, t, amp=0.35, fmax=0.7):
    """Smooth random joint motion around HOME (sum of sines, starts at rest)."""
    rng = np.random.default_rng(seed)
    f, ph = rng.uniform(0.1, fmax, (3, N)), rng.uniform(0, 2 * np.pi, (3, N))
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
        return qref, vref, KP, KD, self.model.inverse_dynamics(np.zeros(N), np.zeros(N))


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
