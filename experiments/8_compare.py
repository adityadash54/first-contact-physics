"""Final exam: 2000 scenarios nobody has seen, then 2000 harder than anything in training."""
import json
import pathlib

import numpy as np
import torch

from first_contact import arm
from first_contact.ppo import Agent
from common import OUT, save
from rl_common import HARD, ROUND, TEST, ForceController, evaluate, make, summary

# The policy only sees force, tool speed and its own actions, never joint angles, so a policy trained
# on one arm can be run unchanged on another. These are the industrial arm's policies for this round.
INDUSTRIAL = pathlib.Path(__file__).resolve().parent.parent / "results" / ("round2" if ROUND == 2 else "")


def load(seed, path=None):
    a = Agent(make(1).OBS); a.load_state_dict(torch.load(path or OUT / f"policy_seed{seed}.pt")); return a


if __name__ == "__main__":
    n = 2000
    who = {"classical": ForceController(**json.loads((OUT / "baseline.json").read_text())["params"])}
    who |= {f"rl_seed{s}": load(s) for s in range(3)}
    out = {}
    tests = [("test", TEST, "train"), ("harder_than_training", HARD, "harder")]
    if ROUND == 2:
        tests += [("soft_skin_only", TEST, "soft"), ("iso_forearm", TEST, "iso_forearm")]
        who["rl_from_round1"] = load(0, OUT.parent / "policy_seed0.pt")
    if arm.NAME != "industrial":
        who["rl_trained_on_industrial"] = load(0, INDUSTRIAL / "policy_seed0.pt")
    for name, first, hard in tests:
        raw = {k: evaluate(c, first, n, hard) for k, c in who.items()}
        out[name] = {k: summary(r) for k, r in raw.items()}
        base = raw["classical"]
        for k in list(raw)[1:]:                        # same scenarios, so compare one by one
            d = raw[k]["err"] - base["err"]
            out[name][k]["error_change_vs_classical_N"] = [round(float(d.mean()), 3), "+/-", round(float(1.96 * d.std() / n**0.5), 3)]
    save("rl_vs_classical", dict(scenarios=n, passing="mean force error under 2 N after 1 s, and never 25 N or more", **out))
