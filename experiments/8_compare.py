"""Final exam: 2000 scenarios nobody has seen, then 2000 harder than anything in training."""
import json

import numpy as np
import torch

from first_contact.ppo import Agent
from common import OUT, save
from rl_common import HARD, ROUND, TEST, ForceController, evaluate, make, summary


def load(seed):
    a = Agent(make(1).OBS); a.load_state_dict(torch.load(OUT / f"policy_seed{seed}.pt")); return a


if __name__ == "__main__":
    n = 2000
    who = {"classical": ForceController(**json.loads((OUT / "baseline.json").read_text())["params"])}
    who |= {f"rl_seed{s}": load(s) for s in range(3)}
    out = {}
    tests = [("test", TEST, "train"), ("harder_than_training", HARD, "harder")]
    if ROUND == 2:
        tests += [("soft_skin_only", TEST, "soft"), ("iso_forearm", TEST, "iso_forearm")]
        old = Agent(make(1).OBS); old.load_state_dict(torch.load(OUT.parent / "policy_seed0.pt"))
        who["rl_from_round1"] = old
    for name, first, hard in tests:
        raw = {k: evaluate(c, first, n, hard) for k, c in who.items()}
        out[name] = {k: summary(r) for k, r in raw.items()}
        base = raw["classical"]
        for k in list(raw)[1:]:                        # same scenarios, so compare one by one
            d = raw[k]["err"] - base["err"]
            out[name][k]["error_change_vs_classical_N"] = [round(float(d.mean()), 3), "+/-", round(float(1.96 * d.std() / n**0.5), 3)]
    save("rl_vs_classical", dict(scenarios=n, passing="mean force error under 2 N after 1 s, and never 25 N or more", **out))
