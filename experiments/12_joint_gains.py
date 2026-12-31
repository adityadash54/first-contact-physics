"""How stiff should the low-level joint control be? Run with ARM=human ROUND=2.

The same joint gains can feel very different at the tool on arms of different sizes and poses. The human
arm's default (225/37) makes its tool as stiff vertically as the industrial arm's. For each set of joint
gains, retune the classical controller from scratch, then test it. 2000 scenarios per row.
"""
from common import save
from first_contact import arm
from rl_common import HARD, ROUND, TEST, ForceController, evaluate, summary, tune

GAINS = [(200.0, 35.0), (225.0, 37.0), (90.0, 24.0)]     # same as industrial / matched tool stiffness / much softer

out = dict(arm=arm.NAME, round=ROUND, default_gains=[arm.JOINT_KP, arm.JOINT_KD], scenarios=2000)
for kp, kd in GAINS:
    p = tune((kp, kd))
    tests = [("test", TEST, "train"), ("harder_than_training", HARD, "harder")]
    if ROUND == 2:
        tests.append(("iso_forearm", TEST, "iso_forearm"))
    row = dict(classical_params=p)
    for name, first, which in tests:
        row[name] = summary(evaluate(ForceController(**p), first, 2000, which, (kp, kd)))
    out[f"joint_kp_{kp:g}_kd_{kd:g}"] = row
    print(f"kp {kp:g}, kd {kd:g}:", {k: v["pass_pct"] for k, v in row.items() if k != "classical_params"}, flush=True)
save("joint_gains", out)
