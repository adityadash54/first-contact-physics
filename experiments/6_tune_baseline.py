"""Tune the classical controller properly, so that beating it means something."""
from common import save
from rl_common import TUNE, ForceController, evaluate, summary, tune

p = tune()
save("baseline", dict(params=p, on_tuning_scenarios=summary(evaluate(ForceController(**p), TUNE + 1000, 384))))
