"""Train PPO from three random seeds. About 4 million decisions each."""
import json
import sys
import time

import torch

from first_contact.ppo import train
from common import OUT
from rl_common import TRAIN, make

torch.set_num_threads(2)
N, ITER = 128, int(sys.argv[1]) if len(sys.argv) > 1 else 150
OUT.mkdir(exist_ok=True, parents=True)
for seed in range(3):
    t = time.time()
    env = make(N)
    agent, hist = train(env, N, env.HORIZON, ITER, seed, TRAIN * (seed + 1), log=lambda s: print(s, flush=True))
    torch.save(agent.state_dict(), OUT / f"policy_seed{seed}.pt")
    (OUT / f"training_seed{seed}.json").write_text(json.dumps(dict(minutes=round((time.time() - t) / 60, 1),
        decisions=N * env.HORIZON * ITER, mean_reward=[round(h, 4) for h in hist])))
    print("minutes", (time.time() - t) / 60, flush=True)
