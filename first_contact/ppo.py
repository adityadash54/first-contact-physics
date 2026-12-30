"""Proximal Policy Optimisation, kept short enough to explain on a whiteboard.

Collect motion with the current policy, ask which actions did better than expected (the advantage),
and make those more likely, but never by more than a clipped amount per update.
"""
import numpy as np
import torch
from torch import nn


class Agent(nn.Module):
    def __init__(self, obs_size, hidden=64):
        super().__init__()
        def net(out, gain):
            layers = [nn.Linear(obs_size, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)]
            for l in layers[::2]:
                nn.init.orthogonal_(l.weight, 2**0.5); nn.init.zeros_(l.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return nn.Sequential(*layers)
        self.actor, self.critic = net(1, 0.01), net(1, 1.0)
        self.log_std = nn.Parameter(torch.tensor([-0.7]))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs)[:, 0], self.log_std.clamp(-3, 0).exp())

    @torch.no_grad()
    def act(self, obs):
        """Deterministic action, for testing."""
        return self.actor(torch.as_tensor(obs, dtype=torch.float32))[:, 0].clamp(-1, 1).numpy().astype(float)


def train(env, n_envs, horizon, iterations, seed, first_scenario, gamma=0.98, lam=0.95, clip=0.2,
          lr=3e-4, epochs=8, minibatches=8, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    agent = Agent(env.OBS)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    scenario, history = first_scenario, []
    for it in range(iterations):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - it / iterations)
        obs = env.reset(list(range(scenario, scenario + n_envs)))   # never repeats a scenario
        scenario += n_envs
        O, A, L, R, V = [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                o = torch.as_tensor(obs, dtype=torch.float32)
                d = agent.dist(o); a = d.sample()
                O.append(o); A.append(a); L.append(d.log_prob(a)); V.append(agent.critic(o)[:, 0])
                obs = env.step(a.numpy().astype(float))
                R.append(torch.as_tensor(env.reward, dtype=torch.float32))
            # The episode stops on a clock, not because the task ended, so keep the value of what follows.
            V.append(agent.critic(torch.as_tensor(obs, dtype=torch.float32))[:, 0])
            adv, last = [None] * horizon, 0.0
            for t in reversed(range(horizon)):                       # generalised advantage estimate
                last = R[t] + gamma * V[t + 1] - V[t] + gamma * lam * last
                adv[t] = last
        O, A, L, V = torch.cat(O), torch.cat(A), torch.cat(L), torch.cat(V[:-1])
        adv = torch.cat(adv); ret = adv + V
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(len(O)), minibatches):
                idx = torch.as_tensor(idx)
                g = adv[idx]; g = (g - g.mean()) / (g.std() + 1e-8)
                d = agent.dist(O[idx])
                ratio = (d.log_prob(A[idx]) - L[idx]).exp()
                policy = -torch.min(ratio * g, ratio.clamp(1 - clip, 1 + clip) * g).mean()
                value = (agent.critic(O[idx])[:, 0] - ret[idx]).pow(2).mean()
                loss = policy + 0.5 * value - 0.001 * d.entropy().mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5); opt.step()
        history.append(float(torch.stack(R).mean()))
        if it % 20 == 0 or it == iterations - 1:
            log(f"seed {seed} iteration {it} mean reward {history[-1]:.3f} std {agent.log_std.exp().item():.3f}")
    return agent, history
