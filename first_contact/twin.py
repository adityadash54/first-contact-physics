"""Keep a running simulation in step with a robot whose measurements arrive late."""
from collections import deque

import numpy as np


class Twin:
    def __init__(self, sim, gain_q=0.5, gain_v=0.5, history=200):
        self.sim, self.gq, self.gv = sim, gain_q, gain_v
        self.past = deque(maxlen=history)        # (tick, q, v)
        self.tick = 0

    def command(self, *cmd):
        self.sim.command(*cmd)
        self.tick += 1
        self.past.append([self.tick, self.sim.q.copy(), self.sim.v.copy()])

    def measurement(self, tick, q, v):
        """Compare the reading with where the twin WAS at that tick, then correct where it is NOW."""
        old = next((p for p in self.past if p[0] == tick), None)
        if old is None:
            return                               # too old, drop it
        dq, dv = self.gq * (q - old[1]), self.gv * (v - old[2])
        self.sim.q = self.sim.q + dq
        self.sim.v = self.sim.v + dv
        for p in self.past:                      # shift history too, or the next late reading
            if p[0] >= tick:                     # would correct the same error twice
                p[1] = p[1] + dq
                p[2] = p[2] + dv
