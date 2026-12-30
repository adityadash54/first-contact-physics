# First Contact

**In this simulation, the hardest moment for a robot touching a person is the first 40 milliseconds.**

A real-time physics engine for a robot arm, written from scratch in C++ and Python, and an RL policy that learns to hold a gentle, steady force on a moving forearm. In the main test, every time the policy pressed too hard, it was within 40 ms of first touch.

![The RL policy holding its target force](results/rl_demo.gif)

*The trained policy on a scenario it never saw in training. It is not told how stiff the forearm is or how it moves.*

| 2000 unseen scenarios | Pass | Force error | Went over 25 N |
|---|---|---|---|
| Tuned classical controller | 99.5% | 0.72 N | 4 |
| RL policy, 3 training seeds | 98.8 to 99.5% | 0.24 to 0.25 N | 8 to 22 |

The policy is about three times more accurate, but not safer. [More below](#reinforcement-learning), and see [Limits](#limits): no physical robot was used.

**Why "physics"?** Each millisecond the engine computes the arm's mass matrix, gravity and Coriolis torques, solves for contact and friction, and moves the arm. It has no physics dependencies. MuJoCo is used only to check it, to stand in for a physical robot, and to draw the pictures.

## What it does

| Part | File |
|---|---|
| Rigid-body dynamics: Newton-Euler, composite-body mass matrix, Cholesky | `src/engine.hpp` |
| Contact, friction cone, joint limits and dry joint friction in one projected Gauss-Seidel solver | `src/engine.hpp` |
| 1 kHz real-time loop on absolute deadlines | `src/runtime.hpp` |
| Parallel randomised policy tests | `src/runtime.hpp` |
| One `command(q, v, kp, kd, ff)` call that drives either the simulator or the stand-in robot | `first_contact/robot.py` |
| Fitting masses, payload, damping and friction from logged motion | `first_contact/sysid.py` |
| Keeping the simulation in step with late measurements | `first_contact/twin.py` |
| RL task (batched C++, plus a Gymnasium wrapper) | `src/env.hpp`, `first_contact/gym_env.py` |
| PPO trainer in PyTorch | `first_contact/ppo.py` |

## Run it

```
git clone https://github.com/adityadash54/first-contact-physics
cd first-contact-physics
pip install -e ".[dev,rl]"
pytest
python experiments/1_realtime.py      # also 2_gap, 3_twin, 4_policy_tests
python experiments/5_demo.py --live   # opens a window; on macOS use mjpython instead of python
python experiments/8_compare.py       # tests the saved RL policies; 6 and 7 redo the tuning and training
python experiments/9_rl_demo.py       # draws the GIF above
```

## Checks

- Mass matrix and gravity/Coriolis torques match MuJoCo to 1e-9 in 200 random states.
- A 2-second torque-driven motion matches MuJoCo to 1e-9 rad (no contact).
- Contact is checked against exact answers: sticking below the friction angle, sliding acceleration, resting depth = force / stiffness, and joint-torque balance while pressing.

## Results

Measured on a shared 2-core cloud machine with an ordinary (not real-time) kernel.

**Real time.** One 1 kHz tick (controller, dynamics, contact) takes 12 µs median and 19 µs at the 99th percentile, out of 1000 µs. In 60 s, 30 of 60,000 deadlines were missed. No tick took longer than 0.22 ms to compute; the misses came from the operating system waking the thread late (up to 7 ms).

**Closing the gap.** Average over 5 stand-in robots with hidden parameters, on motion not used for fitting:

| Simulator | Tool-tip error (RMS) | Torque error (RMS) |
|---|---|---|
| Nominal parameters | 10.5 mm | 4.95 N m |
| Fitted parameters | 0.96 mm | 0.21 N m |
| Fitted parameters + 2 ms command delay | 0.20 mm | 0.20 N m |

**Staying in sync.** The robot is pushed with 40 N for 2 s; readings arrive at 100 Hz, 20 ms late:

| Simulation | Tool-tip error (RMS) |
|---|---|
| No correction | 18.8 mm |
| Corrected, delay ignored | 8.7 mm |
| Corrected against the past state | 2.6 mm |

**Testing a policy.** 2000 random scenarios of touching a soft, forearm-like capsule. Mass, friction, damping, payload, stiffness, height and delay all vary. Pass = makes contact and stays under 25 N (a demo limit, not a safety standard).

| Controller stiffness | Pass | Main failure |
|---|---|---|
| 600 N m/rad | 39.1% | pressed too hard (1219) |
| 200 N m/rad | 83.0% | pressed too hard (339) |
| 60 N m/rad | 98.1% | never made contact (36) |

Throughput is about 400 times real time on 2 CPU cores.

## Reinforcement learning

**Task.** Hold a target force of 6 to 14 N on a soft forearm that sways up to 1 cm. Every 20 ms the policy sets how fast the tool target moves up or down. It sees noisy, delayed force, tool speed, target offset and its own last action, over the last 5 readings. It never sees the stiffness (500 to 10,000 N/m), payload, friction, damping or delay, which change every episode.

**Opponent.** A classical force controller with the same inputs, actions and reward, tuned over 248 settings.

**Training.** PPO, 3 random seeds, 3.8 million decisions each, about 7.5 minutes per seed on 2 CPU cores.

2000 unseen scenarios. Pass = average force error under 2 N after the first second, and never 25 N or more:

| | Pass | Force error | Went over 25 N |
|---|---|---|---|
| Classical | 99.5% | 0.72 N | 4 |
| RL, 3 seeds | 98.8 to 99.5% | 0.24 to 0.25 N | 8 to 22 |

2000 scenarios harder than training (stiffness 250 to 25,000 N/m, more and faster sway, delay up to 40 ms):

| | Pass | Force error | Went over 25 N |
|---|---|---|---|
| Classical | 66.5% | 2.17 N | 310 |
| RL, 3 seeds | 73.4 to 74.7% | 1.60 to 1.70 N | 336 to 386 |

**Reading it.** RL holds the force about three times more accurately. It is not safer: it goes over the limit more often than the classical controller, in the first table always within 40 ms of first touch and on surfaces stiffer than 7,500 N/m. A real system touching people would need a separate hard limit on speed and force.

**A reward mistake worth keeping.** The first reward charged only 1 point for going over 25 N. PPO learned to rush in at full speed and pay the fine (38 to 41 of 2000 over the limit), and the tuned classical controller did the same (43). The reward now charges for force from 18 N upward, and both sides were retuned and tested on new scenarios. The first results are in `results/first_reward/`.

## Limits

- **No physical robot was used.** The "robot" is MuJoCo with hidden parameters, noise and delay. It follows the same rigid-body equations, so a real arm, with flex, backlash, gear friction and heat, would leave a larger gap.
- The 2 ms delay was known, not estimated.
- One serial arm of up to 8 joints. Contact is spheres against planes and capsules only.
- The RL policy was trained and tested in this engine only, not in MuJoCo or on hardware.
- CPU only. No GPU, ROS 2, neural dynamics or rendering of its own.
- Contact stiffness is not fitted, and contact behaviour is not compared with MuJoCo or real data.

## Licence

Copyright 2026 Aditya Dash. Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)). This covers every version of the code in this repository, from the first commit.

Written with AI assistance (Claude).
