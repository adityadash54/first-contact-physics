# First Contact

**In this simulation, the hardest moment for a robot touching a person is the first 40 milliseconds.**

A real-time physics engine for a robot arm, written from scratch in C++ and Python, and an RL policy that learns to hold a gentle, steady force on a moving forearm. In the main test, every time the policy pressed too hard, it was within 40 ms of first touch.

![The RL policy holding its target force](results/rl_demo.gif)

*The round 1 policy on a scenario it never saw in training. It is not told how stiff the forearm is or how it moves.*

**What I found**

1. **Breaking the force limit is an approach problem, not a control problem.** In the main tests, every break by an RL policy came within 40 ms of first touch, mostly too soon for a controller that decides every 20 ms. With the same speed cap, RL and the classical controller break the limit equally often.
2. **My first training range was wrong.** I had assumed skin up to 10 N/mm. The robot-safety specification ISO/TS 15066 lists 40 N/mm for a forearm. Even behind the safety layer, the first policy passed only 32% of trials there. After retraining on a wider range it passed about 89%.
3. **The policies survive a change of physics engine.** With MuJoCo doing all the physics, contact included, the results barely move.

No physical robot was used. See [Limits](#limits).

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
| Skin that stiffens as you press, and a tool to fit it from a home press test | `src/engine.hpp`, `first_contact/skin.py` |
| The same task with MuJoCo doing all the physics | `first_contact/mujoco_press.py` |
| RL task and safety layer (batched C++, plus a Gymnasium wrapper) | `src/env.hpp`, `first_contact/gym_env.py` |
| PPO trainer in PyTorch | `first_contact/ppo.py` |
| Two arms to choose from: an industrial 6-joint arm and a human-like 7-joint arm | `first_contact/arm.py` |

## Run it

```
git clone https://github.com/adityadash54/first-contact-physics
cd first-contact-physics
pip install -e ".[dev,rl]"
pytest
python experiments/1_realtime.py      # also 2_gap, 3_twin, 4_policy_tests
python experiments/5_demo.py --live   # opens a window; on macOS use mjpython instead of python
python experiments/8_compare.py       # tests the saved RL policies; 6 and 7 redo the tuning and training
python experiments/9_second_engine.py # the same policies with MuJoCo doing the physics
ROUND=2 python experiments/8_compare.py   # wider skin range plus safety layer (also 6, 7, 9)
python experiments/11_rl_demo.py       # draws the GIF above
ARM=human python experiments/8_compare.py # any experiment on the human-like arm (results/human/)
bash experiments/run_human.sh             # everything for the human-like arm, about 2 hours
```

## Checks

- Mass matrix and gravity/Coriolis torques match MuJoCo to 1e-9 in 200 random states.
- A 2-second torque-driven motion matches MuJoCo to 1e-9 rad (no contact).
- Contact is checked against exact answers: sticking below the friction angle, sliding acceleration, resting depth for plain and stiffening skin, and joint-torque balance while pressing.
- The same policy pressing in both engines gives contact forces that differ by 0.18 N RMS (median of 200 scenarios, round 1) and 0.39 N (round 2, stiffer skin).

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

## Reinforcement learning, round 1

**Task.** Hold a target force of 6 to 14 N on a soft forearm that sways up to 1 cm, because a person's arm is never perfectly still. A fixed target could be met by stopping at the right depth; a moving one needs real force control. Every 20 ms the policy sets how fast the tool target moves up or down. It sees noisy, delayed force, tool speed, target offset and its own last action, over the last 5 readings. It never sees the stiffness (500 to 10,000 N/m), payload, friction, damping or delay, which change every episode.

**Opponent.** A classical force controller (proportional, integral and trend terms) with the same inputs, actions and reward, tuned over 174 settings. It also keeps a running sum of the error, which the policy does not have.

**Training.** PPO, 3 random seeds, 3.8 million decisions each, about 7.5 minutes per seed on 2 CPU cores.

2000 unseen scenarios. Pass = average force error under 2 N after the first second, and never 25 N or more:

| | Pass | Force error | Went over 25 N |
|---|---|---|---|
| Classical | 98.4% | 0.46 N | 6 |
| RL, 3 seeds | 98.8 to 99.5% | 0.24 to 0.25 N | 8 to 22 |

2000 scenarios harder than training (stiffness 250 to 25,000 N/m, more and faster sway, delay up to 40 ms):

| | Pass | Force error | Went over 25 N |
|---|---|---|---|
| Classical | 69.1% | 2.00 N | 338 |
| RL, 3 seeds | 73.4 to 74.7% | 1.60 to 1.70 N | 336 to 386 |

**Reading it.** RL holds the force with about half the error. The lead shrinks to 15 to 20% on the harder scenarios. It is not safer: in the first table it goes over the limit more often than the classical controller, always within 40 ms of first touch and on surfaces stiffer than 7,500 N/m. A real system touching people would need a separate hard limit on speed and force.

**A reward mistake worth keeping.** The first reward charged only 1 point for going over 25 N. PPO learned to rush in at full speed and pay the fine (38 to 41 of 2000 over the limit), and the tuned classical controller did the same (43). The reward now charges for force from 18 N upward, and both sides were retuned and tested on new scenarios. The first results are in `results/first_reward/`.

**A weak opponent worth admitting.** My first classical controller had no integral term, so it lagged behind the moving arm (0.72 N error) and made RL look three times better. Adding the term cut its error to 0.46 N. The old comparison is in `results/no_integral_term/`.

## Round 2: stiffer skin and a safety layer

**Changes.** Skin from 500 to 60,000 N/m that can get up to three times stiffer over the first centimetre. A safety layer outside the policy caps the approach at 4 cm/s until contact is felt, and backs off above 20 N. Both controllers were retuned or retrained with it, then tested on new scenarios, 2000 per row.

| Test | Controller | Pass | Force error | Over 25 N |
|---|---|---|---|---|
| Full skin range | Classical | 92.8% | 0.77 N | 58 |
| | RL, 3 seeds | 94.2 to 94.4% | 0.61 to 0.64 N | 58 to 60 |
| Soft skin only | Classical | 94.2% | 0.84 N | 0 |
| | RL, 3 seeds | 96.2 to 96.7% | 0.64 to 0.67 N | 0 |
| ISO forearm, 40 N/mm | Classical | 89.0% | 0.67 N | 173 |
| | RL, 3 seeds | 89.4 to 89.6% | 0.55 to 0.59 N | 178 to 181 |
| | Round 1 policy | 32.2% | 3.75 N | 633 |
| Harder than training | Classical | 63.3% | 1.56 N | 369 |
| | RL, 3 seeds | 70.2 to 72.0% | 1.16 to 1.21 N | 327 to 330 |

**Reading it.** RL still has the lower force error, but its lead is about 18%, not half. Safety is now the same for both, because the safety layer sets it. The price is time: first touch takes 0.84 s instead of 0.40 s. On very stiff skin, 4 cm/s is still too fast for a 25 N limit. (25 N is my own strict choice. ISO/TS 15066 lists 160 N for the forearm.)

**In MuJoCo with contact** (1000 scenarios each):

| | Classical | RL, 3 seeds |
|---|---|---|
| Round 1: pass / force error | 99.0% / 0.36 N | 99.1 to 99.4% / 0.21 to 0.22 N |
| Round 2: pass / force error | 93.4% / 0.70 N | 94.5 to 94.8% / 0.58 to 0.61 N |

## A human-like arm

Everything above uses an industrial-style arm: a base twist and three parallel pitch joints on a pedestal, 15 kg. A second arm is laid out like a human arm, so the same questions can be asked of a robot built more like a person. Pick it with `ARM=human`; results go to `results/human/`.

| | Industrial (default) | Human-like |
|---|---|---|
| Joints | 6 | 7 |
| Shoulder | Base twist and a pitch joint, 0.15 m apart | Three joints meeting at one point: forward/back, out to the side, upper-arm twist |
| Elbow, wrist | Elbow, wrist bend, wrist twist, wrist bend | Elbow, forearm twist, wrist up/down, wrist side to side |
| Segments | 0.42 m, 0.38 m, tool 0.31 m | Upper arm 0.30 m, forearm 0.28 m, hand 0.17 m |
| Mass | 14.8 kg | 4.65 kg (3.85 kg beyond the shoulder, about a human arm) |
| Mounting | Pedestal on the floor, reaching up and over | Fixed shoulder 1.35 m up, reaching forward |

**Why 7 joints.** Six are enough to put a tool anywhere in reach at any angle. Like a human arm, the seventh lets the elbow move while the hand stays still.

**Two choices that matter.**
- **Pose.** With the hand pointing straight down, the wrist sits right above the pad, and friction at the pad wedged the arm: in early tests, steady presses reached about 200 N. The arm now reaches forward with the tool tilted 30°, which avoids that.
- **Joint gains.** The same joint gains feel different at the tool on arms of different sizes. The human arm's gains (225/37 N m/rad) make its tool as stiff vertically as the industrial arm's at 200/35. `experiments/12_joint_gains.py` repeats the comparison with 200/35 and with a much softer 90/24.

**Transfer.** The policy sees only force, tool speed and its own actions, never joint angles, so `8_compare.py` also runs the industrial arm's policy on the human arm unchanged.

![The policy trained on the human-like arm](results/human/rl_demo.gif)

*The round 1 policy trained on this arm, on a scenario it never saw in training.*

### Results on the human-like arm

Same scenarios, scoring and number of trials as above, with both controllers tuned or trained from scratch on this arm. Measured on a shared 2-core cloud machine.

**Real time.** One tick takes 11 µs median, but this run was less steady than the industrial one: 361 of 60,000 deadlines were missed (0.6%). Most of that is the operating system waking the thread late (up to 12 ms), but at least one tick took 1.45 ms, over the 1 ms budget. The machine was shared, so the two runs are not a fair speed comparison.

**Closing the gap.** Fitting works as well as on the industrial arm: tool-tip error falls from 10.5 mm to 0.91 mm, and to 0.27 mm with the 2 ms delay added.

**Staying in sync.** This is weaker. The same 40 N push moves this arm further, and allowing for the delay hardly changes the average error, though it lowers the worst case:

| Simulation | Tool-tip error (RMS) | Worst |
|---|---|---|
| No correction | 36.7 mm | 86.3 mm |
| Corrected, delay ignored | 7.5 mm | 30.0 mm |
| Corrected against the past state | 7.5 mm | 19.6 mm |

Most of the remaining error comes during the push itself. Each reading corrects only half the error, and a light arm moves quickly under a force the simulation knows nothing about. Outside the push, the corrected error is about 2.4 mm.

**Testing a policy.** The constant-speed press passes 46.6%, 100% and 99.4% of 2000 scenarios at 675, 225 and 68 N m/rad.

**RL against the classical controller.** 2000 scenarios per row:

| Test | Controller | Pass | Force error | Over 25 N |
|---|---|---|---|---|
| Round 1 | Classical | 99.95% | 0.30 N | 1 |
| | RL, 3 seeds | 100% | 0.24 N | 0 |
| | Industrial arm's policy | 89.8% | 0.77 N | 1 |
| Round 1, harder than training | Classical | 86.6% | 1.17 N | 53 |
| | RL, 3 seeds | 87.8 to 88.4% | 0.98 to 1.02 N | 50 |
| | Industrial arm's policy | 75.6% | 1.48 N | 55 |
| Round 2, full skin range | Classical | 94.8% | 0.71 N | 21 |
| | RL, 3 seeds | 96.5 to 96.8% | 0.57 to 0.60 N | 22 to 23 |
| | Industrial arm's policy | 95.9% | 0.67 N | 23 |
| Round 2, ISO forearm, 40 N/mm | Classical | 93.7% | 0.84 N | 18 |
| | RL, 3 seeds | 96.9 to 97.0% | 0.63 to 0.65 N | 20 |
| | Industrial arm's policy | 94.2% | 0.87 N | 20 |
| Round 2, harder than training | Classical | 77.6% | 1.22 N | 181 |
| | RL, 3 seeds | 80.8 to 81.8% | 1.04 to 1.08 N | 184 to 186 |
| | Industrial arm's policy | 78.0% | 1.15 N | 181 |

"Industrial arm's policy" is seed 0 from the matching round, run unchanged.

**In MuJoCo with contact** (1000 scenarios each):

| | Classical | RL, 3 seeds |
|---|---|---|
| Round 1: pass / force error | 100% / 0.33 N | 100% / 0.19 N |
| Round 2: pass / force error | 95.3% / 0.69 N | 97.1 to 97.3% / 0.52 to 0.56 N |

**Reading it.**
- **The main result repeats.** RL holds the force more closely (about 18% less error in round 2), and both controllers break the force limit about equally often once they share a speed cap.
- **This arm breaks the force limit far less often.** At the ISO forearm stiffness, 18 to 20 of 2000 trials go over 25 N, against 173 to 181 on the industrial arm. The likely reason is weight: at the tool, this arm feels like 1.0 kg and the industrial arm like 4.8 kg, so it hits more softly at the same speed. Pose and joint gains also differ, so this is an explanation, not a controlled test.
- **A policy does not simply carry over to another arm.** The round 1 industrial policy passes about 99% on its own arm and 90% here, well below the classical controller. The round 2 policy, trained on a wider range of skin, carries over better, but it is about level with the classical controller at the ISO forearm stiffness and worse than a policy trained on this arm.
- **Matching the tool's stiffness did not help.** With the classical controller retuned each time, 200/35 did as well as the matched 225/37 (95.4% and 94.8%). The much softer 90/24 passed only 73.0%.

## Limits

- **No physical robot was used.** The "robot" is MuJoCo with hidden parameters, noise and delay. It follows the same rigid-body equations, so a real arm, with flex, backlash, gear friction and heat, would leave a larger gap.
- The 2 ms delay was known, not estimated.
- One serial arm of up to 8 joints, bolted to the world. The human-like arm has a fixed shoulder: no torso, balance or hand. (The body and head in the GIF are drawn for scale only.) Contact is spheres against planes and capsules only.
- The policies were tested in two engines, but both use the same spring-and-damper idea of skin. Real skin also creeps, slides and varies from person to person.
- The forearm follows a fixed path and does not give way when pushed. A real arm would yield and soften the hit.
- Skin damping (1% of stiffness, in seconds) is a guess.
- The contact solver stops after 60 iterations, often before full convergence. In a sliding-press test the contact force stayed within 0.02 N RMS of a fully converged run.
- CPU only. No GPU, ROS 2, neural dynamics or rendering of its own.
- Skin values come from published ranges and the ISO table, not from my own measurements yet. `data/press_template.csv` is where those go.

## Licence

Copyright 2026 Aditya Dash. Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)). This covers every version of the code in this repository, from the first commit.

Written with AI assistance (Claude).
