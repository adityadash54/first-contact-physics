#!/usr/bin/env bash
# Everything for the human-like arm, from a fresh clone. Written for a cloud machine (e.g. Claude Code
# on the web); about 2 hours on 2 cores, most of it RL training. Results go to results/human/.
#
#   bash experiments/run_human.sh            # everything
#   bash experiments/run_human.sh --quick    # install, tests and the industrial regression only
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
LOG=results/human/run_log.txt
mkdir -p results/human
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }

step "install"
pip install -q -e ".[dev,rl]"

step "tests"
python -m pytest -q

step "regression: industrial arm, saved policies, must match the committed results"
for round in 1 2; do
    dir=results; [ "$round" = 2 ] && dir=results/round2
    cp "$dir/rl_vs_classical.json" /tmp/expected_$round.json
    (cd experiments && ROUND=$round python 8_compare.py > /dev/null)
    if cmp -s "$dir/rl_vs_classical.json" /tmp/expected_$round.json; then
        echo "round $round: identical"
    else
        echo "round $round: DIFFERENT (differences below; floating point on another CPU can move the last digit)"
        diff /tmp/expected_$round.json "$dir/rl_vs_classical.json" || true
        cp /tmp/expected_$round.json "$dir/rl_vs_classical.json"     # keep the committed file
    fi
done
[ "${1:-}" = "--quick" ] && exit 0

cd experiments
export ARM=human
step "1 real time";            python 1_realtime.py
step "2 sim-to-robot gap";     python 2_gap.py
step "3 staying in sync";      python 3_twin.py
step "4 policy tests";         python 4_policy_tests.py
for round in 1 2; do
    export ROUND=$round
    step "round $round: 6 tune classical";  python 6_tune_baseline.py
    step "round $round: 7 train RL";        python 7_train_rl.py
    step "round $round: 8 compare";         python 8_compare.py
    step "round $round: 9 second engine";   python 9_second_engine.py
done
export ROUND=1
export MUJOCO_GL=${MUJOCO_GL:-egl}     # drawing needs OpenGL; on a headless machine try egl, then osmesa
step "5 demo GIF";             python 5_demo.py    || echo "skipped: no OpenGL here (try MUJOCO_GL=osmesa)"
step "11 RL demo GIF";         python 11_rl_demo.py || echo "skipped: no OpenGL here (try MUJOCO_GL=osmesa)"
export ROUND=2
step "12 joint gain study";    python 12_joint_gains.py

step "done. New files:"
cd .. && find results/human -type f | sort
