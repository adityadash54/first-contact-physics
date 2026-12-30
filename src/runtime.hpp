// Running the engine: one command format, a fixed-rate real-time loop, and parallel test scenarios.
#pragma once
#include <atomic>
#include <chrono>
#include <thread>
#include "engine.hpp"

namespace first_contact {

// The only thing a policy sends. Any robot that accepts this can be driven by the same policy.
struct Command { VecN q{}, v{}, kp{}, kd{}, ff{}; };

inline void apply_command(Sim& s, const Command& c) {
    for (int i = 0; i < s.n(); i++)
        s.tau[i] = c.ff[i] + c.kp[i] * (c.q[i] - s.q[i]) + c.kd[i] * (c.v[i] - s.v[i]);
}
inline VecN gravity_torque(Sim& s) { s.kinematics(); return s.inverse_dynamics(VecN{}, VecN{}); }

// Joint speeds that move a tool point at velocity `want` (damped least squares: qd = J^T (J J^T + eps I)^-1 want).
inline VecN tool_velocity(const Sim& s, int link, const V3& p, const V3& want) {
    const VecN J[3] = {s.jacobian(link, p, {1, 0, 0}), s.jacobian(link, p, {0, 1, 0}), s.jacobian(link, p, {0, 0, 1})};
    const double w[3] = {want.x, want.y, want.z};
    double A[3][4];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) { A[a][b] = a == b ? 1e-4 : 0; for (int i = 0; i < s.n(); i++) A[a][b] += J[a][i] * J[b][i]; }
        A[a][3] = w[a];
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) if (a != b) {   // 3x3 elimination
        double f = A[b][a] / A[a][a];
        for (int m = a; m < 4; m++) A[b][m] -= f * A[a][m];
    }
    VecN qd{};
    for (int i = 0; i < s.n(); i++) for (int a = 0; a < 3; a++) qd[i] += J[a][i] * A[a][3] / A[a][a];
    return qd;
}

struct LoopStats { std::vector<double> compute_us, late_us; int missed = 0; double wall_s = 0, sim_s = 0; };

// Fixed-rate loop on absolute deadlines, so timing errors do not add up.
// Sleeps for most of the period, then spins for the last bit, because sleep wakes up late.
inline LoopStats run_realtime(Sim& s, const Command& cmd, double seconds, double spin_us) {
    using clock = std::chrono::steady_clock;
    using us = std::chrono::duration<double, std::micro>;
    const auto period = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(s.dt));
    const auto spin = std::chrono::duration_cast<clock::duration>(us(spin_us));
    int steps = (int)std::lround(seconds / s.dt);
    LoopStats out; out.compute_us.reserve(steps); out.late_us.reserve(steps);
    auto start = clock::now();
    for (int i = 0; i < steps; i++) {
        auto due = start + period * i;
        if (clock::now() < due - spin) std::this_thread::sleep_until(due - spin);
        while (clock::now() < due) {}
        auto t0 = clock::now();
        Command c = cmd;
        VecN g = gravity_torque(s);
        for (int j = 0; j < s.n(); j++) c.ff[j] += g[j];
        apply_command(s, c);
        s.step();
        auto t1 = clock::now();
        out.late_us.push_back(us(t0 - due).count());
        out.compute_us.push_back(us(t1 - t0).count());
        if (t1 > due + period) out.missed++;
    }
    out.wall_s = std::chrono::duration<double>(clock::now() - start).count();
    out.sim_s = steps * s.dt;
    return out;
}

// One test scenario: the policy moves the tool down at a steady speed for a while, then holds.
struct PressResult { double peak_force = 0, final_force = 0; bool touched = false, ok = true; };

// `s` is the randomised robot. `belief` is the un-randomised model the policy uses for gravity.
inline PressResult run_press(Sim s, Sim belief, double kp, double kd, double speed, double travel,
                             double seconds, int latency_steps) {
    PressResult r;
    int n = s.n(), tip = n - 1;
    V3 local = s.balls.at(0).pos;
    VecN qref = s.q;
    std::vector<Command> queue;
    int steps = (int)std::lround(seconds / s.dt);
    double moved = 0;
    try {
        for (int k = 0; k < steps; k++) {
            belief.q = qref; belief.kinematics();
            Command c;
            if (moved < travel) {                      // resolved-rate control: J qd = [0,0,-speed]
                c.v = tool_velocity(belief, tip, belief.world(tip, local), {0, 0, -speed});
                for (int i = 0; i < n; i++) qref[i] += s.dt * c.v[i];
                moved += speed * s.dt;
            }
            c.q = qref;
            Sim& b = belief; b.q = s.q;                // gravity torque from measured angles, nominal masses
            c.ff = gravity_torque(b);
            for (int i = 0; i < n; i++) { c.kp[i] = kp; c.kd[i] = kd; }
            queue.push_back(c);
            apply_command(s, queue[std::max(0, k - latency_steps)]);
            s.step();
            double f = 0;
            for (auto& ct : s.contacts) f += dot(ct.force, ct.normal);
            r.peak_force = std::max(r.peak_force, f);
            r.touched |= f > 0;
            r.final_force = f;
            for (int i = 0; i < n; i++) if (!std::isfinite(s.q[i]) || std::fabs(s.v[i]) > 50) { r.ok = false; return r; }
        }
    } catch (const std::exception&) { r.ok = false; }
    return r;
}

inline std::vector<PressResult> run_press_batch(const std::vector<Sim>& robots, const Sim& belief, double kp, double kd,
                                                double speed, double travel, double seconds,
                                                const std::vector<int>& latency, int threads) {
    std::vector<PressResult> out(robots.size());
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); t++)
        pool.emplace_back([&] { for (size_t i; (i = next++) < robots.size();)
            out[i] = run_press(robots[i], belief, kp, kd, speed, travel, seconds, latency[i]); });
    for (auto& t : pool) t.join();
    return out;
}

}  // namespace first_contact
