// Reinforcement-learning task: hold a target force on a soft, moving forearm of unknown stiffness.
//
// Every 20 ms the policy picks one number in [-1, 1]: how fast to move the tool target up or down.
// It sees only what a robot could measure. It never sees stiffness, payload, friction or delay.
#pragma once
#include <deque>
#include <random>
#include "runtime.hpp"

namespace first_contact {

struct TaskRange {                 // limits for the random scenarios
    double log_k_lo = 2.7, log_k_hi = 4.0;     // stiffness 500 to 10,000 N/m
    double sway = 0.01, sway_hz = 0.5;         // forearm moves up to +-1 cm at up to 0.5 Hz
    int delay_ms = 20;                         // force reading delay, up to
    double cap = 1, retreat = 1e9;             // safety layer: approach speed cap, back-off force (off by default)
    double stiffen = 0;                        // skin: k2 = stiffness * U(0, stiffen), 1/m
    double k_lo = 0, k_hi = 0, k2_lo = 0, k2_hi = 0;   // if k_hi > 0: use these measured ranges instead
    double joint_kp = 200, joint_kd = 35;      // low-level joint gains (each arm picks its own, see arm.py)
};

class PressEnv {
public:
    static constexpr int FRAME = 6, STACK = 5, OBS = FRAME * STACK, SUB = 20, HORIZON = 200;
    static constexpr double MAX_SPEED = 0.10, LIMIT = 25.0, SOFT = 18.0;
    double target = 10, force = 0, peak = 0, reward = 0, stiffness = 0;
    int t = 0;
    std::array<double, OBS> obs{};

    PressEnv(const Sim& nominal, const TaskRange& range) : nominal_(nominal), range_(range) {
        if (nominal.balls.empty()) throw std::runtime_error("robot needs a contact ball");
    }

    void reset(uint64_t seed) {
        rng_.seed(seed);
        std::mt19937_64 skin(seed ^ 0x9e3779b97f4a7c15ULL);   // separate, so older scenarios stay identical
        auto U = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng_); };
        sim_ = nominal_; belief_ = nominal_;
        for (Link& l : sim_.links) {
            double k = U(0.9, 1.1);
            l.mass *= k; l.inertia = l.inertia * k; l.damping = U(0.5, 2.5); l.friction = U(0, 1.5);
        }
        Link& last = sim_.links.back();        // unknown payload, 10 cm down the last link
        double pay = U(0, 0.5), m = last.mass + pay, c = (last.mass * last.com.z + pay * 0.10) / m;
        double add = last.mass * (last.com.z - c) * (last.com.z - c) + pay * (0.10 - c) * (0.10 - c);
        last.inertia.x += add; last.inertia.y += add; last.mass = m; last.com.z = c;

        sim_.kinematics();
        V3 tip = tip_of(sim_);
        stiffness = std::pow(10, U(range_.log_k_lo, range_.log_k_hi));
        double top = tip.z - sim_.balls[0].radius - U(0.02, 0.05), r = 0.04;
        Surface s; s.capsule = true; s.radius = r;
        s.a = {tip.x, -0.15, top - r}; s.b = {tip.x, 0.15, top - r};
        s.mu = U(0.2, 0.9); s.k = stiffness; s.d = 0.01 * stiffness;
        if (range_.stiffen > 0) s.k2 = stiffness * std::uniform_real_distribution<double>(0, range_.stiffen)(skin);
        if (range_.k_hi > 0) {
            stiffness = s.k = std::uniform_real_distribution<double>(range_.k_lo, range_.k_hi)(skin);
            s.k2 = std::uniform_real_distribution<double>(range_.k2_lo, range_.k2_hi)(skin);
            s.d = 0.01 * s.k;
        }
        sim_.surfaces = {s};
        sway_ = U(0, range_.sway); omega_ = 2 * M_PI * U(0.1, range_.sway_hz); phase_ = U(0, 2 * M_PI);
        delay_ = std::uniform_int_distribution<int>(0, range_.delay_ms)(rng_);
        target = U(6, 14);
        qref_ = sim_.q; zref_ = tip.z; z0_ = tip.z;
        readings_.assign(delay_ + 1, 0.0);
        t = 0; force = peak = reward = 0; last_ = 0;
        obs.fill(0);
        for (int i = 0; i < STACK; i++) observe();
    }

    void step(double action) {
        double a = std::isfinite(action) ? std::clamp(action, -1.0, 1.0) : 0.0;
        // Safety layer, outside the policy: slow until contact is felt, back off if the force is too high.
        double felt = 0;
        for (int i = 0; i < STACK; i++) felt = std::max(felt, obs[i * FRAME] * 10);
        if (felt < 1.0) a = std::max(a, -range_.cap);
        if (obs[OBS - FRAME] * 10 > range_.retreat) a = 1.0;
        double sum = 0, top = 0;
        for (int k = 0; k < SUB; k++) {
            sim_.surfaces[0].vel = {0, 0, sway_ * omega_ * std::cos(omega_ * sim_.time + phase_)};
            control(a * MAX_SPEED);
            sim_.step();
            double f = 0;
            for (auto& c : sim_.contacts) f += dot(c.force, c.normal);
            sum += f; top = std::max(top, f);
            readings_.push_back(f); readings_.pop_front();
        }
        force = sum / SUB; peak = std::max(peak, top);
        double err = std::fabs(force - target);
        // Track the target, move smoothly, and above all do not hit hard. The force penalty starts at
        // SOFT, well below LIMIT, so the policy feels it coming. (With a flat -1 above LIMIT, PPO learned
        // to rush in and pay the fine.)
        reward = std::max(1 - err / 10, -1.0) - 0.02 * (a - last_) * (a - last_)
               - 3.0 * std::max(top - SOFT, 0.0) - (top > LIMIT ? 50.0 : 0.0);
        last_ = a; t++;
        observe();
    }

    const Sim& sim() const { return sim_; }
    double sway() const { return sway_; }
    double omega() const { return omega_; }
    double phase() const { return phase_; }
    int delay() const { return delay_; }

private:
    Sim nominal_, sim_, belief_;
    TaskRange range_;
    std::mt19937_64 rng_;
    std::deque<double> readings_;
    VecN qref_{};
    double zref_ = 0, z0_ = 0, last_ = 0, sway_ = 0, omega_ = 0, phase_ = 0;
    int delay_ = 0;

    static V3 tip_of(const Sim& s) { return s.world(s.balls[0].link, s.balls[0].pos); }

    // Low-level 1 kHz controller, the same for every policy: tool target -> joint targets -> torques.
    void control(double vz) {
        const int n = sim_.n(), link = sim_.balls[0].link;
        sim_.kinematics();
        double z = tip_of(sim_).z;
        // Keep the target within 8 cm of the tool so it cannot run away.
        if ((zref_ + vz * sim_.dt < z - 0.08 && vz < 0) || (zref_ + vz * sim_.dt > z + 0.08 && vz > 0) || (zref_ > z0_ && vz > 0)) vz = 0;
        belief_.q = qref_; belief_.kinematics();
        V3 p = tip_of(belief_);
        VecN qd = tool_velocity(belief_, link, p, {0, 0, vz});
        for (int i = 0; i < n; i++) qref_[i] += sim_.dt * qd[i];
        zref_ += vz * sim_.dt;
        belief_.q = sim_.q;
        Command c; c.q = qref_; c.v = qd; c.ff = gravity_torque(belief_);
        for (int i = 0; i < n; i++) { c.kp[i] = range_.joint_kp; c.kd[i] = range_.joint_kd; }
        apply_command(sim_, c);
    }

    void observe() {
        std::normal_distribution<double> noise(0, 1);
        sim_.kinematics();
        V3 p = tip_of(sim_);
        VecN J = sim_.jacobian(sim_.balls[0].link, p, {0, 0, 1});
        double vz = 0; for (int i = 0; i < sim_.n(); i++) vz += J[i] * sim_.v[i];
        double f = readings_.front() + 0.3 * noise(rng_);
        std::copy(obs.begin() + FRAME, obs.end(), obs.begin());
        double* o = obs.data() + OBS - FRAME;
        o[0] = f / 10; o[1] = (target - f) / 10; o[2] = vz / 0.1 + 0.02 * noise(rng_);
        o[3] = (zref_ - p.z) / 0.02; o[4] = last_; o[5] = target / 10;
    }
};

class VecPressEnv {
public:
    std::vector<PressEnv> envs;
    int threads;
    VecPressEnv(const Sim& nominal, int n, const TaskRange& r, int threads_) : envs(n, PressEnv(nominal, r)), threads(std::max(1, threads_)) {}
    template <class F> void each(F f) {
        std::vector<std::thread> pool;
        size_t n = envs.size();
        for (int k = 1; k < threads; k++) pool.emplace_back([&, k] { for (size_t i = k; i < n; i += threads) f(i); });
        for (size_t i = 0; i < n; i += threads) f(i);
        for (auto& t : pool) t.join();
    }
};

}  // namespace first_contact
