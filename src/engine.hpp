// first_contact: a small real-time physics engine for a robot arm in contact with its surroundings.
//
// One step does five things:
//   1. forward kinematics            where is every link?
//   2. mass matrix M(q) and bias h   how heavy does the arm feel; gravity + Coriolis
//   3. free velocity                 where would the arm go with no contact?
//   4. constraint solve (PGS)        contact, friction, joint limits, dry joint friction
//   5. semi-implicit Euler           update velocity first, then position with the new velocity
//
// All quantities are in the world frame, SI units.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace first_contact {

// ---------- 3D math ----------
struct V3 {
    double x = 0, y = 0, z = 0;
    V3 operator+(const V3& b) const { return {x + b.x, y + b.y, z + b.z}; }
    V3 operator-(const V3& b) const { return {x - b.x, y - b.y, z - b.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
    V3& operator+=(const V3& b) { x += b.x; y += b.y; z += b.z; return *this; }
};
inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }

struct M3 {
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static M3 zero() { M3 r; for (auto& row : r.m) for (double& v : row) v = 0; return r; }
    V3 operator*(const V3& v) const {
        return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
                m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
                m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
    }
    M3 operator*(const M3& b) const {
        M3 r = zero();
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++)
            r.m[i][j] += m[i][k] * b.m[k][j];
        return r;
    }
    M3 operator+(const M3& b) const {
        M3 r; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r.m[i][j] = m[i][j] + b.m[i][j];
        return r;
    }
    M3 T() const { M3 r; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r.m[i][j] = m[j][i]; return r; }
};
inline M3 diag(const V3& d) { M3 r = M3::zero(); r.m[0][0] = d.x; r.m[1][1] = d.y; r.m[2][2] = d.z; return r; }

// Rotation by angle q about a unit axis (Rodrigues' formula).
inline M3 axis_rot(const V3& a, double q) {
    double c = std::cos(q), s = std::sin(q), t = 1 - c;
    M3 r;
    r.m[0][0] = t * a.x * a.x + c;       r.m[0][1] = t * a.x * a.y - s * a.z; r.m[0][2] = t * a.x * a.z + s * a.y;
    r.m[1][0] = t * a.x * a.y + s * a.z; r.m[1][1] = t * a.y * a.y + c;       r.m[1][2] = t * a.y * a.z - s * a.x;
    r.m[2][0] = t * a.x * a.z - s * a.y; r.m[2][1] = t * a.y * a.z + s * a.x; r.m[2][2] = t * a.z * a.z + c;
    return r;
}
// Parallel-axis theorem: inertia of a point mass m at offset d.
inline M3 point_inertia(double m, const V3& d) {
    double d2 = dot(d, d);
    M3 r = M3::zero();
    double v[3] = {d.x, d.y, d.z};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r.m[i][j] = m * ((i == j ? d2 : 0) - v[i] * v[j]);
    return r;
}

// ---------- model ----------
constexpr int MAXN = 8;
using VecN = std::array<double, MAXN>;
using MatN = std::array<VecN, MAXN>;

struct Link {
    bool prismatic = false;   // sliding joint instead of a hinge
    V3 offset;                // joint origin in the parent frame
    V3 axis{0, 0, 1};         // joint axis (unit)
    double mass = 1;
    V3 com;                   // centre of mass in the link frame
    V3 inertia{1e-3, 1e-3, 1e-3};  // principal inertia about the com, axes along the link frame
    double damping = 0;       // N m s/rad
    double friction = 0;      // dry (Coulomb) joint friction, N m
    double armature = 0;      // reflected motor inertia
    double lo = -1e9, hi = 1e9, tau_max = 1e9;
};

// A collision sphere carried by a link.
struct Ball { int link; V3 pos; double radius; };

// Things to touch: a plane, or a capsule (e.g. a forearm). Both are springy: stiffness k, damping d.
struct Surface {
    bool capsule = false;
    V3 a, b;              // capsule end points; for a plane: a = point, b = unit normal
    double radius = 0;
    double mu = 0.5, k = 1e5, d = 100;
    V3 vel;               // how fast the surface itself is moving
    double k2 = 0;        // stiffening: force = k * depth + k2 * depth^2 (skin gets harder as you press)
};

struct Contact { V3 point, normal, force; double depth; int surface, ball; };

// ---------- engine ----------
class Sim {
public:
    std::vector<Link> links;
    std::vector<Ball> balls;
    std::vector<Surface> surfaces;
    V3 gravity{0, 0, -9.81};
    double dt = 1e-3;
    int iterations = 60;
    double tolerance = 1e-10;  // stop early once no impulse changes by more than this
    VecN q{}, v{}, tau{};
    double time = 0;
    std::vector<Contact> contacts;
    int used_iterations = 0;

    int n() const { return (int)links.size(); }

    void check() const {
        if (links.empty() || n() > MAXN) throw std::runtime_error("need 1 to 8 links");
        for (auto& b : balls) if (b.link < 0 || b.link >= n()) throw std::runtime_error("bad ball link");
        if (!(dt > 0)) throw std::runtime_error("dt must be positive");
    }

    // 1. Forward kinematics: walk out from the base, placing each link on its parent.
    void kinematics() {
        M3 Rp; V3 op;
        for (int i = 0; i < n(); i++) {
            const Link& L = links[i];
            z_[i] = Rp * L.axis;
            o_[i] = op + Rp * L.offset;
            if (L.prismatic) { o_[i] += z_[i] * q[i]; R_[i] = Rp; }
            else R_[i] = Rp * axis_rot(L.axis, q[i]);
            c_[i] = o_[i] + R_[i] * L.com;
            I_[i] = R_[i] * diag(L.inertia) * R_[i].T();
            Rp = R_[i]; op = o_[i];
        }
    }

    // 2a. Recursive Newton-Euler: joint torques needed for acceleration qdd. O(n).
    //     Out: velocities and accelerations. Back: forces and moments.
    VecN inverse_dynamics(const VecN& qd, const VecN& qdd) const {
        V3 w, al, ap = gravity * -1.0, op;   // accelerating the base upward is the same as gravity
        std::array<V3, MAXN> F, N;
        for (int i = 0; i < n(); i++) {
            const Link& L = links[i];
            V3 r = o_[i] - op;
            V3 a = ap + cross(al, r) + cross(w, cross(w, r));
            if (L.prismatic) a += cross(w, z_[i]) * (2 * qd[i]) + z_[i] * qdd[i];
            else { al += z_[i] * qdd[i] + cross(w, z_[i] * qd[i]); w += z_[i] * qd[i]; }
            V3 rc = c_[i] - o_[i];
            F[i] = (a + cross(al, rc) + cross(w, cross(w, rc))) * L.mass;
            N[i] = I_[i] * al + cross(w, I_[i] * w);
            ap = a; op = o_[i];
        }
        VecN out{}; V3 f, m;                 // force and moment passed down from the next link
        for (int i = n() - 1; i >= 0; i--) {
            V3 arm = (i + 1 < n()) ? o_[i + 1] - o_[i] : V3{};
            m = N[i] + cross(c_[i] - o_[i], F[i]) + m + cross(arm, f);
            f = F[i] + f;
            out[i] = dot(z_[i], links[i].prismatic ? f : m);
        }
        return out;
    }

    // 2b. Composite-rigid-body mass matrix. Freeze every joint except j: links j..n-1 become one
    //     body. The force that accelerates it by one unit about joint j, felt at joint i, is M[i][j].
    MatN mass_matrix() const {
        MatN M{};
        double m = 0; V3 com; M3 I = M3::zero();
        for (int j = n() - 1; j >= 0; j--) {
            double m2 = m + links[j].mass;
            V3 c2 = m2 > 0 ? (com * m + c_[j] * links[j].mass) * (1 / m2) : c_[j];
            I = I + point_inertia(m, com - c2) + I_[j] + point_inertia(links[j].mass, c_[j] - c2);
            m = m2; com = c2;
            V3 F, N;
            if (links[j].prismatic) F = z_[j] * m;
            else { F = cross(z_[j], com - o_[j]) * m; N = I * z_[j]; }
            for (int i = 0; i <= j; i++)
                M[i][j] = M[j][i] = links[i].prismatic ? dot(z_[i], F) : dot(z_[i], N + cross(com - o_[i], F));
        }
        for (int i = 0; i < n(); i++) M[i][i] += links[i].armature;
        return M;
    }

    // Velocity of a world point on `link`, along dir, per unit joint speed.
    VecN jacobian(int link, const V3& p, const V3& dir) const {
        VecN J{};
        for (int i = 0; i <= link; i++)
            J[i] = links[i].prismatic ? dot(z_[i], dir) : dot(cross(z_[i], p - o_[i]), dir);
        return J;
    }
    V3 world(int link, const V3& local) const { return o_[link] + R_[link] * local; }
    M3 rotation(int link) const { return R_[link]; }

    void step() {
        kinematics();
        MatN L = mass_matrix();
        VecN h = inverse_dynamics(v, VecN{});

        // 3. Free velocity. Viscous damping goes in the matrix (implicit), so it can never blow up.
        VecN rhs{};
        for (int i = 0; i < n(); i++) {
            double t = std::clamp(tau[i], -links[i].tau_max, links[i].tau_max);
            rhs[i] = t - h[i] - links[i].damping * v[i];
            L[i][i] += dt * links[i].damping;
        }
        factor(L);
        solve(L, rhs);
        for (int i = 0; i < n(); i++) v[i] += dt * rhs[i];

        // 4. Constraints change that velocity by impulses.
        build_rows();
        solve_rows(L);

        for (Surface& S : surfaces) { S.a += S.vel * dt; if (S.capsule) S.b += S.vel * dt; }

        // 5. Position uses the NEW velocity (semi-implicit Euler): cheap, and energy stays bounded.
        for (int i = 0; i < n(); i++) q[i] += dt * v[i];
        time += dt;
    }

    double energy() {
        kinematics();
        MatN M = mass_matrix();
        double e = 0;
        for (int i = 0; i < n(); i++) {
            e -= links[i].mass * dot(gravity, c_[i]);
            for (int j = 0; j < n(); j++) e += 0.5 * v[i] * M[i][j] * v[j];
        }
        return e;
    }

private:
    std::array<M3, MAXN> R_, I_;
    std::array<V3, MAXN> o_, z_, c_;

    // One scalar constraint:  J v + bias + gamma * impulse >= 0  (or = 0), lo <= impulse <= hi.
    struct Row {
        VecN J{}, MiJ{};          // MiJ = M^-1 J^T
        double bias = 0, gamma = 0, lo = 0, hi = 0, impulse = 0, inv_eff = 0;
        int normal = -1;          // friction rows come in pairs and point at their normal row
        double mu = 0;
    };
    std::vector<Row> rows_;

    // In-place Cholesky, M = L L^T.
    void factor(MatN& A) const {
        for (int j = 0; j < n(); j++) {
            for (int k = 0; k < j; k++) A[j][j] -= A[j][k] * A[j][k];
            if (!(A[j][j] > 0)) throw std::runtime_error("mass matrix not positive definite");
            A[j][j] = std::sqrt(A[j][j]);
            for (int i = j + 1; i < n(); i++) {
                for (int k = 0; k < j; k++) A[i][j] -= A[i][k] * A[j][k];
                A[i][j] /= A[j][j];
            }
        }
    }
    void solve(const MatN& L, VecN& b) const {
        for (int i = 0; i < n(); i++) { for (int k = 0; k < i; k++) b[i] -= L[i][k] * b[k]; b[i] /= L[i][i]; }
        for (int i = n() - 1; i >= 0; i--) { for (int k = i + 1; k < n(); k++) b[i] -= L[k][i] * b[k]; b[i] /= L[i][i]; }
    }

    void collide() {
        contacts.clear();
        for (int bi = 0; bi < (int)balls.size(); bi++) {
            const Ball& b = balls[bi];
            V3 p = world(b.link, b.pos);
            for (int s = 0; s < (int)surfaces.size(); s++) {
                const Surface& S = surfaces[s];
                V3 nrm; double gap;
                if (S.capsule) {                       // nearest point on the capsule's centre line
                    V3 ab = S.b - S.a;
                    double t = std::clamp(dot(p - S.a, ab) / std::max(dot(ab, ab), 1e-12), 0.0, 1.0);
                    V3 d = p - (S.a + ab * t);
                    double len = norm(d);
                    nrm = len > 1e-9 ? d * (1 / len) : V3{0, 0, 1};
                    gap = len - S.radius - b.radius;
                } else { nrm = S.b; gap = dot(p - S.a, nrm) - b.radius; }
                if (gap < 0) contacts.push_back({p - nrm * b.radius, nrm, {}, -gap, s, bi});
            }
        }
    }

    void build_rows() {
        collide();
        rows_.clear();
        for (auto& c : contacts) {
            const Surface& S = surfaces[c.surface];
            int link = balls[c.ball].link;
            // Spring-damper contact written as a soft constraint. Same steady force as F = k * depth,
            // but solved implicitly, so a stiff surface does not force a tiny time step.
            Row r;
            r.J = jacobian(link, c.point, c.normal);
            // Skin that stiffens is handled by its tangent: force now, plus its slope times the motion.
            double force = (S.k + S.k2 * c.depth) * c.depth, slope = S.k + 2 * S.k2 * c.depth;
            r.gamma = 1 / (dt * (dt * slope + S.d));
            r.bias = -force / (dt * slope + S.d) - dot(S.vel, c.normal);
            r.hi = 1e18;                              // push only, never pull
            int normal = (int)rows_.size();
            rows_.push_back(r);
            V3 ref = std::fabs(c.normal.x) < 0.7 ? V3{1, 0, 0} : V3{0, 1, 0};
            V3 t1 = cross(c.normal, ref); t1 = t1 * (1 / norm(t1));
            V3 t2 = cross(c.normal, t1);
            for (const V3& t : {t1, t2}) {
                Row f; f.J = jacobian(link, c.point, t); f.normal = normal; f.mu = S.mu; f.bias = -dot(S.vel, t);
                rows_.push_back(f);
            }
        }
        for (int i = 0; i < n(); i++) {
            const Link& L = links[i];
            if (L.friction > 0) {                     // dry friction: try to stop the joint, up to a limit
                Row r; r.J[i] = 1; r.hi = L.friction * dt; r.lo = -r.hi; rows_.push_back(r);
            }
            // Joint limits: allow at most the speed that reaches the limit in one step.
            if (q[i] + dt * v[i] < L.lo) { Row r; r.J[i] = 1; r.bias = (q[i] - L.lo) / dt; r.bias = std::max(r.bias, -1.0); r.hi = 1e18; rows_.push_back(r); }
            if (q[i] + dt * v[i] > L.hi) { Row r; r.J[i] = -1; r.bias = (L.hi - q[i]) / dt; r.bias = std::max(r.bias, -1.0); r.hi = 1e18; rows_.push_back(r); }
        }
    }

    // Projected Gauss-Seidel: fix one constraint at a time, clamp its impulse, repeat.
    void solve_rows(const MatN& L) {
        for (Row& r : rows_) {
            r.MiJ = r.J;
            solve(L, r.MiJ);
            double eff = r.gamma;
            for (int i = 0; i < n(); i++) eff += r.J[i] * r.MiJ[i];
            r.inv_eff = eff > 1e-12 ? 1 / eff : 0;
        }
        auto speed = [&](const Row& r) { double s = 0; for (int i = 0; i < n(); i++) s += r.J[i] * v[i]; return s; };
        auto apply = [&](Row& r, double impulse) {
            double d = impulse - r.impulse; r.impulse = impulse;
            for (int i = 0; i < n(); i++) v[i] += r.MiJ[i] * d;
            return std::fabs(d);
        };
        used_iterations = 0;
        for (int it = 0; it < iterations && !rows_.empty(); it++) {
            double change = 0;
            for (size_t k = 0; k < rows_.size(); k++) {
                Row& r = rows_[k];
                double want = r.impulse - r.inv_eff * (speed(r) + r.bias + r.gamma * r.impulse);
                if (r.normal < 0) { change = std::max(change, apply(r, std::clamp(want, r.lo, r.hi))); continue; }
                // Friction pair: project onto the Coulomb disc |f_t| <= mu * f_n.
                Row& s = rows_[k + 1];
                double want2 = s.impulse - s.inv_eff * (speed(s) + s.bias);
                double cap = r.mu * rows_[r.normal].impulse, len = std::hypot(want, want2);
                double scale = len > cap ? cap / len : 1;
                change = std::max(change, apply(r, want * scale));
                change = std::max(change, apply(s, want2 * scale));
                k++;
            }
            used_iterations = it + 1;
            if (change < tolerance) break;
        }
        for (size_t c = 0; c < contacts.size(); c++) {
            V3 nrm = contacts[c].normal;
            V3 ref = std::fabs(nrm.x) < 0.7 ? V3{1, 0, 0} : V3{0, 1, 0};
            V3 t1 = cross(nrm, ref); t1 = t1 * (1 / norm(t1));
            V3 t2 = cross(nrm, t1);
            contacts[c].force = (nrm * rows_[3 * c].impulse + t1 * rows_[3 * c + 1].impulse + t2 * rows_[3 * c + 2].impulse) * (1 / dt);
        }
    }
};

}  // namespace first_contact
