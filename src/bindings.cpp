#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "env.hpp"
namespace py = pybind11;
using namespace first_contact;
using List = std::vector<double>;

static V3 v3(const List& a) { if (a.size() != 3) throw std::runtime_error("expected 3 numbers"); return {a[0], a[1], a[2]}; }
static List lst(const V3& a) { return {a.x, a.y, a.z}; }
static VecN vn(const Sim& s, const List& a) {
    if ((int)a.size() != s.n()) throw std::runtime_error("wrong number of joints");
    VecN r{}; std::copy(a.begin(), a.end(), r.begin()); return r;
}
static py::array_t<double> arr(const Sim& s, const VecN& a) { return py::array_t<double>(s.n(), a.data()); }

PYBIND11_MODULE(_core, m) {
    m.doc() = "first_contact C++ core";
    py::class_<PressResult>(m, "PressResult")
        .def_readonly("peak_force", &PressResult::peak_force).def_readonly("final_force", &PressResult::final_force)
        .def_readonly("touched", &PressResult::touched).def_readonly("ok", &PressResult::ok);
    py::class_<Sim>(m, "Sim")
        .def(py::init<>())
        .def("copy", [](const Sim& s) { return Sim(s); })
        .def("add_link", [](Sim& s, bool prismatic, List offset, List axis, double mass, List com, List inertia, double damping,
                            double friction, double armature, double lo, double hi, double tau_max) {
            V3 a = v3(axis); a = a * (1 / norm(a));
            s.links.push_back({prismatic, v3(offset), a, mass, v3(com), v3(inertia), damping, friction, armature, lo, hi, tau_max});
            s.check(); s.kinematics();
        }, py::arg("prismatic") = false, py::arg("offset") = List{0, 0, 0}, py::arg("axis") = List{0, 0, 1}, py::arg("mass") = 1.0,
           py::arg("com") = List{0, 0, 0}, py::arg("inertia") = List{1e-3, 1e-3, 1e-3}, py::arg("damping") = 0.0, py::arg("friction") = 0.0,
           py::arg("armature") = 0.0, py::arg("lo") = -1e9, py::arg("hi") = 1e9, py::arg("tau_max") = 1e9)
        .def("add_ball", [](Sim& s, int link, List pos, double radius) { s.balls.push_back({link, v3(pos), radius}); s.check(); })
        .def("add_plane", [](Sim& s, List point, List normal, double mu, double k, double d) {
            V3 nn = v3(normal); s.surfaces.push_back({false, v3(point), nn * (1 / norm(nn)), 0, mu, k, d}); },
            py::arg("point"), py::arg("normal"), py::arg("mu") = 0.5, py::arg("k") = 1e5, py::arg("d") = 100.0)
        .def("add_capsule", [](Sim& s, List a, List b, double r, double mu, double k, double d) {
            s.surfaces.push_back({true, v3(a), v3(b), r, mu, k, d}); },
            py::arg("a"), py::arg("b"), py::arg("radius"), py::arg("mu") = 0.5, py::arg("k") = 2000.0, py::arg("d") = 20.0)
        .def_property("q", [](Sim& s) { return arr(s, s.q); }, [](Sim& s, List a) { s.q = vn(s, a); })
        .def_property("v", [](Sim& s) { return arr(s, s.v); }, [](Sim& s, List a) { s.v = vn(s, a); })
        .def_property("tau", [](Sim& s) { return arr(s, s.tau); }, [](Sim& s, List a) { s.tau = vn(s, a); })
        .def_property("gravity", [](Sim& s) { return lst(s.gravity); }, [](Sim& s, List a) { s.gravity = v3(a); })
        .def_readwrite("dt", &Sim::dt).def_readwrite("iterations", &Sim::iterations).def_readwrite("tolerance", &Sim::tolerance)
        .def_readonly("time", &Sim::time).def_readonly("used_iterations", &Sim::used_iterations)
        .def_property_readonly("n", &Sim::n)
        .def("set_link", [](Sim& s, int i, py::kwargs kw) {
            Link& L = s.links.at(i);
            for (auto item : kw) {
                std::string k = py::str(item.first);
                if (k == "mass") L.mass = item.second.cast<double>();
                else if (k == "damping") L.damping = item.second.cast<double>();
                else if (k == "friction") L.friction = item.second.cast<double>();
                else if (k == "armature") L.armature = item.second.cast<double>();
                else if (k == "com") L.com = v3(item.second.cast<List>());
                else if (k == "inertia") L.inertia = v3(item.second.cast<List>());
                else throw std::runtime_error("unknown link field " + k);
            } })
        .def("get_link", [](Sim& s, int i) { Link& L = s.links.at(i); py::dict d;
            d["mass"] = L.mass; d["damping"] = L.damping; d["friction"] = L.friction; d["armature"] = L.armature;
            d["com"] = lst(L.com); d["inertia"] = lst(L.inertia); return d; })
        .def("set_surface_velocity", [](Sim& s, int i, List vel) { s.surfaces.at(i).vel = v3(vel); })
        .def("set_surface", [](Sim& s, int i, double mu, double k, double d, double k2) { auto& S = s.surfaces.at(i); S.mu = mu; S.k = k; S.d = d; S.k2 = k2; },
             py::arg("i"), py::arg("mu"), py::arg("k"), py::arg("d"), py::arg("k2") = 0.0)
        .def("step", [](Sim& s, int k) { for (int i = 0; i < k; i++) s.step(); }, py::arg("k") = 1)
        .def("command", [](Sim& s, List q, List v, List kp, List kd, List ff, int k) {
            Command c{vn(s, q), vn(s, v), vn(s, kp), vn(s, kd), vn(s, ff)};
            for (int i = 0; i < k; i++) { apply_command(s, c); s.step(); } },
            py::arg("q"), py::arg("v"), py::arg("kp"), py::arg("kd"), py::arg("ff"), py::arg("k") = 1)
        .def("mass_matrix", [](Sim& s) { s.kinematics(); MatN M = s.mass_matrix(); py::array_t<double> a({s.n(), s.n()});
            for (int i = 0; i < s.n(); i++) for (int j = 0; j < s.n(); j++) a.mutable_at(i, j) = M[i][j]; return a; })
        .def("inverse_dynamics", [](Sim& s, List qd, List qdd) { s.kinematics(); return arr(s, s.inverse_dynamics(vn(s, qd), vn(s, qdd))); })
        .def("tool_velocity", [](Sim& s, List want) { s.kinematics(); int l = s.balls.at(0).link;
            return arr(s, tool_velocity(s, l, s.world(l, s.balls[0].pos), v3(want))); })
        .def("point", [](Sim& s, int link, List p) { s.kinematics(); return lst(s.world(link, v3(p))); })
        .def("energy", &Sim::energy)
        .def("surfaces", [](Sim& s) { py::list out; for (auto& S : s.surfaces) { py::dict d; d["capsule"] = S.capsule; d["a"] = lst(S.a);
            d["b"] = lst(S.b); d["radius"] = S.radius;
            d["mu"] = S.mu; d["k"] = S.k; d["d"] = S.d; d["k2"] = S.k2; out.append(d); } return out; })
        .def("contacts", [](Sim& s) { py::list out; for (auto& c : s.contacts) { py::dict d; d["point"] = lst(c.point); d["normal"] = lst(c.normal);
            d["force"] = lst(c.force); d["depth"] = c.depth; d["surface"] = c.surface; d["ball"] = c.ball; out.append(d); } return out; })
        .def("run_realtime", [](Sim& s, List q, List kp, List kd, double seconds, double spin_us) {
            Command c; c.q = vn(s, q); c.kp = vn(s, kp); c.kd = vn(s, kd);
            LoopStats r; { py::gil_scoped_release nogil; r = run_realtime(s, c, seconds, spin_us); }
            py::dict d; d["compute_us"] = r.compute_us; d["late_us"] = r.late_us; d["missed"] = r.missed;
            d["wall_s"] = r.wall_s; d["sim_s"] = r.sim_s; return d; },
            py::arg("q"), py::arg("kp"), py::arg("kd"), py::arg("seconds"), py::arg("spin_us") = 200.0);
    m.def("press_batch", [](std::vector<Sim> robots, const Sim& belief, double kp, double kd, double speed, double travel, double seconds,
                            std::vector<int> latency, int threads) {
        if (latency.size() != robots.size()) throw std::runtime_error("one latency per robot");
        for (auto& r : robots) if (r.balls.empty()) throw std::runtime_error("robot needs a contact ball");
        py::gil_scoped_release nogil; return run_press_batch(robots, belief, kp, kd, speed, travel, seconds, latency, threads); });
    py::class_<TaskRange>(m, "TaskRange").def(py::init<>())
        .def_readwrite("log_k_lo", &TaskRange::log_k_lo).def_readwrite("log_k_hi", &TaskRange::log_k_hi)
        .def_readwrite("sway", &TaskRange::sway).def_readwrite("sway_hz", &TaskRange::sway_hz).def_readwrite("delay_ms", &TaskRange::delay_ms)
        .def_readwrite("stiffen", &TaskRange::stiffen).def_readwrite("cap", &TaskRange::cap).def_readwrite("retreat", &TaskRange::retreat).def_readwrite("k_lo", &TaskRange::k_lo).def_readwrite("k_hi", &TaskRange::k_hi)
        .def_readwrite("k2_lo", &TaskRange::k2_lo).def_readwrite("k2_hi", &TaskRange::k2_hi)
        .def_readwrite("joint_kp", &TaskRange::joint_kp).def_readwrite("joint_kd", &TaskRange::joint_kd);
    using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
    auto field = [](VecPressEnv& e, auto get) { py::array_t<double> a(e.envs.size()); for (size_t i = 0; i < e.envs.size(); i++) a.mutable_at(i) = get(e.envs[i]); return a; };
    auto obs = [](VecPressEnv& e) { py::array_t<double> a({(int)e.envs.size(), (int)PressEnv::OBS});
        for (size_t i = 0; i < e.envs.size(); i++) std::copy(e.envs[i].obs.begin(), e.envs[i].obs.end(), a.mutable_data(i, 0)); return a; };
    py::class_<VecPressEnv>(m, "VecPressEnv")
        .def(py::init<const Sim&, int, const TaskRange&, int>(), py::arg("nominal"), py::arg("n"), py::arg("range") = TaskRange(), py::arg("threads") = 1)
        .def("reset", [obs](VecPressEnv& e, std::vector<uint64_t> seeds) {
            if (seeds.size() != e.envs.size()) throw std::runtime_error("one seed per env");
            { py::gil_scoped_release g; e.each([&](size_t i) { e.envs[i].reset(seeds[i]); }); } return obs(e); })
        .def("step", [obs](VecPressEnv& e, Arr a) {
            if ((size_t)a.size() != e.envs.size()) throw std::runtime_error("one action per env");
            const double* p = a.data(); { py::gil_scoped_release g; e.each([&](size_t i) { e.envs[i].step(p[i]); }); } return obs(e); })
        .def_property_readonly("reward", [field](VecPressEnv& e) { return field(e, [](PressEnv& x) { return x.reward; }); })
        .def_property_readonly("force", [field](VecPressEnv& e) { return field(e, [](PressEnv& x) { return x.force; }); })
        .def_property_readonly("target", [field](VecPressEnv& e) { return field(e, [](PressEnv& x) { return x.target; }); })
        .def_property_readonly("peak", [field](VecPressEnv& e) { return field(e, [](PressEnv& x) { return x.peak; }); })
        .def_property_readonly("stiffness", [field](VecPressEnv& e) { return field(e, [](PressEnv& x) { return x.stiffness; }); })
        .def("scenario", [](VecPressEnv& e, int i) { auto& x = e.envs.at(i); py::dict d; d["sway"] = x.sway(); d["omega"] = x.omega();
            d["phase"] = x.phase(); d["delay"] = x.delay(); d["target"] = x.target; return d; })
        .def("sim", [](VecPressEnv& e, int i) { return Sim(e.envs.at(i).sim()); })
        .def_property_readonly_static("OBS", [](py::object) { return (int)PressEnv::OBS; })
        .def_property_readonly_static("HORIZON", [](py::object) { return (int)PressEnv::HORIZON; })
        .def_property_readonly_static("LIMIT", [](py::object) { return (double)PressEnv::LIMIT; });
}
