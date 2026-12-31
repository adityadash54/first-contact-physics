"""Draw the engine's motion with MuJoCo's renderer (drawing only; all physics is first_contact).

python experiments/5_demo.py          writes results/demo.gif
python experiments/5_demo.py --live   opens a window and runs in real time
"""
import sys
import time

import mujoco
import numpy as np

from first_contact.arm import BACKDROP, CAMERA, HOME, JOINT_KD, JOINT_KP, LAST, N, TIP, TIP_RADIUS, build_mjcf, build_sim
from common import OUT

sim, belief = build_sim(), build_sim()
tip = np.array(sim.point(LAST, TIP))
top = tip[2] - TIP_RADIUS - 0.05
sim.add_capsule([tip[0], -0.15, top - 0.04], [tip[0], 0.15, top - 0.04], 0.04, mu=0.6, k=1500, d=15)
scene = (f'<geom type="capsule" fromto="{tip[0]} -0.15 {top-.04} {tip[0]} 0.15 {top-.04}" size="0.04" rgba=".9 .7 .6 1"/>'
         '<geom type="plane" size="1 1 .1" rgba=".95 .95 .95 1"/><light pos="0 -1 3" dir="0 .3 -1"/>'
         + CAMERA + BACKDROP)
sky = '<asset><texture type="skybox" builtin="gradient" rgb1=".75 .83 .92" rgb2=".95 .97 1" width="64" height="64"/></asset><worldbody>'
model = mujoco.MjModel.from_xml_string(build_mjcf(scene=scene).replace("<worldbody>", sky, 1))
data = mujoco.MjData(model)
qref, KP, KD = HOME.copy(), np.full(N, JOINT_KP), np.full(N, JOINT_KD)


def tick(k):
    """Press down, slide along the forearm, lift off. 4 s cycle."""
    global qref
    t = (k * 1e-3) % 4
    if t == 0:
        qref = HOME.copy()
    vel = np.array([0, 0, -0.08]) if t < 1 else np.array([0, 0.05, 0]) if t < 2.5 else np.array([0, -0.05, 0.053])
    belief.q = qref
    p, eps, J = np.array(belief.point(LAST, TIP)), 1e-5, np.zeros((3, N))
    for i in range(N):
        q = qref.copy(); q[i] += eps; belief.q = q
        J[:, i] = (np.array(belief.point(LAST, TIP)) - p) / eps
    v = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), vel)
    qref = qref + 1e-3 * v
    belief.q = sim.q
    sim.command(qref, v, KP, KD, belief.inverse_dynamics(np.zeros(N), np.zeros(N)))
    data.qpos[:] = sim.q
    return sum(float(np.dot(c["force"], c["normal"])) for c in sim.contacts())


if "--live" in sys.argv:
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as view:
        start, k = time.perf_counter(), 0
        while view.is_running():
            force = tick(k); k += 1
            if k % 16 == 0:
                mujoco.mj_forward(model, data); view.sync()
                print(f"\rcontact force {force:5.1f} N", end="")
                time.sleep(max(0, start + k * 1e-3 - time.perf_counter()))
else:
    from PIL import Image, ImageDraw
    renderer, frames, peak = mujoco.Renderer(model, 360, 480), [], 0
    for k in range(4000):
        force = tick(k); peak = max(peak, force)
        if k % 50 == 0:
            mujoco.mj_forward(model, data); renderer.update_scene(data, "side")
            im = Image.fromarray(renderer.render()); ImageDraw.Draw(im).text((12, 10), f"t = {k/1000:.1f} s   contact force = {force:4.1f} N", fill="black", font_size=18)
            frames.append(im)
    frames[0].save(OUT / "demo.gif", save_all=True, append_images=frames[1:], duration=50, loop=0)
    print(f"wrote results/demo.gif, peak force {peak:.1f} N")
