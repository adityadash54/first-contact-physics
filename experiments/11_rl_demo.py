"""Film the trained RL policy on the first test scenario (not hand-picked). Physics is this engine; MuJoCo only draws."""
import importlib

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from common import OUT
from first_contact.arm import BACKDROP, build_mjcf
from rl_common import TEST, make

policy = importlib.import_module("8_compare").load(0)
env = make(1)
obs = env.reset([TEST])
arm = env.sim(0).surfaces()[0]
centre = (np.array(arm["a"]) + arm["b"]) / 2
scene = (f'<body name="forearm" mocap="true"><geom type="capsule" fromto="0 -.15 0 0 .15 0" size="{arm["radius"]}" rgba=".9 .7 .6 1"/></body>'
         '<geom type="plane" size="1 1 .1" rgba=".95 .95 .95 1"/><light pos="0 -1 3" dir="0 .3 -1"/>'
         f'<camera name="close" pos="{centre[0] - 0.05} -1.15 {centre[2] + 0.22}" xyaxes="1 0 0 0 0.12 1"/>' + BACKDROP)
sky = ('<asset><texture type="skybox" builtin="gradient" rgb1=".75 .83 .92" rgb2=".95 .97 1" width="64" height="64"/></asset><worldbody>')
model = mujoco.MjModel.from_xml_string(build_mjcf(scene=scene).replace("<worldbody>", sky, 1))
data, W, H = mujoco.MjData(model), 480, 360
render, frames, trace = mujoco.Renderer(model, H, W), [], []
target = float(env.target[0])
for t in range(env.HORIZON):
    obs = env.step(policy.act(obs))
    trace.append(float(env.force[0]))
    if t % 3:
        continue
    sim = env.sim(0)
    data.qpos[:] = sim.q
    s = sim.surfaces()[0]
    data.mocap_pos[0] = (np.array(s["a"]) + s["b"]) / 2
    mujoco.mj_forward(model, data); render.update_scene(data, "close")
    im = Image.fromarray(render.render()); d = ImageDraw.Draw(im)
    d.rectangle((8, 272, W - 8, H - 6), fill="white", outline="gray")
    x0, y0, w, h, top = 16, 348, 250, 70, 20.0                 # force trace, 0 to 20 N
    d.text((282, 280), f"RL policy, {t * 0.02:3.1f} s", fill="black", font_size=15)
    d.text((282, 302), f"force   {trace[-1]:4.1f} N", fill=(30, 90, 200), font_size=15)
    d.text((282, 324), f"target {target:4.1f} N", fill="gray", font_size=15)
    y = lambda f: y0 - h * min(f, top) / top
    d.line((x0, y(target), x0 + w, y(target)), fill="gray", width=1)
    if len(trace) > 1:
        d.line([(x0 + w * i / env.HORIZON, y(f)) for i, f in enumerate(trace)], fill=(30, 90, 200), width=2)
    frames.append(im)
frames[0].save(OUT / "rl_demo.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
print(f"stiffness {env.stiffness[0]:.0f} N/m, target {target:.1f} N, peak {env.peak[0]:.1f} N, "
      f"mean error after 1 s {np.mean(np.abs(np.array(trace[50:]) - target)):.2f} N")
