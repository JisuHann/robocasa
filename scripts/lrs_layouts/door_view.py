"""Perspective close-up of each layout's main door from inside the room."""
import sys, os, json
ROOT, ADAPT_SUMMARY, OUT = sys.argv[1:4]; IDS = [int(x) for x in sys.argv[4:]]
sys.path.insert(0, ROOT)
import numpy as np, robosuite, robocasa, mujoco  # noqa
from robosuite.controllers import load_composite_controller_config
from PIL import Image, ImageDraw, ImageFont
CFG = load_composite_controller_config(controller=None, robot="PandaOmron")
S = json.load(open(ADAPT_SUMMARY)); font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
os.makedirs(OUT, exist_ok=True)
for lid in IDS:
    rec = S[str(lid - 200)]
    env = robosuite.make(env_name="KitchenLayoutView", robots="PandaOmron", controller_configs=CFG,
                         has_renderer=False, has_offscreen_renderer=True, ignore_done=True,
                         use_object_obs=False, use_camera_obs=False, seed=0, layout_ids=[lid], style_ids=[3],
                         translucent_robot=False)
    env.reset()
    # park the robot far away so it does not hide the door
    m, d = env.sim.model._model, env.sim.data._data
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, 800); m.vis.global_.offheight = max(m.vis.global_.offheight, 600)
    r = mujoco.Renderer(m, 600, 800)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    door, n = np.array(rec["door"]), np.array(rec["door_inward"], float)
    cam.lookat[:] = [door[0], door[1], 1.0]; cam.distance = 3.2; cam.elevation = -12
    cam.azimuth = float(np.degrees(np.arctan2(-n[1], -n[0])))   # camera sits on the inward side looking out
    r.update_scene(d, camera=cam); img = Image.fromarray(r.render())
    ImageDraw.Draw(img).text((8, 6), f"{lid} door (inward {rec['door_inward']})", fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    img.save(os.path.join(OUT, f"door_{lid}.png")); r.close(); env.close(); print("OK", lid, flush=True)
