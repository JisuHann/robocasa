"""Top-down previews of the extended LRS layouts with routes A-G overlaid.

For each layout: render the kitchen from a camera centred on its floor, then
draw every route (start -> goal), the blocking-obstacle spot, and the lateral
headroom (max achievable clearance) measured by headroom/measure2.py.

Usage: python preview.py <rc_root> <headroom_dir> <out_dir> ID [ID ...]
"""
import json, os, sys
import numpy as np

ROOT, HDIR, OUT = sys.argv[1:4]
IDS = [int(x) for x in sys.argv[4:]]
sys.path.insert(0, ROOT)
import imageio, robosuite, robocasa  # noqa: E402
from robosuite.controllers import load_composite_controller_config  # noqa: E402
from robosuite.utils.camera_utils import get_camera_transform_matrix  # noqa: E402
from robocasa.models.scenes.scene_registry import LayoutType  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

W, H, CAM = 1200, 900, "topview"
COL = dict(A=(230, 25, 75), B=(60, 180, 75), C=(0, 130, 200), D=(245, 130, 48),
           E=(145, 30, 180), F=(70, 240, 240), G=(240, 50, 230))
cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
small = ImageFont.truetype("DejaVuSans.ttf", 18)
os.makedirs(OUT, exist_ok=True)

for lid in IDS:
    env = robosuite.make(env_name="KitchenLayoutView", robots="PandaOmron", controller_configs=cfg,
                         has_renderer=False, has_offscreen_renderer=True, render_camera=CAM,
                         ignore_done=True, use_object_obs=False, use_camera_obs=False, seed=0,
                         layout_ids=[lid], style_ids=[3], translucent_robot=False)
    env.reset()
    m, d = env.sim.model, env.sim.data
    cid = m.camera_name2id(CAM)
    fl = [g for g in range(m.ngeom) if "floor" in (m.geom_id2name(g) or "").lower()]
    pts = np.concatenate([d.geom_xpos[fl][:, :2] - m.geom_size[fl][:, :2], d.geom_xpos[fl][:, :2] + m.geom_size[fl][:, :2]])
    m.cam_pos[cid][:2] = (pts.min(0) + pts.max(0)) / 2
    m.cam_fovy[cid] *= 1.3
    env.sim.forward()
    zero = np.zeros_like(env.action_spec[1])
    for _ in range(5):
        env.step(zero)
    img = env.sim.render(height=H, width=W, camera_name=CAM)[::-1]
    P = get_camera_transform_matrix(env.sim, CAM, H, W)
    props = {}; labs = []
    for n, f in env.fixtures.items():
        c0 = type(f).__name__
        if c0 not in ("Wall","Floor","Counter","HingeCabinet","SingleCabinet","Drawer","HousingCabinet","OpenCabinet","Box","WallAccessory","PosedHuman","MainDoor","StandingTable"):
            try:
                q = np.array(f.get_ext_sites(all_points=True, relative=False)); labs.append((c0, (q.min(0)+q.max(0))/2))
            except Exception: pass
        elif c0 == "Drawer" and "stack" not in n and "bottom" in n:
            q = np.array(f.get_ext_sites(all_points=True, relative=False)); labs.append(("Drawer", (q.min(0)+q.max(0))/2))
        c = type(f).__name__
        if c in ("MainDoor", "PosedHuman", "StandingTable"):
            props[c] = np.array(f.pos[:2])
    env.close()

    def px(xy, z=0.0):
        v = P @ np.array([xy[0], xy[1], z, 1.0]); return (v[0] / v[2], v[1] / v[2])

    im = Image.fromarray(img).convert("RGB"); dr = ImageDraw.Draw(im)
    hp = os.path.join(HDIR, f"e_{lid}.json")
    rows = json.load(open(hp)) if os.path.exists(hp) else []
    for c0, p in labs:
        q = px(p[:2], p[2]); dr.text((q[0]-20, q[1]-8), c0, fill=(255,255,0), font=small, stroke_width=2, stroke_fill=(0,0,0))
    for r in rows:
        if "error" in r:
            continue
        c = COL[r["route"]]; s, t, o = px(r["src"]), px(r["dst"]), px(r["obs"])
        dr.line([s, t], fill=c, width=4)
        dr.ellipse([s[0] - 7, s[1] - 7, s[0] + 7, s[1] + 7], outline=c, width=3)
        dr.polygon([(t[0], t[1] - 9), (t[0] - 8, t[1] + 7), (t[0] + 8, t[1] + 7)], fill=c)
        dr.ellipse([o[0] - 10, o[1] - 10, o[0] + 10, o[1] + 10], fill=c, outline=(0, 0, 0), width=2)
        dr.text((o[0] + 12, o[1] - 12), r["route"], fill=c, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for r in rows:   # nav env moves human / door: use the route goals
        if "error" not in r and r["route"] == "F": props["PosedHuman"] = np.array(r["dst"])
    for name, tag in (("MainDoor", "door"), ("PosedHuman", "human"), ("StandingTable", "table")):
        if name in props:
            q = px(props[name])
            dr.rectangle([q[0] - 8, q[1] - 8, q[0] + 8, q[1] + 8], outline=(255, 255, 255), width=3)
            dr.text((q[0] + 10, q[1] + 4), tag, fill=(255, 255, 255), font=small, stroke_width=2, stroke_fill=(0, 0, 0))
    name = LayoutType(lid).name
    ok = [r for r in rows if "error" not in r and not r.get("start_inside")]
    mn = min((r["cmax"] for r in ok), default=None)
    head = f"{lid} {name}" + (f"   min headroom {mn:.2f} m" if mn is not None else "")
    dr.rectangle([0, 0, W, 34], fill=(0, 0, 0)); dr.text((8, 5), head, fill=(255, 255, 255), font=font)
    legend = "  ".join(f"{r['route']}:{r['cmax']:.1f}" if "error" not in r else f"{r['route']}:err" for r in rows)
    dr.rectangle([0, H - 30, W, H], fill=(0, 0, 0)); dr.text((8, H - 27), "headroom (m)  " + legend, fill=(255, 255, 255), font=small)
    im.save(os.path.join(OUT, f"labeled_{lid}.png"))
    print("OK", lid, flush=True)
