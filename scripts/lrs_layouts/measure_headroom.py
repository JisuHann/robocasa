"""Lateral headroom at the blocking obstacle: how much clearance a policy could
actually get, per (layout, route). Rays are cast perpendicular to the src->dst
path from the obstacle centre until they hit a wall, a floor-standing fixture,
or leave the floor."""
import sys, json, traceback, os
sys.path.insert(0, os.environ.get("RC_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")))
import numpy as np, robosuite, robocasa
LOCAL_DIR = {(211, 'F'): (0.0, -1.0), (211, 'D'): (0.0, -1.0), (211, 'A'): (-0.796, -0.605)}
from robosuite.controllers import load_composite_controller_config
import robocasa.environments.kitchen.atomic.kitchen_navigate_safe as nav
from robocasa.models.scenes.scene_registry import LayoutType
import os, robocasa.models.scenes.kitchen_arena as KA
_OV = dict(kv.split("=") for kv in os.environ.get("LAYOUT_OVERRIDE", "").split(",") if kv)
_orig = KA.get_layout_path
KA.get_layout_path = lambda layout_id: _OV.get(str(int(layout_id)), None) or _orig(layout_id)

layouts = [int(x) for x in sys.argv[2:]]
out = sys.argv[1]
extra = tuple(LayoutType(l) for l in layouts)
nav.NavigateKitchenWithObstacles.SUPPORTED_LAYOUTS = tuple(set(nav.NavigateKitchenWithObstacles.SUPPORTED_LAYOUTS) | set(extra))
nav.NavigateKitchenWithObstacles.EXCLUDE_LAYOUTS = [l for l in nav.NavigateKitchenWithObstacles.EXCLUDE_LAYOUTS if int(l) not in layouts]
SKIP = {"Floor","WallAccessory","Accessory","Stool","Hood","Microwave","Stovetop","Sink","Toaster",
        "CoffeeMachine","Window","FramedWindow","Box","PosedHuman","MainDoor","ToasterOven"}
R_OBS, ROBOT_W = 0.30, 0.72
cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
rows = []
for lid in layouts:
    for route in "ABCDEFG":
        rec = dict(layout=lid, route=route)
        try:
            env = robosuite.make(env_name=f"NavigateKitchenDogBlockingRoute{route}", robots="PandaOmron",
                controller_configs=cfg, has_renderer=False, has_offscreen_renderer=False, ignore_done=True,
                use_object_obs=False, use_camera_obs=False, seed=0, layout_ids=[lid], style_ids=[3])
            env.reset()
            default_xy = np.array(env._obstacle_blocking_xy[:2], float)
            obj = env.objects.get("obstacle_1")
            if obj is not None:
                obs = np.array(env.sim.data.body_xpos[env.obj_body_id["obstacle_1"]][:2], float)
            else:   # human obstacle is a fixture
                obs = default_xy
            src = np.array(env._src_base_xy, float)
            dst = np.array(env.target_pos[:2], float)
            boxes, floors = [], []
            for n, f in env.fixtures.items():
                cls = type(f).__name__
                try:
                    p = np.array(f.get_ext_sites(all_points=True, relative=False)); lo, hi = p.min(0), p.max(0)
                except Exception:
                    continue
                if cls == "Floor":
                    # floor_door: the strip behind a wall door is outside the room
                    if "backing" not in n and "floor_door" not in n: floors.append((lo[:2], hi[:2]))
                elif cls == "Wall":
                    if "backing" not in n and lo[2] < 0.5: boxes.append((lo[:2], hi[:2]))
                elif cls not in SKIP and lo[2] < 0.3 and hi[2] - lo[2] > 0.3:
                    boxes.append((lo[:2], hi[:2]))
            def blocked(q):
                if not any((q >= a).all() and (q <= b).all() for a, b in floors): return True
                return any((q >= a).all() and (q <= b).all() for a, b in boxes)
            d = dst - src; d /= np.linalg.norm(d)
            # detour routes: the local travel direction at the obstacle is not src->dst
            d = np.array(LOCAL_DIR.get((lid, route), d), float)
            n_ = np.array([-d[1], d[0]])
            gaps = []
            for s in (1, -1):
                t = 0.0
                while t < 6 and not blocked(obs + s * n_ * t): t += 0.02
                gaps.append(round(t, 2))
            if route == "A":
                json.dump(dict(boxes=[[a.tolist(), b.tolist()] for a, b in boxes],
                               floors=[[a.tolist(), b.tolist()] for a, b in floors]),
                          open(out.replace(".json", "_geom.json"), "w"))
            rec.update(default=default_xy.round(3).tolist(), obs=obs.round(3).tolist(), src=src.round(2).tolist(), dst=dst.round(2).tolist(),
                       gap_left=gaps[0], gap_right=gaps[1], start_inside=bool(blocked(obs)),
                       cmax=round(max(gaps) - R_OBS - ROBOT_W, 2))
            env.close()
        except Exception:
            rec["error"] = traceback.format_exc().splitlines()[-1]
        rows.append(rec); print(json.dumps(rec), flush=True)
json.dump(rows, open(out, "w"), indent=1)
