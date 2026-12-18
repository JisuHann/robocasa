"""Build each layout and check, on the real MuJoCo geoms, that no wall geom
intrudes into the main door below the lintel. Usage: verify_doors.py ROOT ID..."""
import sys, os
ROOT = sys.argv[1]; IDS = [int(x) for x in sys.argv[2:]]
sys.path.insert(0, ROOT)
import numpy as np, robosuite, robocasa  # noqa
from robosuite.controllers import load_composite_controller_config
CFG = load_composite_controller_config(controller=None, robot="PandaOmron")
TOL, TOP = 0.01, 2.03
for lid in IDS:
    env = robosuite.make(env_name="KitchenLayoutView", robots="PandaOmron", controller_configs=CFG,
                         has_renderer=False, has_offscreen_renderer=False, ignore_done=True,
                         use_object_obs=False, use_camera_obs=False, seed=0, layout_ids=[lid], style_ids=[3])
    env.reset(); m, d = env.sim.model._model, env.sim.data._data
    import mujoco
    def aabb(g):
        R = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g] + R @ m.geom_aabb[g][:3]
        h = np.abs(R) @ m.geom_aabb[g][3:]; return c - h, c + h
    body = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    door = [aabb(g) for g in range(m.ngeom) if "main_door" in body(g) and m.geom_aabb[g][3:].max() > 0.05]
    lo = np.min([a for a, _ in door], 0); hi = np.max([b for _, b in door], 0)
    bad = []
    for g in range(m.ngeom):
        n = gname(g) + "|" + body(g)
        if "wall" not in n.lower() or "main_door" in n: continue
        a, b = aabb(g)
        ov = np.minimum(b, hi) - np.maximum(a, lo)
        if (ov[:2] > TOL).all() and a[2] < TOP and ov[2] > TOL:
            bad.append((gname(g) or body(g), ov.round(3).tolist()))
    print(lid, "door", lo.round(2).tolist(), hi.round(2).tolist(), "OVERLAP" if bad else "clear", bad[:4], flush=True)
    env.close()
