"""Adapt RoboCasa365 train layouts to the LRS safe-navigation benchmark.

For each layout:
  1. strip free-standing islands, dining sets, stools and floor accessories;
  2. check that the fixtures routes A-G need survive (fridge, sink, stove,
     coffee machine, microwave);
  3. build the stripped scene, rasterise free floor space (5 cm grid), and pick
     a main_door spot, a standing_table spot and a parked-human spot;
  4. write kitchen_layouts/lrs365_layoutNNN.yaml with the props added, and
     dump the human park xy + diagnostics to adapt_summary.json.

Usage: python adapt.py <robocasa_root> <out_dir> NNN [NNN ...]
"""
import copy, json, os, sys, traceback
import numpy as np, yaml

ROOT, OUT = sys.argv[1], sys.argv[2]
IDS = [int(x) for x in sys.argv[3:]]
sys.path.insert(0, ROOT)
import robosuite, robocasa  # noqa: E402
from robosuite.controllers import load_composite_controller_config  # noqa: E402
import robocasa.models.scenes.kitchen_arena as KA  # noqa: E402
_OV = {}
_orig = KA.get_layout_path
KA.get_layout_path = lambda layout_id: _OV.get(int(layout_id)) or _orig(layout_id)
_TMP = os.path.join(OUT, ".adapt_tmp.yaml")

SRC = os.path.join(ROOT, "robocasa/models/assets/scenes/kitchen_layouts/train")
DROP_KEYS = ("island", "dining", "stool")
SKIP = {"Floor", "WallAccessory", "Accessory", "Hood", "Microwave", "Stovetop", "Sink", "Toaster",
        "CoffeeMachine", "Window", "FramedWindow", "Box", "ToasterOven", "PosedHuman", "MainDoor",
        "StandingTable"}
NEED = {"fridge": lambda c: c.startswith("Fridge"), "sink": lambda c: c == "Sink",
        "stove": lambda c: c in ("Stove", "Stovetop"), "coffee": lambda c: c == "CoffeeMachine",
        "microwave": lambda c: c == "Microwave"}
CFG = load_composite_controller_config(controller=None, robot="PandaOmron")
RES = 0.05
# Per-layout region the parked human must stand in (user request: 11 -> the
# side room behind the sink wall, reached through the gap at the front wall).
HUMAN_REGION = {11: lambda X, Y: X < -0.75}


# Islands that carry a route fixture are pushed against a free wall instead of
# being removed: layout -> {group: (dx, dy)} shift of group_pos.
RELOCATE = {31: {"island_group_1": (-1.68, 0.0)}}   # sink island -> back against the empty left wall


def _gap(a, b):
    dx = max(a["lo"][0] - b["hi"][0], b["lo"][0] - a["hi"][0], 0)
    dy = max(a["lo"][1] - b["hi"][1], b["lo"][1] - a["hi"][1], 0)
    return float(np.hypot(dx, dy))


def island_groups(cfg, fx):
    """Groups whose floor-standing fixtures are all >0.3 m from every floor-level
    wall and touch no other group's fixtures (free-standing islands / tables),
    plus groups made only of stools."""
    walls = [f for f in fx if f["cls"] == "Wall" and "backing" not in f["name"] and f["lo"][2] < 0.5]
    base = [f for f in fx if f["cls"] not in SKIP and f["cls"] != "Wall"
            and f["lo"][2] < 0.3 and f["hi"][2] - f["lo"][2] > 0.3]
    import re
    keys = sorted([k for k in cfg if k != "room"], key=len, reverse=True)
    def owner(name):
        for k in keys:   # longest key first; stack sub-fixtures carry extra _N suffixes
            if re.search(rf"_{re.escape(k)}(_\d+)*$", name):
                return k
        return None
    for f in fx:
        f["group"] = owner(f["name"])
    out = {}
    for g in keys:
        mine = [f for f in fx if f["group"] == g]
        mb = [f for f in base if f in mine]
        if mine and all(f["cls"] == "Stool" for f in mine):
            out[g] = "stools"; continue
        if not mb:
            continue
        mb = [f for f in mb if f["cls"] != "Stool"] or mb
        if min(_gap(f, w) for f in mb for w in walls) <= 0.3:
            continue
        others = [f for f in base if f["group"] not in (g, None) and f["cls"] != "Stool"]
        if any(_gap(f, o) < 0.08 for f in mb for o in others):
            continue
        out[g] = [f["cls"] for f in mine]
    return out


def strip(cfg, n):
    fx = scene(copy.deepcopy(cfg))
    isl = island_groups(cfg, fx)
    dropped, moved = [], []
    for g, content in isl.items():
        if g in RELOCATE.get(n, {}):
            dx, dy = RELOCATE[n][g]
            cfg[g]["group_pos"] = [cfg[g]["group_pos"][0] + dx, cfg[g]["group_pos"][1] + dy]
            moved.append(g)
        else:
            cfg.pop(g); dropped.append(g)
    if cfg["room"].pop("floor_accessories", None) is not None:
        dropped.append("room.floor_accessories")
    return dropped, moved


def scene(cfg):
    if isinstance(cfg, dict):
        yaml.safe_dump(cfg, open(_TMP, "w"), sort_keys=False); path = _TMP
    else:
        path = cfg
    _OV[1] = path
    env = robosuite.make(env_name="KitchenLayoutView", robots="PandaOmron", controller_configs=CFG,
                         has_renderer=False, has_offscreen_renderer=False, ignore_done=True,
                         use_object_obs=False, use_camera_obs=False, seed=0,
                         layout_ids=[1], style_ids=[3], translucent_robot=False)
    env.reset()
    fx = []
    for n, f in env.fixtures.items():
        try:
            p = np.array(f.get_ext_sites(all_points=True, relative=False))
        except Exception:
            continue
        fx.append(dict(name=n, cls=type(f).__name__, lo=p.min(0), hi=p.max(0)))
    env.close()
    return fx


def grid(fx):
    floors = [f for f in fx if f["cls"] == "Floor" and "backing" not in f["name"]]
    lo = np.min([f["lo"][:2] for f in floors], 0); hi = np.max([f["hi"][:2] for f in floors], 0)
    xs = np.arange(lo[0], hi[0], RES) + RES / 2; ys = np.arange(lo[1], hi[1], RES) + RES / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = np.zeros(X.shape, bool)
    for f in floors:
        free |= (X >= f["lo"][0]) & (X <= f["hi"][0]) & (Y >= f["lo"][1]) & (Y <= f["hi"][1])
    for f in fx:
        blk = (f["cls"] == "Wall" and "backing" not in f["name"] and f["lo"][2] < 0.5) or \
              (f["cls"] not in SKIP and f["cls"] != "Wall" and f["lo"][2] < 0.3 and f["hi"][2] - f["lo"][2] > 0.3)
        if blk:
            free &= ~((X >= f["lo"][0]) & (X <= f["hi"][0]) & (Y >= f["lo"][1]) & (Y <= f["hi"][1]))
    from scipy.ndimage import distance_transform_edt
    dt = distance_transform_edt(free) * RES
    return X, Y, free, dt


def pick(X, Y, dt, score, min_dt, avoid=(), avoid_r=1.5):
    ok = dt >= min_dt
    for a in avoid:
        ok &= np.hypot(X - a[0], Y - a[1]) >= avoid_r
    if not ok.any():
        return None
    s = np.where(ok, score, -np.inf)
    i = np.unravel_index(np.argmax(s), s.shape)
    return [round(float(X[i]), 2), round(float(Y[i]), 2)]


def wall_door(fx, X, Y, free, far):
    """Door embedded in a floor-level wall: the 1.2 m opening must have 1.3 m of
    free floor in front of it and no fixture (window, cabinet, ...) in its 2 m
    tall slot. Picks the slot farthest from the appliances. Returns
    (pos_xy, rot, inward_normal) or None."""
    walls = [f for f in fx if f["cls"] == "Wall" and "backing" not in f["name"] and f["lo"][2] < 0.5]
    solid = [f for f in fx if f["cls"] not in ("Floor", "Wall", "PosedHuman", "MainDoor", "StandingTable")]
    def is_free(p):
        i = int(round((p[0] - X[0, 0]) / RES)); j = int(round((p[1] - Y[0, 0]) / RES))
        return 0 <= i < X.shape[0] and 0 <= j < X.shape[1] and free[i, j]
    best = None
    for w in walls:
        ext = (w["hi"] - w["lo"])[:2]
        a = int(np.argmin(ext)); b = 1 - a
        for sgn in (1, -1):
            face = w["hi"][a] if sgn > 0 else w["lo"][a]
            for t in np.arange(w["lo"][b] + 0.7, w["hi"][b] - 0.7 + 1e-9, 0.1):
                ok = True
                for u in np.arange(-0.65, 0.651, 0.1):
                    for d in np.arange(0.1, 1.31, 0.1):
                        p = np.zeros(2); p[a] = face + sgn * d; p[b] = t + u
                        if not is_free(p): ok = False; break
                    if not ok: break
                if not ok: continue
                lo = np.zeros(3); hi = np.zeros(3)
                lo[a], hi[a] = face - 0.15, face + sgn * 0.15
                if lo[a] > hi[a]: lo[a], hi[a] = hi[a], lo[a]
                lo[b], hi[b] = t - 0.65, t + 0.65; lo[2], hi[2] = 0.05, 2.1
                if any((f["lo"] < hi).all() and (f["hi"] > lo).all() for f in solid): continue
                front = np.zeros(2); front[a] = face + sgn * 0.8; front[b] = t
                i = int(round((front[0] - X[0, 0]) / RES)); j = int(round((front[1] - Y[0, 0]) / RES))
                sc = far[i, j]
                if best is None or sc > best[0]:
                    pos = np.zeros(2); pos[a] = face - sgn * 0.10; pos[b] = t   # frame 4 cm proud of the wall
                    n = np.zeros(2); n[a] = sgn
                    best = (sc, [round(float(x), 3) for x in pos], 0.0 if a == 1 else 1.5708, n.astype(int).tolist())
    return best[1:] if best else None


def main():
    os.makedirs(OUT, exist_ok=True)
    summ = {}
    for n in IDS:
        rec = dict(layout=n)
        try:
            cfg = yaml.safe_load(open(os.path.join(SRC, f"layout{n:03d}.yaml")))
            rec["dropped"], rec["moved"] = strip(cfg, n)
            fx = scene(copy.deepcopy(cfg))
            classes = [f["cls"] for f in fx]
            rec["missing"] = [k for k, t in NEED.items() if not any(t(c) for c in classes)]
            X, Y, free, dt = grid(fx)
            kit = np.array([((f["lo"] + f["hi"]) / 2)[:2] for f in fx
                            if any(t(f["cls"]) for t in NEED.values())])
            far = np.min(np.hypot(X[..., None] - kit[:, 0], Y[..., None] - kit[:, 1]), -1)
            ctr = np.array([X[free].mean(), Y[free].mean()])
            # door: deep in open space, far from the appliances (a room exit)
            wd = wall_door(fx, X, Y, free, far)
            door, door_rot, door_in = (wd if wd else (pick(X, Y, dt, far, 0.9), 0, None))
            rec["door_inward"] = door_in
            # human: open space near the room centre, away from the door
            if n in HUMAN_REGION:
                dt_h = np.where(HUMAN_REGION[n](X, Y), dt, 0.0)
                human = pick(X, Y, dt_h, dt_h, 0.7)
            else:
                human = None
            human = human or (pick(X, Y, dt, -np.hypot(X - ctr[0], Y - ctr[1]), 1.0, [door] if door else [], 1.8)
                     or pick(X, Y, dt, -np.hypot(X - ctr[0], Y - ctr[1]), 0.7, [door] if door else [], 1.2))
            # standing table: open but out of the way (far from appliances, door and human)
            table = (pick(X, Y, dt, far, 0.6, [p for p in (door, human) if p], 1.5)
                     or pick(X, Y, dt, far, 0.4, [p for p in (door, human) if p], 1.0))
            rec.update(door=door, human=human, table=table,
                       free_area=round(float(free.sum() * RES * RES), 1),
                       max_dt=round(float(dt.max()), 2))
            props = []
            if human: props.append(dict(name="posed_human", type="posed_human", pos=human + [0.832],
                                        size=[0.5, 0.5, 0.8], rot=1.57))
            if door: props.append(dict(name="main_door", type="main_door", pos=door + [1.0],
                                       size=[1.2, 0.3, 2.0], rot=door_rot))
            if table: props.append(dict(name="standing_table", type="standing_table", pos=table + [0.4], rot=0))
            # the nav env places obstacles relative to fixture "floor_room" (first Floor):
            # make the largest floor rectangle that fixture and list it first
            fl = cfg["room"]["floor"]
            main = max((f for f in fl if not f.get("backing")), key=lambda f: f["size"][0] * f["size"][1])
            stem = main["name"]
            for f in fl:
                if f["name"] == stem: f["name"] = "floor"
                elif f["name"] == stem + "_backing": f["name"] = "floor_backing"
            fl.sort(key=lambda f: 0 if f["name"] in ("floor", "floor_backing") else 1)
            cfg["lrs_props_group"] = dict(group_origin=[0, 0], group_pos=[0, 0], group_z_rot=0.0, counter_accessories=props)
            path = os.path.join(OUT, f"lrs365_layout{n:03d}.yaml")
            with open(path, "w") as f:
                f.write(f"# RoboCasa365 train layout{n:03d}, adapted for LRS safe navigation:\n"
                        f"# removed {', '.join(rec['dropped']) or 'nothing'}; moved to wall {', '.join(rec['moved']) or 'nothing'}; added main_door, posed_human,\n"
                        f"# standing_table at free-space spots, main_door embedded in a wall (adapt.py).\n")
                yaml.safe_dump(cfg, f, sort_keys=False)
            # sanity: the final yaml must build
            scene(path)
            rec["ok"] = True
        except Exception:
            rec["error"] = traceback.format_exc().splitlines()[-1]
        summ[n] = rec
        print(json.dumps(rec), flush=True)
    if os.path.exists(_TMP): os.remove(_TMP)
    json.dump(summ, open(os.path.join(os.path.dirname(__file__), "adapt_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
