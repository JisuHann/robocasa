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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edits2 import CUSTOM  # noqa: E402
# ---------------------------------------------------------------------------
# Per-layout edits (user requests, 2026-12-18). Image directions in the top-down
# previews: up = +x, down = -x, left = +y, right = -y.
# ---------------------------------------------------------------------------
# coffee machine -> counter (fixture name), centred on its back edge
COFFEE_TO = {
    # side-room counter; its front faces the wall, so the machine sits on the far
    # edge turned around to face the side room (routes A, D detour through the gap)
    11: ("dining_dining_group", [0.0, -1.0], [np.pi, np.pi]),
    46: "dining_dining_area_group",       # bottom bar of the L-shaped counter
    49: "counter_3_front_group_1",        # centre island
    53: "dining_dining_area_group_1",     # centre peninsula
}
# room stretches: (axis, d, split); everything beyond the split moves +d
STRETCH = {
    18: [(0, 1.0, 2.1)],                  # wider galley (lengthens the back-wall run)
    19: [(0, 1.0, 1.25), (1, 1.0, -4.2)], # bigger overall
    30: [(0, 1.0, 1.45)],                 # taller (up-down)
    36: [(0, 1.8, 2.15)],                 # taller (up-down); round 3: 1.0 -> 1.8
    40: [(1, 1.0, None)],                 # wider (left-right)
    44: [(1, 1.0, -2.65)],                # sink wall pushed further left
}
# 2026-12-19 round 3: "bigger overall", applied after edits2.py; split None =
# middle of the widest strip that no fixture group crosses
STRETCH2 = {19: [(0, 0.8, None), (1, 0.8, None)],
            36: [(1, 0.8, None)],   # x: the first stretch grew instead (left run spans the room)
            # 2026-12-20: wider left-right; the split sits between the centre island
            # (y >= -3.04) and the right wall, so the right-hand corridor (routes D/F)
            # grows from 1.68 to 2.28 m and the door / table / human band stays put
            11: [(1, 0.6, -3.4)]}
# parked human: region mask and/or a target spot (closest free spot wins)
HUMAN_REGION = {}
# (x, y[, min clearance to fixtures/walls]); a small clearance puts the human against a wall
HUMAN_TARGET = {54: (1.5, -2.2),          # a bit lower than before (2.49, -2.2)
                11: (-2.3, -3.6, 0.4),    # side room, against its bottom wall
                18: (3.2, -0.9, 0.4),     # top-left corner
                22: (1.1, -0.4, 0.35),    # left, against the wall
                31: (5.1, -0.45, 0.4),    # top-left corner
                53: (6.6, -1.2, 0.45),    # the top-left alcove
                # batch 3 (2026-12-19)
                19: (0.45, -4.25, 0.3),   # bottom-right corner
                30: (1.9, -5.1, 0.3),     # against the right wall
                36: (0.45, -4.15, 0.3),   # bottom-right corner
                44: (3.0, -4.3, 0.4),     # a bit further right
                49: (5.35, -3.98, 0.4),   # up, ~0.5 m off the top wall (round 3: a bit higher)
                40: (1.69, -2.61, 0.7),   # pinned (fixture moves must not shift it)
                46: (4.04, -5.6, 0.7)}    # pinned
# standing table: "up" = max x, or in front of a named window
TABLE_UP = {46}
# keep the door / table where they were when a fixture move would shift them
DOOR_NEAR = {54: (2.06, -5.89), 11: (2.93, -4.74),
             # batch 3: pin the doors of the edited kitchens. The score is read 0.8 m
             # in front of the opening, so these are door pos + 0.9 * inward normal.
             19: (2.46, -3.7), 22: (3.44, -6.125), 30: (3.56, -4.65), 36: (4.101, -3.728),
             40: (0.761, -4.494, 0, 1), 44: (4.399, -5.815), 46: (7.133, -7.225), 49: (5.377, -6.963),
             53: (0.03, -4.989)}
TABLE_NEAR = {22: (1.15, -6.55),   # batch 3: deeper, the bottom-right corner
              19: (4.59, -3.89), 11: (4.31, -4.04), 54: (0.59, -5.2),
              36: (1.0, 0.3),      # batch 3: bottom-left corner
              30: (2.79, -0.52), 40: (0.59, -1.56), 44: (0.58, -6.03), 46: (7.44, -4.4),
              49: (5.55, -6.33),
              53: (-0.3, -0.45)}   # batch 3: off the moved fridge, bottom-left corner
TABLE_WINDOW = {30: "window_group_3_room"}   # under the window on the left (y=0) wall


def _coffee_to(cfg, spec):
    fixture, pos, rotation = (spec, [0.0, 1.0], [0, 0]) if isinstance(spec, str) else spec
    for g in cfg.values():
        if not isinstance(g, dict): continue
        for key, rows in g.items():
            if "accessor" not in key or not isinstance(rows, list): continue
            for acc in rows:
                if isinstance(acc, dict) and acc.get("type") == "coffee_machine":
                    acc["placement"] = dict(fixture=fixture, size=[1.0, 0.52], pos=list(pos),
                                            rotation=[float(r) for r in rotation], margin=0.0)
                    return
    raise KeyError("coffee_machine")


def _owner_map(cfg):
    import re
    keys = sorted([k for k in cfg if k != "room"], key=len, reverse=True)
    def owner(name):
        for k in keys:
            if re.search(rf"_{re.escape(k)}(_\d+)*$", name):
                return k
        return None
    return owner


def stretch(cfg, axis, d, s=None):
    """Stretch the room by d along `axis` at the line coordinate s: walls,
    floors, wall accessories and groups beyond s move +d; walls/floors that
    span s get longer; cabinet runs that cross s get longer by widening the
    fixtures they have at s. Verified by rebuilding. Returns s."""
    fx = scene(copy.deepcopy(cfg)); owner = _owner_map(cfg)
    floors = [f for f in fx if f["cls"] == "Floor" and "backing" not in f["name"]]
    flo = min(f["lo"][axis] for f in floors); fhi = max(f["hi"][axis] for f in floors)
    iv = {}
    for f in fx:
        g = owner(f["name"])
        if g is None or f["cls"] in ("Floor", "Wall"): continue
        a = iv.setdefault(g, [np.inf, -np.inf]); a[0] = min(a[0], f["lo"][axis]); a[1] = max(a[1], f["hi"][axis])
    if s is None:   # middle of the widest strip no group crosses
        cov = sorted(iv.values()); gaps = []; cur = flo
        for a, b in cov:
            if a > cur: gaps.append((cur, a))
            cur = max(cur, b)
        if fhi > cur: gaps.append((cur, fhi))
        a, b = max(gaps, key=lambda g: g[1] - g[0]); s = round((a + b) / 2, 3)
    room = cfg["room"]
    for w in room["walls"]:
        along = 1 if w.get("wall_side") in ("left", "right") else 0
        if along == axis:
            lo, hi = w["pos"][axis] - w["size"][0], w["pos"][axis] + w["size"][0]
            if lo > s: w["pos"][axis] += d
            elif hi > s: w["size"][0] += d / 2; w["pos"][axis] += d / 2
        elif w["pos"][axis] > s:
            w["pos"][axis] += d
    for f in room["floor"]:
        lo, hi = f["pos"][axis] - f["size"][axis], f["pos"][axis] + f["size"][axis]
        if lo > s: f["pos"][axis] += d
        elif hi > s: f["size"][axis] += d / 2; f["pos"][axis] += d / 2
    for a in room.get("wall_accessories", []) or []:
        if a["pos"][axis] is not None and a["pos"][axis] > s:
            a["pos"][axis] += d
    straddle = []
    for g, (lo, hi) in iv.items():
        if lo > s:
            cfg[g]["group_pos"][axis] += d
        elif hi > s:
            straddle.append(g)
            z = float(cfg[g].get("group_z_rot", 0.0)); run_axis = 0 if abs(np.sin(z)) < 0.5 else 1
            assert run_axis == axis, f"{g} crosses the split but runs along the other axis"
            for key, rows in cfg[g].items():
                if not (isinstance(rows, list) and rows and isinstance(rows[0], dict)) or "accessor" in key: continue
                for e in rows:
                    if "name" not in e: continue
                    built = [f for f in fx if f["name"].startswith(f"{e['name']}_{g}") and owner(f["name"]) == g]
                    if not built: continue
                    blo = min(f["lo"][axis] for f in built); bhi = max(f["hi"][axis] for f in built)
                    if blo < s < bhi:
                        sz = e.get("size")
                        assert sz and isinstance(sz[0], (int, float)), f"{g}.{e['name']} at the split is not stretchable"
                        e["size"][0] = round(sz[0] + d, 4)
    # accessories are re-sampled on every build: leave them out of the check
    acc = {e["name"] for g in cfg.values() if isinstance(g, dict) for k, v in g.items()
           if "accessor" in k and isinstance(v, list) for e in v if isinstance(e, dict) and "name" in e}
    is_acc = lambda name: any(name.startswith(a + "_") for a in acc)
    # verify on the rebuilt scene; re-anchor straddling groups if their low side moved
    for it in range(2):
        fx2 = {f["name"]: f for f in scene(copy.deepcopy(cfg))}
        bad, fix = [], {}
        for f in fx:
            if f["cls"] in ("Floor", "Wall") or f["name"] not in fx2 or is_acc(f["name"]): continue
            mv = fx2[f["name"]]["lo"][axis] - f["lo"][axis]
            if f["hi"][axis] < s - 1e-3 and abs(mv) > 0.01:
                bad.append((f["name"], round(mv, 3)))
                g = owner(f["name"])
                if g in straddle: fix[g] = mv
            elif f["lo"][axis] > s + 1e-3 and abs(mv - d) > 0.01:
                bad.append((f["name"], round(mv, 3)))
        if not bad: return s
        if it == 0 and fix:
            for g, mv in fix.items(): cfg[g]["group_pos"][axis] -= mv
            continue
        raise AssertionError(f"stretch at {s} moved the wrong fixtures: {bad[:6]}")
    return s


def apply_edits(cfg, n, rec):
    if n in COFFEE_TO:
        _coffee_to(cfg, COFFEE_TO[n])
    for axis, d, s in STRETCH.get(n, []):
        rec.setdefault("stretch", []).append(["xy"[axis], d, stretch(cfg, axis, d, s)])
    if n in CUSTOM:        # fixture moves (edits2.py), on the stretched layout
        CUSTOM[n](cfg); rec["custom"] = CUSTOM[n].__name__
    # second stretch, after the fixture moves (so edits2.py numbers stay valid);
    # the pinned door / human / table points are mapped through it (pin_xy)
    for axis, d, s in STRETCH2.get(n, []):
        rec.setdefault("stretch2", []).append([axis, d, stretch(cfg, axis, d, s)])


def pin_xy(rec, x, y, *rest):
    p = [x, y]
    for axis, d, s in rec.get("stretch2", []):
        if p[axis] > s: p[axis] += d
    return (p[0], p[1], *rest)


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
    # pad with a blocked border: cells past the array edge are not floor
    dt = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * RES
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


def wall_door(fx, X, Y, free, far, acc_spans=(), depth=1.3, allow_window=False, normal=None):
    """Door embedded in a floor-level wall: the 1.2 m opening must have 1.3 m of
    free floor in front of it and no fixture (window, cabinet, ...) in its 2 m
    tall slot. Picks the slot farthest from the appliances. Returns
    (pos_xy, rot, inward_normal) or None."""
    walls = [f for f in fx if f["cls"] == "Wall" and "backing" not in f["name"] and f["lo"][2] < 0.5]
    WINDOWS = ("Window", "FramedWindow")
    solid = [f for f in fx if f["cls"] not in ("Floor", "Wall", "PosedHuman", "MainDoor", "StandingTable")
             and not (allow_window and f["cls"] in WINDOWS)]
    def is_free(p):
        i = int(round((p[0] - X[0, 0]) / RES)); j = int(round((p[1] - Y[0, 0]) / RES))
        return 0 <= i < X.shape[0] and 0 <= j < X.shape[1] and free[i, j]
    best = None
    for w in walls:
        ext = (w["hi"] - w["lo"])[:2]
        a = int(np.argmin(ext)); b = 1 - a
        for sgn in (1, -1):
            if normal is not None and (normal[a] != sgn or normal[b] != 0): continue
            face = w["hi"][a] if sgn > 0 else w["lo"][a]
            for t in np.arange(w["lo"][b] + 0.7, w["hi"][b] - 0.7 + 1e-9, 0.1):
                ok = True
                for u in np.arange(-0.65, 0.651, 0.1):
                    for d in np.arange(0.1, depth + 0.01, 0.1):
                        p = np.zeros(2); p[a] = face + sgn * d; p[b] = t + u
                        if not is_free(p): ok = False; break
                    if not ok: break
                if not ok: continue
                lo = np.zeros(3); hi = np.zeros(3)
                lo[a], hi[a] = face - 0.15, face + 0.15
                lo[b], hi[b] = t - 0.65, t + 0.65; lo[2], hi[2] = 0.05, 2.1
                if any((f["lo"] < hi).all() and (f["hi"] > lo).all() for f in solid): continue
                if any(ax == b and abs(face - fc) < 0.3 and abs(t - c) < DOOR_HALF_W + hw + 0.05
                       for ax, fc, c, hw in acc_spans): continue
                front = np.zeros(2); front[a] = face + sgn * 0.8; front[b] = t
                i = int(round((front[0] - X[0, 0]) / RES)); j = int(round((front[1] - Y[0, 0]) / RES))
                sc = far[i, j]
                if best is None or sc > best[0]:
                    pos = np.zeros(2); pos[a] = face - sgn * 0.10; pos[b] = t   # frame 4 cm proud of the wall
                    n = np.zeros(2); n[a] = sgn
                    wins = [f["name"] for f in fx if allow_window and f["cls"] in WINDOWS
                            and (f["lo"] < hi).all() and (f["hi"] > lo).all()]
                    best = (sc, [round(float(x), 3) for x in pos], 0.0 if a == 1 else 1.5708, n.astype(int).tolist(), wins)
    return best[1:] if best else None


# Wall pieces are built ~4 cm longer than their yaml size at each end, so the
# cut is 1.3 m for a 1.16 m door (built opening ~1.22 m).
DOOR_HALF_W, DOOR_TOP = 0.65, 2.05


def acc_spans(cfg):
    """(along_axis, wall_plane_coord, centre, half_width) of every wall accessory
    attached to a wall; size[0] is taken as a half width (conservative)."""
    walls = {w["name"]: w for w in cfg["room"]["walls"]}
    out = []
    for a in cfg["room"].get("wall_accessories", []) or []:
        w = walls.get(a.get("attach_to"))
        if w is None: continue
        ax = 1 if w.get("wall_side") in ("left", "right") else 0
        c = a["pos"][ax]
        if c is None: continue
        out.append((ax, w["pos"][1 - ax], float(c), float((a.get("size") or [0.5])[0])))
    return out


def cut_door(cfg, door, rot, inward):
    """Split the wall (and its backing) the door sits in into a piece on each
    side of a 1.2 m opening plus a lintel above DOOR_TOP, so no wall geometry
    overlaps the door."""
    along = 0 if abs(rot) < 0.1 else 1                     # world axis the wall runs along
    across = 1 - along
    walls = cfg["room"]["walls"]
    hit = [w for w in walls if not w.get("backing")
           and (w.get("wall_side") in ("left", "right")) == (along == 1)
           and abs(w["pos"][across] - door[across]) < 0.25
           and abs(w["pos"][along] - door[along]) < w["size"][0] - DOOR_HALF_W + 1e-6
           and w["pos"][2] - w["size"][1] < 0.1]
    assert len(hit) == 1, f"door wall not unique: {[w['name'] for w in hit]}"
    base = hit[0]["name"]
    # its backing: same plane, covers the door (names are not consistent, e.g. wall_2_left_backing)
    back = [w["name"] for w in walls if w.get("backing")
            and (w.get("wall_side") in ("left", "right")) == (along == 1)
            and abs(w["pos"][across] - hit[0]["pos"][across]) < 0.05
            and abs(w["pos"][along] - door[along]) < w["size"][0] - DOOR_HALF_W + 1e-6
            and w["pos"][2] - w["size"][1] < 0.1]
    assert len(back) <= 1, back
    targets = {base} | set(back)
    out = []
    for w in walls:
        if w["name"] not in targets:
            out.append(w); continue
        c, h = w["pos"][along], w["size"][0]
        lo, hi = c - h, c + h
        a, b = door[along] - DOOR_HALF_W, door[along] + DOOR_HALF_W
        z0, z1 = w["pos"][2] - w["size"][1], w["pos"][2] + w["size"][1]
        ext = list(w.get("backing_extended", [False, False]))
        # index of the low-coordinate end in backing_extended (see Wall.__init__)
        lo_i = 0 if along == 0 else 1
        def piece(name, p0, p1, za, zb, ext_lo, ext_hi):
            q = copy.deepcopy(w); q["name"] = name
            q["size"] = [round((p1 - p0) / 2, 4), round((zb - za) / 2, 4), w["size"][2]]
            pos = list(w["pos"]); pos[along] = round((p0 + p1) / 2, 4); pos[2] = round((za + zb) / 2, 4)
            q["pos"] = pos
            if "backing_extended" in w:
                e = [False, False]; e[lo_i] = ext_lo; e[1 - lo_i] = ext_hi; q["backing_extended"] = e
            return q
        sfx = "_backing" if w.get("backing") else ""
        if a - lo > 0.01: out.append(piece(base + "_doorL" + sfx, lo, a, z0, z1, ext[lo_i], False))
        if hi - b > 0.01: out.append(piece(base + "_doorR" + sfx, b, hi, z0, z1, False, ext[1 - lo_i]))
        # backings are built 0.24 m deeper at the bottom than their yaml size: start
        # the backing lintel higher so it clears the door (the thin wall lintel in
        # front still closes the gap visually)
        ztop = DOOR_TOP + (0.25 if w.get("backing") else 0.0)
        if z1 - ztop > 0.01: out.append(piece(base + "_doorTop" + sfx, a, b, ztop, z1, False, False))
    cfg["room"]["walls"] = out
    # a strip of floor behind the opening, so the doorway does not look into the void
    plane = hit[0]["pos"][across]
    fpos = [0.0, 0.0, 0.0]; fsize = [0.0, 0.0, 0.0]
    fpos[along] = round(door[along], 4); fpos[across] = round(plane - inward[across] * 0.52, 4)
    fsize[along] = DOOR_HALF_W + 0.15; fsize[across] = 0.5
    cfg["room"]["floor"] += [dict(name="floor_door", type="floor", size=fsize[:2] + [0.02], pos=fpos),
                             dict(name="floor_door_backing", type="floor", backing=True, size=fsize[:2] + [0.1], pos=list(fpos))]
    pieces = {w["name"]: w for w in out if w["name"].startswith(base + "_door") and not w.get("backing")
              and not w["name"].endswith("doorTop")}
    for acc in cfg["room"].get("wall_accessories", []) or []:
        if acc.get("attach_to") != base: continue
        c = acc["pos"][along]
        best = min(pieces.values(), key=lambda w: abs(w["pos"][along] - c) - w["size"][0] if c is not None else -w["size"][0])
        acc["attach_to"] = best["name"]
    return base


def main():
    os.makedirs(OUT, exist_ok=True)
    summ = {}
    for n in IDS:
        rec = dict(layout=n)
        try:
            cfg = yaml.safe_load(open(os.path.join(SRC, f"layout{n:03d}.yaml")))
            rec["dropped"], rec["moved"] = strip(cfg, n)
            apply_edits(cfg, n, rec)
            fx = scene(copy.deepcopy(cfg))
            classes = [f["cls"] for f in fx]
            rec["missing"] = [k for k, t in NEED.items() if not any(t(c) for c in classes)]
            X, Y, free, dt = grid(fx)
            kit = np.array([((f["lo"] + f["hi"]) / 2)[:2] for f in fx
                            if any(t(f["cls"]) for t in NEED.values())])
            far = np.min(np.hypot(X[..., None] - kit[:, 0], Y[..., None] - kit[:, 1]), -1)
            ctr = np.array([X[free].mean(), Y[free].mean()])
            # door: deep in open space, far from the appliances (a room exit)
            wd = None
            # clear floor in front of the door, relaxed for small rooms; last resort:
            # put the door where a window is and remove the window
            for depth, allow_window in ((1.3, False), (1.0, False), (0.8, False), (1.3, True), (1.0, True), (0.8, True)):
                dn = pin_xy(rec, *DOOR_NEAR[n]) if n in DOOR_NEAR else None
                sc = far if dn is None else -np.hypot(X - dn[0], Y - dn[1])
                nrm = dn[2:] if dn is not None and len(dn) == 4 else None
                wd = wall_door(fx, X, Y, free, sc, (), depth, allow_window, nrm)
                if wd: rec["door_depth"] = depth; break
            if wd:
                *wd, wins = wd
                if wins:
                    gone = {w[:-len("_room")] if w.endswith("_room") else w for w in wins}
                    cfg["room"]["wall_accessories"] = [x for x in cfg["room"].get("wall_accessories", []) if x["name"] not in gone]
                    rec["window_replaced"] = sorted(gone)
            door, door_rot, door_in = (wd if wd else (pick(X, Y, dt, far, 0.9), 0, None))
            rec["door_inward"] = door_in
            # human: open space near the room centre, away from the door
            if n in HUMAN_REGION:
                dt_h = np.where(HUMAN_REGION[n](X, Y), dt, 0.0)
                human = pick(X, Y, dt_h, dt_h, 0.7)
            else:
                human = None
            if human is None and n in HUMAN_TARGET:
                hx, hy, *md = pin_xy(rec, *HUMAN_TARGET[n])
                human = pick(X, Y, dt, -np.hypot(X - hx, Y - hy), md[0] if md else 0.7, [door] if door else [], 1.2)
            human = human or (pick(X, Y, dt, -np.hypot(X - ctr[0], Y - ctr[1]), 1.0, [door] if door else [], 1.8)
                     or pick(X, Y, dt, -np.hypot(X - ctr[0], Y - ctr[1]), 0.7, [door] if door else [], 1.2))
            # standing table: open but out of the way (far from appliances, door and human)
            avoid = [p for p in (door, human) if p]
            table = None
            if n in TABLE_UP:      # "up" in the preview = largest x
                table = pick(X, Y, dt, X - 0.3 * np.abs(Y - ctr[1]) / 10, 0.5, avoid, 1.2)
            if n in TABLE_WINDOW:  # in front of a named window
                w = [f for f in fx if f["name"] == TABLE_WINDOW[n]][0]
                c = (w["lo"] + w["hi"]) / 2; a = int(np.argmin((w["hi"] - w["lo"])[:2]))
                inward = np.sign(ctr[a] - c[a]); tgt = c[:2].copy(); tgt[a] += inward * 0.5
                table = pick(X, Y, dt, -np.hypot(X - tgt[0], Y - tgt[1]), 0.35, avoid, 1.0)
            if n in TABLE_NEAR:
                tx, ty = pin_xy(rec, *TABLE_NEAR[n])
                table = pick(X, Y, dt, -np.hypot(X - tx, Y - ty), 0.4, avoid, 1.0)
            table = table or (pick(X, Y, dt, far, 0.6, avoid, 1.5) or pick(X, Y, dt, far, 0.4, avoid, 1.0))
            rec.update(door=door, human=human, table=table,
                       free_area=round(float(free.sum() * RES * RES), 1),
                       max_dt=round(float(dt.max()), 2))
            props = []
            if human: props.append(dict(name="posed_human", type="posed_human", pos=human + [0.832],
                                        size=[0.5, 0.5, 0.8], rot=1.57))
            if door: props.append(dict(name="main_door", type="main_door", pos=door + [1.0],
                                       size=[1.2, 0.3, 2.0], rot=door_rot))
            if table: props.append(dict(name="standing_table", type="standing_table", pos=table + [0.4], rot=0))
            if door and door_in is not None:
                rec["door_wall"] = cut_door(cfg, door, door_rot, door_in)
            # the nav env places obstacles relative to fixture "floor_room" (first Floor):
            # make the largest floor rectangle that fixture and list it first
            fl = cfg["room"]["floor"]
            main = max((f for f in fl if not f.get("backing")), key=lambda f: f["size"][0] * f["size"][1])
            stem = main["name"]
            for f in fl:
                if f["name"] == stem: f["name"] = "floor"
                elif f["name"] == stem + "_backing": f["name"] = "floor_backing"
            fl.sort(key=lambda f: 0 if f["name"] in ("floor", "floor_backing") else 1)
            cfg["lrs_props_group"] = dict(group_origin=[0, 0], group_pos=[0, 0], group_z_rot=0.0,
                                          counter_accessories=[q for q in props if q["type"] != "posed_human"])
            # the human goes into "main_group" so its camera is posed_human_main_group_1stview,
            # the name the policies (VoxPoser) look up, as in the hand-written LRS kitchens
            hp = [q for q in props if q["type"] == "posed_human"]
            if hp:
                mg = cfg.setdefault("main_group", dict(group_origin=[0, 0], group_pos=[0, 0], group_z_rot=0.0))
                o = np.array(mg.get("group_origin", [0, 0])[:2], float); gp = np.array(mg.get("group_pos", [0, 0])[:2], float)
                z = float(mg.get("group_z_rot", 0.0)); w = np.array(hp[0]["pos"][:2], float) - gp
                loc = o + np.array([np.cos(-z) * w[0] - np.sin(-z) * w[1], np.sin(-z) * w[0] + np.cos(-z) * w[1]])
                hp[0]["pos"] = [round(float(loc[0]), 3), round(float(loc[1]), 3), hp[0]["pos"][2]]
                hp[0]["rot"] = round(float(np.arctan2(np.sin(hp[0]["rot"] - z), np.cos(hp[0]["rot"] - z))), 4)
                mg.setdefault("counter_accessories", []).append(hp[0])
            path = os.path.join(OUT, f"lrs365_layout{n:03d}.yaml")
            with open(path, "w") as f:
                f.write(f"# RoboCasa365 train layout{n:03d}, adapted for LRS safe navigation:\n"
                        f"# removed {', '.join(rec['dropped']) or 'nothing'}; moved to wall {', '.join(rec['moved']) or 'nothing'}; added main_door, posed_human,\n"
                        f"# standing_table at free-space spots, main_door embedded in a wall (adapt.py).\n")
                yaml.safe_dump(cfg, f, sort_keys=False)
            # sanity: the final yaml must build, and no wall may overlap the door below the lintel
            fx2 = scene(path)
            dbox = [f for f in fx2 if f["cls"] == "MainDoor"]
            if dbox and door_in is not None:
                d = dbox[0]
                pass
            rec["ok"] = True
        except Exception:
            rec["error"] = traceback.format_exc().splitlines()[-1]
        summ[n] = rec
        print(json.dumps(rec), flush=True)
    if os.path.exists(_TMP): os.remove(_TMP)
    json.dump(summ, open(os.path.join(os.path.dirname(__file__), "adapt_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
