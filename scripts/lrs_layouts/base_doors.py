"""Embed the main_door of hand-written LRS kitchens in a wall, editing the yaml
as text so comments and layout survive.

For each layout: pick the free wall slot nearest the old door (and >= 1.5 m
from where the env parks the human), cut the wall + backing around it, lay a
floor strip behind it, move the door entry. The patched text must parse to
exactly the config the same edits produce on the parsed yaml.

Usage: base_doors.py ROOT OUT_JSON ID=FILE:HX,HY[:TX,TY] [...]
  HX,HY  where the env parks the human (door slot stays >= 1.5 m away)
  TX,TY  optional target: pick the slot nearest this point instead of the old door
The standing table is avoided too (no slot whose approach is within 1.3 m of it).
"""
import sys, os, copy, json, re
import numpy as np, yaml

ROOT, OUTJ = sys.argv[1], sys.argv[2]
JOBS = []
for a in sys.argv[3:]:
    lid, rest = a.split("=", 1); f, h, *t = rest.split(":")
    JOBS.append((int(lid), f, [float(x) for x in h.split(",")], [float(x) for x in t[0].split(",")] if t else None))
sys.argv = ["adapt.py", ROOT, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dbgout")]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapt.py")).read().split("def main():")[0])
KL = os.path.join(ROOT, "robocasa/models/assets/scenes/kitchen_layouts")


def find_door(node):
    if isinstance(node, dict):
        if node.get("type") == "main_door":
            return node
        for v in node.values():
            r = find_door(v)
            if r is not None: return r
    elif isinstance(node, list):
        for v in node:
            r = find_door(v)
            if r is not None: return r
    return None


def indent_of(line):
    return len(line) - len(line.lstrip(" "))


def block(lines, name):
    """[i, j) of the list item '- name: <name>' (incl. its indented body)."""
    pat = re.compile(rf"^(\s*)- name\s*:\s*{re.escape(name)}\s*(#.*)?$")
    hits = [i for i, l in enumerate(lines) if pat.match(l)]
    assert len(hits) == 1, (name, hits)
    i = hits[0]; ind = indent_of(lines[i]); j = i + 1
    while j < len(lines) and (lines[j].strip() == "" or indent_of(lines[j]) > ind):
        j += 1
    while j > i + 1 and lines[j - 1].strip() == "":   # keep blank separators outside
        j -= 1
    return i, j, ind


def dump_items(items, ind):
    out = []
    for it in items:
        txt = yaml.safe_dump([it], default_flow_style=None, sort_keys=False).rstrip("\n").split("\n")
        out += [" " * ind + t for t in txt]
        out.append("")
    return out


def set_key(lines, i, j, key, value):
    pat = re.compile(rf"^(\s*){key}(\s*):\s*.*$")
    for k in range(i, j):
        m = pat.match(lines[k])
        if m:
            kind = indent_of(lines[k])
            lines[k] = f"{m.group(1)}{key}{m.group(2)}: {value}"
            # drop a block-list value (safe_dump style: "- x" lines at >= the key's indent)
            while k + 1 < len(lines) and lines[k + 1].lstrip().startswith("- ") and indent_of(lines[k + 1]) >= kind \
                    and not re.match(r"^\s*- name\s*:", lines[k + 1]):
                del lines[k + 1]
            return
    # add after the name line
    lines.insert(i + 1, " " * (indent_of(lines[i]) + 2) + f"{key}: {value}")


res = {}
for lid, fname, human, target in JOBS:
    path = os.path.join(KL, fname)
    text = open(path).read(); cfg = yaml.safe_load(text)
    fx = scene(path)
    # old door in world coordinates (its yaml pos may be group-local)
    md = [f for f in fx if f["cls"] == "MainDoor"][0]
    old = ((md["lo"] + md["hi"]) / 2)[:2]
    X, Y, free, dt = grid(fx)
    ref = np.array(target) if target else old
    tb = [((f["lo"] + f["hi"]) / 2)[:2] for f in fx if f["cls"] == "StandingTable"]
    score = -np.hypot(X - ref[0], Y - ref[1]) - 100.0 * (np.hypot(X - human[0], Y - human[1]) < 1.5)
    for t in tb:
        score = score - 100.0 * (np.hypot(X - t[0], Y - t[1]) < 1.3)
    wd = None
    for depth, allow_window in ((1.3, False), (1.0, False), (0.8, False), (1.3, True), (1.0, True), (0.8, True)):
        wd = wall_door(fx, X, Y, free, score, (), depth, allow_window)
        if wd: break
    assert wd, f"{lid}: no wall slot"
    door, rot, inward, wins = wd
    # expected config after the edits
    exp = copy.deepcopy(cfg)
    if wins:
        gone = {w[:-len("_room")] if w.endswith("_room") else w for w in wins}
        exp["room"]["wall_accessories"] = [x for x in exp["room"]["wall_accessories"] if x["name"] not in gone]
    else:
        gone = set()
    old_acc = {a["name"]: a.get("attach_to") for a in exp["room"].get("wall_accessories", []) or []}
    base = cut_door(exp, door, rot, inward)
    # the door entry may live in a transformed group: convert world -> group-local
    # (inverse of scene_builder: world = origin + R(z)(local - origin) + pos - origin)
    grp = next((v for k, v in cfg.items() if k != "room" and find_door(v) is not None), None)
    lpos, lrot = list(door), rot
    if grp and "group_origin" in grp:
        o = np.array(grp["group_origin"][:2], float); p = np.array(grp["group_pos"][:2], float); z = float(grp["group_z_rot"])
        w = np.array(door, float) - p
        lpos = (o + np.array([np.cos(-z) * w[0] - np.sin(-z) * w[1], np.sin(-z) * w[0] + np.cos(-z) * w[1]])).round(3).tolist()
        lrot = round(float(np.arctan2(np.sin(rot - z), np.cos(rot - z))), 4)
    dd = find_door(exp); dd["pos"] = [lpos[0], lpos[1], 1.0]; dd["rot"] = lrot
    # text edits
    lines = text.split("\n")
    walls_new = {w["name"]: w for w in exp["room"]["walls"]}
    walls_old = {w["name"]: w for w in cfg["room"]["walls"]}
    replaced = [w["name"] for w in cfg["room"]["walls"] if w["name"] not in walls_new]
    for nm in replaced:
        i, j, ind = block(lines, nm)
        pieces = [w for w in exp["room"]["walls"] if w["name"].startswith(base + "_door")
                  and w["name"].endswith("_backing") == bool(walls_old[nm].get("backing"))]
        lines[i:j] = dump_items(pieces, ind)[:-1]
    # floor strip: after the last item of room.floor
    fl = [i for i, l in enumerate(lines) if re.match(r"^\s*floor\s*:\s*$", l)]
    assert len(fl) == 1; i = fl[0]; ind = indent_of(lines[i]); j = i + 1
    # list items may sit at the key's own indent (safe_dump style)
    while j < len(lines) and (lines[j].strip() == "" or indent_of(lines[j]) > ind
                              or (indent_of(lines[j]) == ind and lines[j].lstrip().startswith("-"))):
        j += 1
    while lines[j - 1].strip() == "": j -= 1
    item_ind = next(indent_of(l) for l in lines[i + 1:j] if l.strip().startswith("-"))
    lines[j:j] = [""] + dump_items([f for f in exp["room"]["floor"] if f["name"].startswith("floor_door")], item_ind)[:-1]
    # accessories: removed windows, re-pointed attach_to
    for nm in gone:
        i, j, _ = block(lines, nm); del lines[i:j]
    for a in exp["room"].get("wall_accessories", []) or []:
        if a.get("attach_to") != old_acc.get(a["name"]):
            i, j, _ = block(lines, a["name"]); set_key(lines, i, j, "attach_to", a["attach_to"])
    # door
    i, j, _ = block(lines, "main_door")
    set_key(lines, i, j, "pos", f"[{lpos[0]}, {lpos[1]}, 1.0]")
    set_key(lines, i, j, "rot", f"{lrot}  # embedded in {base} (base_doors.py; group-local)")
    new = "\n".join(lines)
    got = yaml.safe_load(new)
    assert got == exp, f"{lid}: text patch does not match the expected config"
    open(path, "w").write(new)
    res[lid] = dict(file=fname, door=door, rot=rot, door_inward=inward, wall=base, windows_removed=sorted(gone),
                    old_door=old.round(3).tolist())
    print(json.dumps({lid: res[lid]}), flush=True)
json.dump(res, open(OUTJ, "w"), indent=1)
