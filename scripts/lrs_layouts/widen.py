"""Widen the LRS GALLEY (104) and WRAPAROUND (109) kitchens so a blocking
obstacle leaves room for the full 0-80 cm clearance range.

galley:      room width 3.2 m -> W (right-wall run, right wall, back wall and
             floor follow; props stay centred in the corridor).
wraparound:  everything right of x=SPLIT_X moves +dx, the lower band below
             y=SPLIT_Y moves -dy; walls/floors/counters that straddle a split
             are stretched. Widens the lower room, the upper->lower opening and
             the corridor between the back counters and the peninsula.
"""
import copy, sys, os
import yaml

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../")  + "robocasa/models/assets/scenes/kitchen_layouts"


def load(name):
    return yaml.safe_load(open(os.path.join(SRC, name)))


def galley(W):
    c = load("galley.yaml"); W0 = 3.2; d = W - W0
    for w in c["room"]["walls"]:
        if w["name"].startswith("wall_right"):
            w["pos"][0] = W
        elif w["name"] in ("wall", "wall_backing"):
            w["size"][0] = W / 2; w["pos"][0] = W / 2
    for f in c["room"]["floor"]:
        f["size"][0] = W / 2; f["pos"][0] = W / 2
    c["main_group"]["group_pos"][0] = W
    # props live in left_group's frame (rot +90): world x = -local y
    for p in c["left_group"].get("counter_accessories", []):
        if p["name"] in ("posed_human", "main_door", "standing_table"):
            p["pos"][1] -= d / 2
    return c


SPLIT_X, SPLIT_Y = 3.0, -2.6


def wraparound(dx, dy, drop_island=False):
    c = load("wraparound.yaml")
    if drop_island:
        c.pop("island_group", None); c.pop("stool_group", None)
    R = c["room"]
    for w in R["walls"]:
        n, (px, py, pz), s = w["name"], w["pos"], w["size"]
        if n.startswith("wall_right"):          # vertical x=5.9, y 0..-7.5
            w["pos"] = [px + dx, py - dy / 2, pz]; s[0] += dy / 2
        elif n.startswith("wall_left_2") or n.startswith("wall_2_left"):   # lower-room left wall
            w["pos"] = [px, py - dy, pz]
        elif n.startswith("wall_left"):         # upper-left wall, y 0..-3.4
            w["pos"] = [px, py - dy / 2, pz]; s[0] += dy / 2
        elif n.startswith("wall_front"):        # y=-3.4, x -0.3..2.0
            w["pos"] = [px, py - dy, pz]
        elif n in ("wall", "wall_backing"):     # back wall spans the x split
            w["pos"] = [px + dx / 2, py, pz]; s[0] += dx / 2
    for f in R["floor"]:
        px, py, pz = f["pos"]; s = f["size"]
        if f["name"].startswith("floor_front"):  # lower room: right edge +dx, bottom -dy
            f["pos"] = [px + dx / 2, py - dy / 2, pz]; s[0] += dx / 2; s[1] += dy / 2
        else:                                     # upper room: right edge +dx, bottom -dy
            f["pos"] = [px + dx / 2, py - dy / 2, pz]; s[0] += dx / 2; s[1] += dy / 2
    for a in R.get("wall_accessories", []):
        p = a.get("pos")
        if not p: continue
        if p[0] is not None and p[0] > SPLIT_X: p[0] += dx
        if p[1] is not None and p[1] < SPLIT_Y: p[1] -= dy
    # back-wall run: stretch the counter that straddles the x split
    for it in c["main_group"]["bottom_row"]:
        if it["name"] == "counter_1":
            it["size"][0] += dx
    for p in c["main_group"].get("counter_accessories", []):
        if p["name"] == "main_door":
            p["pos"][0] += dx / 2; p["pos"][1] -= dy
        elif p["name"] == "standing_table":
            p["pos"][0] += dx; p["pos"][1] -= dy
    c["right_group"]["group_pos"][0] += dx
    c["front_group"]["group_pos"][1] -= dy
    for g in [g for g in ("island_group", "stool_group") if g in c]:
        c[g]["group_pos"][0] += dx; c[g]["group_pos"][1] -= dy
    return c


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for W in (4.6, 5.0):
        yaml.safe_dump(galley(W), open(f"{out}/galley_W{W}.yaml", "w"), sort_keys=False)
    for dx, dy in ((0.8, 0.8), (1.2, 1.0)):
        yaml.safe_dump(wraparound(dx, dy), open(f"{out}/wraparound_dx{dx}_dy{dy}.yaml", "w"), sort_keys=False)
    for dx in (0.0, 0.6):
        yaml.safe_dump(wraparound(dx, 0.0, drop_island=True), open(f"{out}/wraparound_noisl_dx{dx}.yaml", "w"), sort_keys=False)
    print(sorted(os.listdir(out)))
