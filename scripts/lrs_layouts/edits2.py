"""Fixture moves for the adapted RoboCasa365 kitchens (user requests, 2026-12-19).

Each function edits the parsed layout after strip + stretch (adapt.apply_edits),
so the group-local numbers below are the post-stretch ones. Image directions in
the top-down previews: up = +x, down = -x, left = +y, right = -y.
"""
import copy


def entry(cfg, group, name):
    """(list, index) of the fixture entry `name` in any list of `group`."""
    hits = [(rows, i) for k, rows in cfg[group].items() if isinstance(rows, list)
            for i, e in enumerate(rows) if isinstance(e, dict) and e.get("name") == name]
    assert len(hits) == 1, (group, name, len(hits))
    return hits[0]


def get(cfg, group, name):
    rows, i = entry(cfg, group, name); return rows[i]


def setx(cfg, group, name, size0=None, pos0=None, **kw):
    """Set the along-run size / centre (index 0) of a fixture, plus other keys."""
    e = get(cfg, group, name)
    if size0 is not None: e["size"][0] = round(size0, 4)
    if pos0 is not None: e["pos"][0] = round(pos0, 4)
    e.update(kw)
    return e


def remove(cfg, group, name):
    rows, i = entry(cfg, group, name); del rows[i]


def insert_after(cfg, group, after, new):
    rows, i = entry(cfg, group, after); rows.insert(i + 1, new)


def accessory(cfg, typ):
    for g in cfg.values():
        if not isinstance(g, dict): continue
        for k, rows in g.items():
            if "accessor" in k and isinstance(rows, list):
                for a in rows:
                    if isinstance(a, dict) and a.get("type") == typ:
                        return a
    raise KeyError(typ)


def place(cfg, typ, fixture, size, pos, rotation=(0, 0), **kw):
    a = accessory(cfg, typ)
    a["placement"] = dict(fixture=fixture, size=list(size), pos=list(pos),
                          rotation=[float(r) for r in rotation], **kw)
    a.pop("enable", None)


def stack(name, width, levels=("hinge_cabinet", "drawer"), pct=(0.75, 0.25), **kw):
    d = dict(name=name, type="stack", levels=list(levels), percentages=list(pct),
             size=[round(width, 4), 0.6, 0.84])
    d.update(kw); return d


# ---------------------------------------------------------------------------
def e011(cfg):
    # fridge (top wall) towards the middle of the wall
    cfg["right_group"]["group_pos"][1] -= 1.3
    # sink further right (-y) on the divider counter; cabinets reordered so the
    # sink sits over the hinge cabinet, not the dishwasher
    setx(cfg, "left_group", "counter_1", obj_x_percent=0.251)
    setx(cfg, "left_group", "stack_1", align_to="panel_cab")
    setx(cfg, "left_group", "dishwasher", align_to="stack_1")
    setx(cfg, "left_group", "stack_2", align_to="dishwasher")
    rows = cfg["left_group"]["bottom_row_cabinets"]; order = ["panel_cab", "stack_1", "dishwasher", "stack_2", "box"]
    rows.sort(key=lambda e: order.index(e["name"]) if e.get("name") in order else len(order))


def e018(cfg):
    # coffee machine to the right end of the stovetop counter (stack_1 end)
    # placement pos x: +1 = the group-local +x end; left_group runs along +y, so -1 = right (-y) end
    place(cfg, "coffee_machine", "counter_1_left_group", [1.0, 0.52], ["ref", 1.0],
          sample_region_kwargs=dict(ref="stack_1_left_group"))
    accessory(cfg, "paper_towel")["placement"]["sample_region_kwargs"]["ref"] = "stack_5"


def e019(cfg):
    # 1) fridge <-> tall drawer stack at the bottom-left corner
    m, l = cfg["main_group_3"], cfg["left_group_1"]
    fridge = [e for e in m["wall_stacks"] if e["name"] in ("fridge_1", "fridge_1_housing", "top_1")]
    tall = l["wall_stack"]
    new_tall = copy.deepcopy(tall)
    new_tall[0].update(align_to="counter_s", side="left", alignment="bottom_back")
    new_fridge = copy.deepcopy(fridge)
    for e in new_fridge:
        if e["name"] == "fridge_1_housing":
            e.update(align_to="stack_3", side="right", alignment="bottom_back", offset=[0.003, 0, 0])
    m["wall_stacks"] = new_tall
    l["wall_stack"] = new_fridge
    # 2) stove -> top counter, under the window (world y ~ -1.23)
    #    right_group_1 runs along -y from y = 1.0: local x = 1.0 - y
    setx(cfg, "right_group_1", "counter_1", size0=1.2, pos0=1.25)
    insert_after(cfg, "right_group_1", "counter_1",
                 dict(name="stove", type="stove", size=[0.76, 0.66, 0.915],
                      align_to="counter_1", side="right", alignment="top_back"))
    setx(cfg, "right_group_1", "counter_corner", align_to="stove")
    setx(cfg, "right_group_1", "box_1", size0=0.1, pos0=0.6)
    remove(cfg, "right_group_1", "stack_2")
    setx(cfg, "right_group_1", "box_2", align_to="stove", offset=[0, 0, -0.03])
    accessory(cfg, "toaster")["placement"]["sample_region_kwargs"]["ref"] = "stack_1_right_group_1"
    # 3) coffee machine down to the stove's old slot on the left wall
    rows, i = entry(cfg, "main_group_3", "stove")
    rows[i] = dict(name="counter_s", type="counter", size=[0.76, 0.65, 0.92],
                   align_to="counter_corner_1", side="left", alignment="top_back")
    setx(cfg, "main_group_3", "microwave", size=[0.76, 0.45, None])
    m.setdefault("bottom_row_cabinets", []).append(
        stack("stack_s", 0.76, pos=[1.576, -0.3, 0.47]))   # under counter_s (local 1.196..1.956)
    place(cfg, "coffee_machine", "counter_s_main_group_3", [1.0, 0.52], [0.0, 1.0], margin=0.0)


def e022(cfg):
    # route C (fridge -> stove) was 1.4 m long with no room for a blocking obstacle:
    # the peninsula's stovetop moves to the bottom-wall counter, between the coffee
    # machine and the sink (left_group runs along +y from y = -5.03)
    pen = get(cfg, "dining_area_group_1", "dining")
    for k in ("interior_obj", "obj_x_percent", "obj_y_percent"): pen.pop(k, None)
    remove(cfg, "dining_area_group_1", "stovetop")
    rows = cfg["left_group"]["bottom_row"]
    rows.insert(0, dict(name="counter_0", type="counter", size=[1.9, 0.65, 0.92], pos=[0.95, -0.325, 0.46],
                        interior_obj="stovetop", obj_x_percent=0.58, obj_y_percent=0.5))
    rows.insert(0, dict(name="stovetop", type="stovetop"))
    setx(cfg, "left_group", "counter_1", size0=3.135, pos0=3.4675, obj_x_percent=0.284)
    accessory(cfg, "coffee_machine")["placement"]["fixture"] = "counter_0_left_group"
    accessory(cfg, "blender")["enable"] = False


def e036(cfg):
    # coffee machine to the left end of the top counter; toaster oven to the other counter
    place(cfg, "coffee_machine", "counter_1_right_group_1", [0.4, 0.52], [-1.0, 1.0])   # local -x = world +y (left)
    accessory(cfg, "toaster_oven")["placement"].update(fixture="counter_2_right_group_1", pos=[-1.0, 1.0])
    accessory(cfg, "plant")["enable"] = False
    # sink ~0.45 m further left (+y); dishwasher moved off the sink's span
    setx(cfg, "left_group_1", "counter_1", obj_x_percent=0.57)
    setx(cfg, "left_group_1", "dishwasher_1", align_to="stack_3")
    setx(cfg, "left_group_1", "stack_2", pos0=-1.1543)   # right after the dishwasher


def e040(cfg):
    # swap coffee machine (left-wall counter) and stove (top-wall run)
    # left wall: counter_1 (local 0..1.59) -> counter_1 | stove | counter_1b
    mg = "main_group_1"
    setx(cfg, mg, "counter_1", size0=0.54, pos0=0.27)
    insert_after(cfg, mg, "counter_1", dict(name="stove", type="stove", size=[0.76, 0.66, 0.915],
                                             align_to="counter_1", side="right", alignment="top_back"))
    insert_after(cfg, mg, "stove", dict(name="counter_1b", type="counter", size=[0.29, 0.65, 0.92],
                                         align_to="stove", side="right", alignment="top_back"))
    setx(cfg, mg, "stack_1", size0=0.54, pos0=0.27)
    setx(cfg, mg, "stack_2", size0=0.28, pos0=1.44)
    # top wall: the stove slot becomes a counter with a cabinet under it, coffee on it
    rg = "right_group_1"
    rows, i = entry(cfg, rg, "stove")
    rows[i] = dict(name="counter_s", type="counter", size=[0.76, 0.65, 0.92],
                   align_to="counter_1", side="right", alignment="top_back")
    setx(cfg, rg, "microwave", align_to="counter_s", offset=[0, 0, 0.46])
    insert_after(cfg, rg, "box_2", stack("stack_s", 0.76, align_to="box_2", side="right", alignment="top_back"))
    place(cfg, "coffee_machine", "counter_s_right_group_1", [1.0, 0.52], [0.0, 1.0], margin=0.0)


def e044(cfg):
    # bottom counter (left_group_1, along y: local x = y + 1.932) extended to the
    # wall bend at y = -2.97; coffee machine at its new end
    g = "left_group_1"; L = -0.99
    setx(cfg, g, "counter_1", size0=0.915 - L, pos0=(0.915 + L) / 2)
    setx(cfg, g, "cube_1", pos0=L + 0.05)
    a, b = L + 0.1, 0.473
    insert_after(cfg, g, "cube_1", stack("stack_0a", (b - a) / 2, pos=[a + (b - a) / 4, -0.3, 0.47]))
    insert_after(cfg, g, "stack_0a", stack("stack_0b", (b - a) / 2, levels=("drawer",) * 4, pct=(0.25,) * 4,
                                           pos=[a + 3 * (b - a) / 4, -0.3, 0.47]))
    insert_after(cfg, g, "singlecabinet_1", dict(name="hingecabinet_0", type="hinge_cabinet",
                                                 size=[round(0.374 - L, 4), 0.4, 0.92], pos=[round((0.374 + L) / 2, 4), -0.2, 1.84]))
    place(cfg, "coffee_machine", "counter_1_left_group_1", [0.25, 0.52], [-1.0, 1.0])   # local -x = world -y end


def e046(cfg):
    # stove 0.5 m up (+x) along the top... (main_group_1 runs along +x)
    g = "main_group_1"
    setx(cfg, g, "counter_1", size0=1.5, pos0=3.45)
    setx(cfg, g, "counter_2", size0=1.2, pos0=5.71)
    setx(cfg, g, "stack_01", size0=1.5, pos0=3.45)
    setx(cfg, g, "stack_02", size0=0.4, pos0=5.31)
    setx(cfg, g, "singlecabinet_2", size0=0.4, pos0=5.26)
    # sink 0.5 m up on the island (front_group_1 is rotated by pi: world x = 2.006 - local x)
    setx(cfg, "front_group_1", "counter_2", obj_x_percent=0.328)
    # routes B / C (fridge -> sink / stove) squeeze between the wall run and the
    # island: island + coffee peninsula 0.5 m further right (-y)
    for g in ("front_group_1", "front_group_2", "dining_area_group"):
        cfg[g]["group_pos"][1] -= 0.5


def e053(cfg):
    pass


def e054(cfg):
    # stove 0.6 m up (+x); main_group_1 local x = world x - 5.726
    g = "main_group_1"
    setx(cfg, g, "counter_2", size0=1.62, pos0=-2.976)
    setx(cfg, g, "counter_1", size0=0.76, pos0=-1.026)
    setx(cfg, g, "stack_03", size0=1.62, pos0=-2.976)
    remove(cfg, g, "stack_02")
    setx(cfg, g, "stack_01", size0=0.76, pos0=-1.026)
    setx(cfg, g, "hingecabinet_3", size0=1.62, pos0=-2.976)
    setx(cfg, g, "hingecabinet_1", size0=0.44, pos0=-1.184)
    # coffee machine to the lower (-x) end of the island on the right
    place(cfg, "coffee_machine", "island_island_group_1", [0.25, 0.45], [1.0, -1.0])


CUSTOM = {22: e022, 11: e011, 18: e018, 19: e019, 36: e036, 40: e040, 44: e044, 46: e046, 54: e054}
