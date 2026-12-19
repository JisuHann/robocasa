import sys, yaml
p, *gs = sys.argv[1:]
cfg = yaml.safe_load(open(p))
for g in gs:
    G = cfg[g]; print(f"## {g} origin={G.get('group_origin')} pos={G.get('group_pos')} rot={G.get('group_z_rot')}")
    for k, rows in G.items():
        if not isinstance(rows, list): continue
        print(f"  [{k}]")
        for e in rows:
            if not isinstance(e, dict): continue
            d = {kk: e[kk] for kk in ("type", "size", "pos", "align_to", "side", "alignment", "offset", "obj_x_percent", "interior_obj") if kk in e}
            print(f"    {e.get('name')}: {d}")
