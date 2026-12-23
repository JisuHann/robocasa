"""Per-layout geometry features for categorisation (same grid as route_paths.py)."""
import json, sys, numpy as np
D = "docs/lrs_extended_layouts/headroom"
PL = json.load(open("docs/lrs_extended_layouts/route_paths/route_paths.json"))
RES, R_ROB = 0.02, 0.36
from scipy.ndimage import distance_transform_edt, label
def grid(geom):
    fl = np.array([[a, b] for a, b in geom["floors"]], float)
    lo = fl[:, 0].min(0) - 0.1; hi = fl[:, 1].max(0) + 0.1
    nx, ny = (np.ceil((hi - lo) / RES)).astype(int) + 1
    xs = lo[0] + np.arange(nx) * RES; ys = lo[1] + np.arange(ny) * RES
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = np.zeros((nx, ny), bool)
    for a, b in geom["floors"]: free |= (X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1])
    for a, b in geom["boxes"]: free &= ~((X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1]))
    return lo, X, Y, free, distance_transform_edt(free) * RES
out = {}
for lid in (100,102,105,107,108,120,121,211,218,219,222,230,231,236,240,244,246,249,253,254):
    g = json.load(open(f"{D}/e_{lid}_geom.json")); lo, X, Y, free, sd = grid(g)
    fl = np.array([[a, b] for a, b in g["floors"]], float)
    bbox = fl[:, 1].max(0) - fl[:, 0].min(0)
    nav = sd >= R_ROB
    # clear width the robot travels through: 2 x distance-to-fixture along each unobstructed shortest path
    w_all, w_min = [], []
    for rt in "ABCDEFG":
        r = PL[f"{lid}{rt}"]; p = np.array(r["p0"])
        ij = np.clip(np.round((p - lo) / RES).astype(int), 0, np.array(sd.shape) - 1)
        w = 2 * sd[ij[:, 0], ij[:, 1]]
        w = w[3:-3] if len(w) > 8 else w          # drop the start/goal poses next to fixtures
        w_all.append(np.median(w)); w_min.append(np.percentile(w, 10))
    cs = [PL[f"{lid}{rt}"]["cstar"] for rt in "ABCDEFG"]
    L0 = [PL[f"{lid}{rt}"]["L0"] for rt in "ABCDEFG"]; st = [PL[f"{lid}{rt}"]["straight"] for rt in "ABCDEFG"]
    det = [PL[f"{lid}{rt}"]["L_c3"] / PL[f"{lid}{rt}"]["L0"] for rt in "ABCDEFG"]
    # open-floor share: navigable cells farther than 1.2 m from any fixture
    out[lid] = dict(bbox=[round(float(b), 2) for b in bbox], free_m2=round(float(free.sum() * RES**2), 1),
                    nav_m2=round(float(nav.sum() * RES**2), 1), open_share=round(float((sd >= 1.2).sum() / max(nav.sum(), 1)), 2),
                    max_clear=round(float(sd.max() * 2), 2),
                    path_width_med=round(float(np.median(w_all)), 2), path_width_p10=round(float(np.median(w_min)), 2),
                    cstar_med=round(float(np.median(cs)), 2), cstar_min=round(float(min(cs)), 2),
                    L0_mean=round(float(np.mean(L0)), 2), tortuosity=round(float(np.mean(np.array(L0) / np.array(st))), 2),
                    detour_ratio=round(float(np.mean(det)), 2))
    print(lid, out[lid])
json.dump(out, open("docs/lrs_extended_layouts/categories/features.json", "w"), indent=1)
