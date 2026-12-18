"""Offline search for blocking-obstacle spots with enough clearance headroom.

For every (layout, route) whose measured headroom is below TARGET, slide the
obstacle along the straight src->dst path (it stays a *blocking* obstacle) and
pick the point with the largest achievable clearance, subject to staying
>= DST_MIN from the goal and >= SRC_MIN from the start. The result is written as
a BLOCKING_ADJUSTMENTS-style offset relative to the env's default spot.

Usage: python tune.py <v3_dir> LAYOUT [LAYOUT ...]   -> prints a python dict
"""
import json, sys
import numpy as np

D, IDS = sys.argv[1], [int(x) for x in sys.argv[2:]]
TARGET, R_OBS, ROBOT_W = 1.0, 0.30, 0.72
DST_MIN, SRC_MIN = 1.05, 0.9


def headroom(p, n, boxes, floors):
    def blocked(q):
        if not any((q >= a).all() and (q <= b).all() for a, b in floors):
            return True
        return any((q >= a).all() and (q <= b).all() for a, b in boxes)
    if blocked(p):
        return -9.0
    gaps = []
    for s in (1, -1):
        t = 0.0
        while t < 6 and not blocked(p + s * n * t):
            t += 0.02
        gaps.append(t)
    return max(gaps) - R_OBS - ROBOT_W


out, report = {}, []
for lid in IDS:
    rows = json.load(open(f"{D}/e_{lid}.json"))
    g = json.load(open(f"{D}/e_{lid}_geom.json"))
    boxes = [(np.array(a), np.array(b)) for a, b in g["boxes"]]
    floors = [(np.array(a), np.array(b)) for a, b in g["floors"]]
    for r in rows:
        if "error" in r:
            report.append((lid, r["route"], "error")); continue
        cur = -9.0 if r["start_inside"] else r["cmax"]
        if cur >= TARGET:
            continue
        src, dst, dflt = np.array(r["src"]), np.array(r["dst"]), np.array(r["default"])
        L = np.linalg.norm(dst - src); d = (dst - src) / L; n = np.array([-d[1], d[0]])
        best = (cur, None)
        for t in np.arange(SRC_MIN, L - DST_MIN + 1e-9, 0.05):
            p = src + d * t
            h = headroom(p, n, boxes, floors)
            if h > best[0]:
                best = (h, p)
        h, p = best
        if p is not None and h > cur:
            out[(lid, r["route"])] = [round(float(x), 3) for x in (p - dflt)]
        report.append((lid, r["route"], f"{cur:.2f} -> {h:.2f}" + ("" if h >= TARGET else "  (still short)")))

for x in report:
    print(*x)
print("TUNED =", json.dumps({f"{k[0]}:{k[1]}": v for k, v in out.items()}))
