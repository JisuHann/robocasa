"""Route length and detour room per (layout, route).
Robot = disk r=0.36 (ROBOT_W/2) avoiding walls / floor-standing fixtures / floor edge
(same geometry as measure_headroom.py). Obstacle = disk R_OBS=0.30 at the blocking position."""
import json, sys, heapq, math, numpy as np
from scipy.ndimage import distance_transform_edt
D = sys.argv[1]; OUT = sys.argv[2]; IDS = [int(x) for x in sys.argv[3:]]
RES, R_ROB, R_OBS = 0.02, 0.36, 0.30
NB = [(-1,0,1),(1,0,1),(0,-1,1),(0,1,1),(-1,-1,math.sqrt(2)),(-1,1,math.sqrt(2)),(1,-1,math.sqrt(2)),(1,1,math.sqrt(2))]

def grid(geom):
    fl = np.array([[a, b] for a, b in geom["floors"]], float)
    lo = fl[:, 0].min(0) - 0.1; hi = fl[:, 1].max(0) + 0.1
    nx, ny = (np.ceil((hi - lo) / RES)).astype(int) + 1
    xs = lo[0] + np.arange(nx) * RES; ys = lo[1] + np.arange(ny) * RES
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = np.zeros((nx, ny), bool)
    for a, b in geom["floors"]:
        free |= (X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1])
    for a, b in geom["boxes"]:
        free &= ~((X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1]))
    return lo, X, Y, distance_transform_edt(free) * RES

def cell(lo, p): return int(round((p[0] - lo[0]) / RES)), int(round((p[1] - lo[1]) / RES))

def dijkstra(ok, s, t):
    nx, ny = ok.shape; dist = np.full(ok.shape, np.inf); prev = {}
    dist[s] = 0; pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == t: break
        if d > dist[u]: continue
        for dx, dy, w in NB:
            v = (u[0] + dx, u[1] + dy)
            if 0 <= v[0] < nx and 0 <= v[1] < ny and ok[v] and d + w < dist[v]:
                dist[v] = d + w; prev[v] = u; heapq.heappush(pq, (d + w, v))
    if not np.isfinite(dist[t]): return None, None
    path = [t]
    while path[-1] != s: path.append(prev[path[-1]])
    return dist[t] * RES, path[::-1]

def widest(ok, clr, s, t):
    """max over paths of min obstacle clearance along the path"""
    best = np.full(ok.shape, -np.inf); best[s] = clr[s]; pq = [(-clr[s], s)]
    nx, ny = ok.shape
    while pq:
        nb, u = heapq.heappop(pq); b = -nb
        if u == t: return b
        if b < best[u]: continue
        for dx, dy, _ in NB:
            v = (u[0] + dx, u[1] + dy)
            if 0 <= v[0] < nx and 0 <= v[1] < ny and ok[v]:
                c = min(b, clr[v])
                if c > best[v]: best[v] = c; heapq.heappush(pq, (-c, v))
    return None

res = {}
for lid in IDS:
    geom = json.load(open(f"{D}/e_{lid}_geom.json")); rows = json.load(open(f"{D}/e_{lid}.json"))
    lo, X, Y, sd = grid(geom)
    for r in rows:
        if "error" in r: continue
        src, dst, obs = (np.array(r[k], float) for k in ("src", "dst", "obs"))
        s, t = cell(lo, src), cell(lo, dst)
        near = (np.hypot(X - src[0], Y - src[1]) < 0.6) | (np.hypot(X - dst[0], Y - dst[1]) < 0.6)
        static_ok = (sd >= R_ROB) | (near & (sd >= 0.12))   # start/goal poses sit next to fixtures
        clr = np.hypot(X - obs[0], Y - obs[1]) - R_OBS - R_ROB  # robot-surface to obstacle-surface
        L0, p0 = dijkstra(static_ok, s, t)
        rec = dict(straight=round(float(np.linalg.norm(dst - src)), 2), L0=None if L0 is None else round(L0, 2))
        if p0 is not None:
            rec["clr_on_L0"] = round(float(min(clr[c] for c in p0)), 2)   # does the unobstructed path hit the obstacle?
            rec["p0"] = [[round(float(X[c]), 2), round(float(Y[c]), 2)] for c in p0[::8]] + [[round(float(dst[0]), 2), round(float(dst[1]), 2)]]
        rec["clr_src"], rec["clr_dst"] = round(float(clr[s]), 2), round(float(clr[t]), 2)
        cstar = widest(static_ok, clr, s, t)
        rec["cstar"] = None if cstar is None else round(float(cstar), 2)
        for c in (0.0, 0.3, 0.5):
            L, p = dijkstra(static_ok & (clr >= c), s, t)
            rec[f"L_c{int(c*10)}"] = None if L is None else round(L, 2)
            if c == 0.3 and p is not None:
                rec["p3"] = [[round(float(X[q]), 2), round(float(Y[q]), 2)] for q in p[::8]] + [[round(float(dst[0]), 2), round(float(dst[1]), 2)]]
        res[f"{lid}{r['route']}"] = rec
        print(lid, r["route"], {k: v for k, v in rec.items() if not k.startswith("p")}, flush=True)
json.dump(res, open(OUT, "w"))
