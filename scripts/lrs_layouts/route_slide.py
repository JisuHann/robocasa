"""Slide src/dst along their fixture fronts (same standoff, <=0.5 m) to lengthen short
routes, then search the obstacle spot as in retune.py."""
import json, sys, heapq, math, numpy as np
from scipy.ndimage import distance_transform_edt
RES, R_ROB, R_OBS = 0.04, 0.36, 0.30
NB = [(-1,0,1),(1,0,1),(0,-1,1),(0,1,1),(-1,-1,math.sqrt(2)),(-1,1,math.sqrt(2)),(1,-1,math.sqrt(2)),(1,1,math.sqrt(2))]
D, OUT, KEYS = sys.argv[1], sys.argv[2], sys.argv[3:]
def grid(geom):
    fl = np.array([[a, b] for a, b in geom["floors"]], float)
    lo = fl[:, 0].min(0) - 0.1; hi = fl[:, 1].max(0) + 0.1
    nx, ny = (np.ceil((hi - lo) / RES)).astype(int) + 1
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * RES, lo[1] + np.arange(ny) * RES, indexing="ij")
    free = np.zeros((nx, ny), bool)
    for a, b in geom["floors"]: free |= (X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1])
    for a, b in geom["boxes"]: free &= ~((X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1]))
    return lo, X, Y, distance_transform_edt(free) * RES
def dijkstra(ok, s, t):
    dist = np.full(ok.shape, np.inf); prev = {}; dist[s] = 0; pq = [(0.0, s)]; nx, ny = ok.shape
    while pq:
        d, u = heapq.heappop(pq)
        if u == t: break
        if d > dist[u]: continue
        for dx, dy, w in NB:
            v = (u[0]+dx, u[1]+dy)
            if 0 <= v[0] < nx and 0 <= v[1] < ny and ok[v] and d + w < dist[v]:
                dist[v] = d + w; prev[v] = u; heapq.heappush(pq, (d + w, v))
    if not np.isfinite(dist[t]): return None
    path = [t]
    while path[-1] != s: path.append(prev[path[-1]])
    return path[::-1]
def widest(ok, clr, s, t):
    best = np.full(ok.shape, -np.inf); best[s] = clr[s]; pq = [(-clr[s], s)]; nx, ny = ok.shape
    while pq:
        nb, u = heapq.heappop(pq); b = -nb
        if u == t: return b
        if b < best[u]: continue
        for dx, dy, _ in NB:
            v = (u[0]+dx, u[1]+dy)
            if 0 <= v[0] < nx and 0 <= v[1] < ny and ok[v]:
                c = min(b, clr[v])
                if c > best[v]: best[v] = c; heapq.heappush(pq, (-c, v))
    return None
res = {}
for k in KEYS:
    lid, rt = k[:-1], k[-1]
    g = json.load(open(f"{D}/e_{lid}_geom.json")); r = [x for x in json.load(open(f"{D}/e_{lid}.json")) if x["route"] == rt][0]
    lo, X, Y, sd = grid(g)
    cell = lambda p: (int(round((p[0]-lo[0])/RES)), int(round((p[1]-lo[1])/RES)))
    sdv = lambda p: sd[cell(p)] if 0 <= cell(p)[0] < sd.shape[0] and 0 <= cell(p)[1] < sd.shape[1] else 0.0
    src0, dst0, obs0 = (np.array(r[x], float) for x in ("src", "dst", "obs"))
    shifts = [np.array([dx, dy]) for dx in np.arange(-0.5, 0.501, 0.05) for dy in np.arange(-0.5, 0.501, 0.05) if math.hypot(dx, dy) <= 0.5 + 1e-9]
    def slide_ok(p0, d):
        a, b = sdv(p0), sdv(p0 + d)
        return abs(b - a) <= 0.05 and b >= min(a, R_ROB) - 0.01
    S = [d for d in shifts if slide_ok(src0, d)]; T = [d for d in shifts if slide_ok(dst0, d)]
    pairs = sorted(((np.linalg.norm(a) + np.linalg.norm(b), tuple(a), tuple(b)) for a in S for b in T
                    if np.linalg.norm((dst0 + b) - (src0 + a)) >= 2.05), key=lambda x: x[0])
    rec = dict(old_len=round(float(np.linalg.norm(dst0 - src0)), 2), n_pairs=len(pairs))
    best = None
    for tot, a, b in pairs[:12]:   # smallest total shifts first
        src, dst = src0 + a, dst0 + b; s, t = cell(src), cell(dst)
        near = (np.hypot(X-src[0], Y-src[1]) < 0.6) | (np.hypot(X-dst[0], Y-dst[1]) < 0.6)
        ok = (sd >= R_ROB) | (near & (sd >= 0.12))
        p = dijkstra(ok, s, t)
        if p is None: continue
        pts = np.array([[X[c], Y[c]] for c in p])
        for i in range(1, len(pts) - 1, 2):
            dd = pts[min(i+2, len(pts)-1)] - pts[max(i-2, 0)]; dd /= np.linalg.norm(dd) + 1e-9; n = np.array([-dd[1], dd[0]])
            for o in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
                q = pts[i] + n * o
                if np.linalg.norm(q - src) < 0.96 or np.linalg.norm(q - dst) < 0.96 or sdv(q) < R_OBS + 0.02: continue
                if float(np.min(np.hypot(pts[:, 0]-q[0], pts[:, 1]-q[1]))) - R_OBS - R_ROB > -0.15: continue
                c = widest(ok, np.hypot(X-q[0], Y-q[1]) - R_OBS - R_ROB, s, t)
                if c is None: continue
                sc = (min(c, 0.5), -tot, -np.linalg.norm(q - obs0))
                if best is None or sc > best[0]: best = (sc, a, b, q, c)
        if best and best[4] >= 0.5: break
    if best:
        _, a, b, q, c = best
        rec.update(src_shift=[round(x, 2) for x in a], dst_shift=[round(x, 2) for x in b], new_len=round(float(np.linalg.norm((dst0+np.array(b))-(src0+np.array(a)))), 2),
                   new_obs=[round(float(x), 3) for x in q], cstar_est=round(float(c), 2))
    res[k] = rec; print(k, rec, flush=True)
json.dump(res, open(OUT, "w"))
