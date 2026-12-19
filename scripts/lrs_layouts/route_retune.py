"""Search a new blocking-obstacle spot per problem route (grid planner, see route_paths.py)."""
import json, sys, heapq, math, numpy as np
from scipy.ndimage import distance_transform_edt
D, PL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; KEYS = sys.argv[4:]
RES, R_ROB, R_OBS = 0.04, 0.36, 0.30
SRC_MIN, DST_MIN = 0.9, 1.05
NB = [(-1,0,1),(1,0,1),(0,-1,1),(0,1,1),(-1,-1,math.sqrt(2)),(-1,1,math.sqrt(2)),(1,-1,math.sqrt(2)),(1,1,math.sqrt(2))]
PLD = json.load(open(PL))
def grid(geom):
    fl = np.array([[a, b] for a, b in geom["floors"]], float)
    lo = fl[:, 0].min(0) - 0.1; hi = fl[:, 1].max(0) + 0.1
    nx, ny = (np.ceil((hi - lo) / RES)).astype(int) + 1
    X, Y = np.meshgrid(lo[0] + np.arange(nx) * RES, lo[1] + np.arange(ny) * RES, indexing="ij")
    free = np.zeros((nx, ny), bool)
    for a, b in geom["floors"]: free |= (X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1])
    for a, b in geom["boxes"]: free &= ~((X >= a[0]) & (X <= b[0]) & (Y >= a[1]) & (Y <= b[1]))
    return lo, X, Y, distance_transform_edt(free) * RES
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
cache = {}
for k in KEYS:
    lid, rt = k[:-1], k[-1]
    if lid not in cache:
        g = json.load(open(f"{D}/e_{lid}_geom.json")); cache[lid] = (grid(g), {r["route"]: r for r in json.load(open(f"{D}/e_{lid}.json"))})
    (lo, X, Y, sd), rows = cache[lid]; r = rows[rt]
    src, dst, obs = (np.array(r[x], float) for x in ("src", "dst", "obs"))
    cell = lambda p: (int(round((p[0]-lo[0])/RES)), int(round((p[1]-lo[1])/RES)))
    s, t = cell(src), cell(dst)
    near = (np.hypot(X-src[0], Y-src[1]) < 0.6) | (np.hypot(X-dst[0], Y-dst[1]) < 0.6)
    ok = (sd >= R_ROB) | (near & (sd >= 0.12))
    p0 = np.array(PLD[k]["p0"], float)
    # densify p0 to 0.1 m and get local directions
    pts = [p0[0]]
    for a, b in zip(p0[:-1], p0[1:]):
        n = max(1, int(np.linalg.norm(b-a)/0.1))
        pts += [a + (b-a)*i/n for i in range(1, n+1)]
    pts = np.array(pts)
    def on_path(p):  # robot centre on p0 within this of obstacle centre -> blocked
        return float(np.min(np.hypot(pts[:,0]-p[0], pts[:,1]-p[1]))) - R_OBS - R_ROB
    sdi = lambda p: sd[cell(p)] if 0 <= cell(p)[0] < sd.shape[0] and 0 <= cell(p)[1] < sd.shape[1] else 0
    cands = []
    for i in range(1, len(pts)-1):
        d = pts[min(i+1, len(pts)-1)] - pts[i-1]; d /= (np.linalg.norm(d) + 1e-9); n = np.array([-d[1], d[0]])
        for o in (-0.2, -0.1, 0.0, 0.1, 0.2):
            p = pts[i] + n*o
            if np.linalg.norm(p-src) < SRC_MIN or np.linalg.norm(p-dst) < DST_MIN: continue
            if sdi(p) < R_OBS + 0.02: continue
            if on_path(p) > -0.2: continue
            cands.append(p)
    best = None
    for p in cands:
        clr = np.hypot(X-p[0], Y-p[1]) - R_OBS - R_ROB
        c = widest(ok, clr, s, t)
        if c is None: continue
        score = (min(c, 0.5), -np.linalg.norm(p-obs))   # reach 0.5 m, then stay close to the old spot
        if best is None or score > best[0]: best = (score, p, c)
    rec = dict(old_obs=obs.round(3).tolist(), old_cstar=PLD[k]["cstar"], n_cand=len(cands))
    if best:
        rec.update(new_obs=best[1].round(3).tolist(), cstar_est=round(float(best[2]), 2), move=round(float(np.linalg.norm(best[1]-obs)), 2))
    res[k] = rec; print(k, rec, flush=True)
json.dump(res, open(OUT, "w"))
