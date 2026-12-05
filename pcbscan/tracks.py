"""From copper mask to tracks: skeleton -> graph -> chains -> lines and arcs."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


@dataclass
class TrackParams:
    smooth_mm: float = 0.053         # blur the mask before skeletonising
    pad_clearance_mm: float = 0.085  # pad zone = pad radius + this
    snap_mm: float = 0.30            # nodes this close to a pad are pulled onto it
    spur_mm: float = 0.85            # drop shorter dangling spurs (at least 3x track width)
    stub_mm: float = 3.4             # drop pad -> free end pieces shorter than this
    island_mm: float = 8.5           # drop track pieces without a pad shorter than this
    tolerance_mm: float = 0.056      # max. deviation when fitting lines and arcs
    tolerance_rel: float = 0.12      # ... or this fraction of the track width
    tangential: bool = True          # pieces join without kinks (corners become radii)
    line_preference: float = 0.75    # take a line instead of an arc if it reaches this far
    radius_min_mm: float = 0.5       # smallest allowed arc radius
    radius_max_mm: float = 60.0      # larger radii count as straight
    widths: list = field(default_factory=lambda: [0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8,
                                                   1.0, 1.2, 1.5, 2.0, 2.5, 3.0])


# German keys from projects created with version 0.1/0.2
TRACK_ALIASES = {
    "glaettung_mm": "smooth_mm", "pad_abstand_mm": "pad_clearance_mm", "fang_mm": "snap_mm",
    "sporn_min_mm": "spur_mm", "stummel_mm": "stub_mm", "insel_mm": "island_mm",
    "toleranz_mm": "tolerance_mm", "toleranz_rel": "tolerance_rel", "gerade_vorzug": "line_preference",
    "breiten": "widths",
}


@dataclass
class TrackResult:
    prims: list            # ('line', p0, p1, w_mm) / ('arc', p0, pm, p1, w_mm), points in px
    chains: list           # (a, b, pts, w_mm)
    free_ends: np.ndarray  # (n,2) px
    pad_used: np.ndarray   # bool per pad
    stats: dict


def _neighbors_count(sk):
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    return cv2.filter2D(sk, -1, k, borderType=cv2.BORDER_CONSTANT) * sk


def _trace_graph(sk):
    H, W = sk.shape
    nb = _neighbors_count(sk)
    node = (sk > 0) & (nb != 2)
    nl, nn = ndi.label(node, structure=np.ones((3, 3)))
    NC = np.array(ndi.center_of_mass(node, nl, range(1, nn + 1))) if nn else np.zeros((0, 2))
    ys, xs = np.nonzero(sk)
    idx = -np.ones((H, W), np.int32)
    idx[ys, xs] = np.arange(len(ys))
    vis = np.zeros(len(ys), bool)
    nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def neigh(y, x):
        for dy, dx in nbr:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and sk[yy, xx]:
                yield yy, xx

    raw = []
    for y0, x0 in zip(*np.nonzero(node)):
        na = int(nl[y0, x0])
        for y1, x1 in neigh(y0, x0):
            if node[y1, x1] or vis[idx[y1, x1]]:
                continue
            path = [(y0, x0), (y1, x1)]
            vis[idx[y1, x1]] = True
            prev = (y0, x0)
            py, px = y1, x1
            nbn = None
            while True:
                nxt = None
                for yy, xx in neigh(py, px):
                    if (yy, xx) == prev:
                        continue
                    if node[yy, xx]:
                        if nl[yy, xx] != na or len(path) > 2:
                            nbn = int(nl[yy, xx])
                            path.append((yy, xx))
                            break
                        continue
                    if vis[idx[yy, xx]]:
                        continue
                    nxt = (yy, xx)
                    break
                if nbn is not None or nxt is None:
                    break
                vis[idx[nxt]] = True
                prev = (py, px)
                path.append(nxt)
                py, px = nxt
            raw.append((na, nbn, np.array(path)))
    return raw, NC


# ---------------------------------------------------------------- free fitting

def _resample(p, step=2.0):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < 1e-6:
        return p[:1]
    t = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def _smooth(p, sig):
    if len(p) < 5:
        return p
    pad = int(3 * sig)
    if len(p) <= pad + 1:
        pad = len(p) - 2
    e0 = 2 * p[0] - p[1:pad + 1][::-1]
    e1 = 2 * p[-1] - p[-pad - 1:-1][::-1]
    ext = np.vstack([e0, p, e1])
    q = np.c_[gaussian_filter1d(ext[:, 0], sig), gaussian_filter1d(ext[:, 1], sig)][pad:pad + len(p)]
    q[0] = p[0]
    q[-1] = p[-1]
    return q


def circle3(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    return np.array([ux, uy]), float(np.hypot(ax - ux, ay - uy))


def _dev_line(P, i, j):
    a, b = P[i], P[j]
    v = b - a
    L = np.hypot(*v)
    if L < 1e-6:
        return 1e9
    q = P[i:j + 1] - a
    return float(np.max(np.abs(q[:, 0] * v[1] - q[:, 1] * v[0]) / L))


def _dev_arc(P, i, j, r_min=25.0, r_max=40000.0):
    mid = (i + j) // 2
    r = circle3(P[i], P[mid], P[j])
    if r is None:
        return 1e9
    c, R = r
    if R > r_max or R < r_min:
        return 1e9
    q = P[i:j + 1]
    dv = np.max(np.abs(np.hypot(*(q - c).T) - R))
    ang = np.unwrap(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))
    sw = ang[-1] - ang[0]
    if abs(sw) > np.pi * 0.95 or np.any(np.diff(ang) * np.sign(sw) < -0.05):
        return 1e9
    return float(dv)


def _reach(P, i, fn, tol):
    n = len(P)
    lo = i + 1
    step = 2
    hi = None
    while True:
        jj = min(n - 1, i + step)
        if fn(P, i, jj) <= tol:
            lo = jj
            if jj == n - 1:
                return lo
            step *= 2
        else:
            hi = jj
            break
    while hi - lo > 1:
        m = (lo + hi) // 2
        if fn(P, i, m) <= tol:
            lo = m
        else:
            hi = m
    return lo


def fit_polyline(P, tol, r_min=25.0, r_max=40000.0):
    out = []
    i = 0
    n = len(P)
    while i < n - 1:
        jl = _reach(P, i, _dev_line, tol)
        ja = _reach(P, i, lambda P, a, b: _dev_arc(P, a, b, r_min, r_max), tol) if n - i > 6 else i
        if ja > jl + 3 and ja - i >= 6:
            mid = (i + ja) // 2
            out.append(("arc", P[i].copy(), P[mid].copy(), P[ja].copy()))
            i = ja
        else:
            out.append(("line", P[i].copy(), P[jl].copy()))
            i = jl
    return out


# ---------------------------------------------------------------- tangential fitting (G1)

def _unit(v):
    n = np.hypot(v[0], v[1])
    return v / n if n > 1e-9 else v


def _perp(t):
    return np.array([-t[1], t[0]])


def _dev_ray(P, i, j, t):
    q = P[i:j + 1] - P[i]
    along = q @ t
    if along[-1] <= 0 or np.any(np.diff(along) < -1.0):
        return 1e9
    return float(np.max(np.abs(q[:, 0] * t[1] - q[:, 1] * t[0])))


def _tan_arc(P0, t, P1):
    """Circle with direction t at P0 that passes through P1 -> (centre, R, sweep) or None."""
    c = P1 - P0
    n = _perp(t)
    cn = float(c @ n)
    if abs(cn) < 1e-6:
        return None
    R = float(c @ c) / (2 * cn)          # signed
    C = P0 + R * n
    sweep = 2 * np.arctan2(cn, float(c @ t))
    return C, R, sweep


def _dev_tarc(P, i, j, t, Rmin, Rmax):
    a = _tan_arc(P[i], t, P[j])
    if a is None:
        return 1e9
    C, R, sw = a
    if abs(R) < Rmin or abs(R) > Rmax or abs(sw) > np.pi * 0.95:
        return 1e9
    q = P[i:j + 1]
    ang = np.unwrap(np.arctan2(q[:, 1] - C[1], q[:, 0] - C[0]))
    ang -= ang[0]
    if np.any(np.diff(ang) * np.sign(sw) < -0.05):
        return 1e9
    return float(np.max(np.abs(np.hypot(*(q - C).T) - abs(R))))


def _reach_fn(P, i, f):
    """Largest j with f(j) <= 0. Short spans may fail (e.g. radius too small), so the first
    points are tried one by one, then exponential plus binary search."""
    n = len(P)
    start = None
    for jj in range(i + 1, min(n, i + 13)):
        if f(jj) <= 0:
            start = jj
            break
    if start is None:
        return i
    lo, step, hi = start, 2, None
    while True:
        jj = min(n - 1, start + step)
        if jj == lo:
            return lo
        if f(jj) <= 0:
            lo = jj
            if jj == n - 1:
                return lo
            step *= 2
        else:
            hi = jj
            break
    while hi - lo > 1:
        m = (lo + hi) // 2
        if f(m) <= 0:
            lo = m
        else:
            hi = m
    return lo


def fit_tangent(P, tol, line_preference=0.75, r_min=25.0, r_max=2500.0):
    """Lines and arcs with continuous direction. P: dense, smoothed point sequence (px).
    A line continues the direction of the previous piece, an arc starts tangentially.
    Each piece only extends as far as the next one can still join tangentially."""
    n = len(P)
    if n < 2:
        return []
    k = min(n - 1, 6)
    t0 = _unit(P[k] - P[0])

    def reaches(i, cur, t):
        Q = P.copy()
        Q[i] = cur
        jl = _reach_fn(Q, i, lambda j: _dev_ray(Q, i, j, t) - tol)
        ja = _reach_fn(Q, i, lambda j: _dev_tarc(Q, i, j, t, r_min, r_max) - tol)
        return jl, ja

    def take(kind, i, j, cur, t):
        if kind == "line":
            end = P[j].copy() if j == n - 1 else cur + t * float((P[j] - cur) @ t)
            return ("line", cur.copy(), end), end, t
        C, R, sw = _tan_arc(cur, t, P[j])
        a0 = np.arctan2(cur[1] - C[1], cur[0] - C[0])
        am = a0 + sw / 2
        mid = C + abs(R) * np.array([np.cos(am), np.sin(am)])
        ca, sa = np.cos(sw), np.sin(sw)
        t2 = _unit(np.array([ca * t[0] - sa * t[1], sa * t[0] + ca * t[1]]))
        return ("arc", cur.copy(), mid, P[j].copy()), P[j].copy(), t2

    out = []
    i, cur, t = 0, P[0].copy(), t0
    while i < n - 1:
        jl, ja = reaches(i, cur, t)
        if jl <= i and ja <= i:
            j = min(n - 1, i + 3)                       # fallback: short kink
            out.append(("line", cur.copy(), P[j].copy()))
            t = _unit(P[min(n - 1, j + 3)] - P[j]) if j < n - 1 else _unit(P[j] - cur)
            cur, i = P[j].copy(), j
            continue
        kind, jmax = ("line", jl) if (jl - i) >= line_preference * (ja - i) else ("arc", ja)
        # choose the end so that this piece plus the next one get furthest
        if jmax >= n - 1:
            chosen = take(kind, i, jmax, cur, t) + (jmax,)
        else:
            lo = max(i + 1, jmax - max(12, int(0.6 * (jmax - i))))
            cands = sorted(set(np.linspace(lo, jmax, min(16, jmax - lo + 1)).astype(int)))
            best = None
            for jj in cands:
                prim, end, t2 = take(kind, i, jj, cur, t)
                nl, na = reaches(jj, end, t2)
                score = max(nl, na)
                if best is None or score > best[0] or (score == best[0] and jj > best[1][3]):
                    best = (score, (prim, end, t2, jj))
            chosen = best[1]
        prim, end, t2, j = chosen
        if prim[0] == "arc" or np.hypot(*(end - cur)) > 0.5:
            out.append(prim)
        cur, t, i = end, t2, j
    return out


# ---------------------------------------------------------------- main function

def extract_tracks(copper: np.ndarray, pads: np.ndarray, connect: np.ndarray | None,
                   mm_per_px: float, p: TrackParams, progress=None) -> TrackResult:
    """copper: copper mask (uint8). pads: (n, 3) x, y, r in px (board pads and detected pads).
    connect: mask of connection areas (e.g. edge contacts), may be None."""
    s = mm_per_px
    H, W = copper.shape
    say = progress or (lambda *_: None)
    PX, PY, PR = (pads[:, 0], pads[:, 1], pads[:, 2]) if len(pads) else (np.zeros(0),) * 3

    # remove zones around pads and connection areas from the track mask
    say("pad zones")
    pz = np.zeros_like(copper)
    m_ = p.pad_clearance_mm / s
    for x, y, r in zip(PX, PY, PR):
        cv2.circle(pz, (int(round(x)), int(round(y))), int(r + m_), 1, -1)
    zone_lab = None
    zone_pad = {}
    if connect is not None and connect.any():
        pz |= (connect > 0).astype(np.uint8)
        zone_lab, nz = ndi.label(connect > 0)
        cents = ndi.center_of_mass(connect > 0, zone_lab, range(1, nz + 1))
        for zi, (cy, cx) in enumerate(cents, 1):
            inside = [j for j in range(len(PX))
                      if 0 <= int(PY[j]) < H and 0 <= int(PX[j]) < W and zone_lab[int(PY[j]), int(PX[j])] == zi]
            if inside:
                j = min(inside, key=lambda j: np.hypot(PX[j] - cx, PY[j] - cy))
                zone_pad[zi] = ("p", int(j))
            else:
                zone_pad[zi] = ("z", zi, float(cx), float(cy))
    tr = (copper & (1 - pz)).astype(np.float32)
    sig = p.smooth_mm / s
    if sig > 0.3:
        tr = (cv2.GaussianBlur(tr, (0, 0), sig) > 0.5)
    tr = tr.astype(np.uint8)
    dt = cv2.distanceTransform(tr, cv2.DIST_L2, 5)

    say("skeleton")
    sk = skeletonize(tr > 0).astype(np.uint8)
    say("graph")
    raw, NC = _trace_graph(sk)
    npos = {i + 1: (NC[i, 1], NC[i, 0]) for i in range(len(NC))}
    nid = len(NC) + 1
    edges = []
    for a, b, path in raw:
        if b is None:
            b = nid
            npos[b] = (path[-1][1], path[-1][0])
            nid += 1
        L = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
        c = path[4:-4] if len(path) > 12 else path
        w = 2 * float(np.median(dt[c[:, 0], c[:, 1]]))
        edges.append(dict(a=a, b=b, path=path[:, ::-1].astype(float), L=L, w=w))

    # pull nodes onto pads / connection areas
    tree = cKDTree(np.c_[PX, PY]) if len(PX) else None
    fang = p.snap_mm / s
    dil = None
    if zone_lab is not None:
        k = int(fang) * 2 + 1
        dil = cv2.dilate(zone_lab.astype(np.float32), np.ones((k, k), np.uint8)).astype(np.int32)
    rename = {}
    for n, (x, y) in list(npos.items()):
        xi, yi = int(round(x)), int(round(y))
        if dil is not None and 0 <= yi < H and 0 <= xi < W and dil[yi, xi] > 0:
            rename[n] = zone_pad[int(dil[yi, xi])]
            continue
        if tree is not None:
            d, j = tree.query((x, y))
            if d < PR[j] + fang:
                rename[n] = ("p", int(j))
    for e in edges:
        e["a"] = rename.get(e["a"], e["a"])
        e["b"] = rename.get(e["b"], e["b"])
    for j in range(len(PX)):
        npos[("p", j)] = (PX[j], PY[j])
    for z in zone_pad.values():
        if z[0] == "z":
            npos[z] = (z[2], z[3])

    def ispad(n):
        return isinstance(n, tuple)

    edges = [e for e in edges if not (e["a"] == e["b"] and (ispad(e["a"]) or e["L"] < 1.7 / s))]

    def degree():
        d = defaultdict(int)
        for e in edges:
            d[e["a"]] += 1
            d[e["b"]] += 1
        return d

    say("cleanup")
    sporn = p.spur_mm / s
    short = 3.2 / s
    for _ in range(6):
        deg = degree()
        keep = []
        rem = 0
        for e in edges:
            fa = deg[e["a"]] == 1 and not ispad(e["a"])
            fb = deg[e["b"]] == 1 and not ispad(e["b"])
            if (fa or fb) and e["L"] < max(3 * e["w"], sporn):
                rem += 1
                continue
            if fa and fb and e["L"] < 2.6 / s:
                rem += 1
                continue
            keep.append(e)
        edges = keep
        best = {}
        for e in edges:
            key = frozenset([e["a"], e["b"]]) if e["a"] != e["b"] else (e["a"],)
            if e["L"] < short and (key not in best or best[key]["L"] < e["L"]):
                best[key] = e
        edges = [e for e in edges if e["L"] >= short or
                 best.get(frozenset([e["a"], e["b"]]) if e["a"] != e["b"] else (e["a"],)) is e]
        if rem == 0:
            break

    par = {}

    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for e in edges:
        par[f(e["a"])] = f(e["b"])
    cl = defaultdict(float)
    cp = defaultdict(bool)
    for e in edges:
        r = f(e["a"])
        cl[r] += e["L"]
        cp[r] |= ispad(e["a"]) or ispad(e["b"])
    edges = [e for e in edges if cp[f(e["a"])] or cl[f(e["a"])] > p.island_mm / s]

    # chains through nodes of degree 2
    say("chains")
    deg = degree()
    adj = defaultdict(list)
    for i, e in enumerate(edges):
        adj[e["a"]].append(i)
        adj[e["b"]].append(i)
    used = np.zeros(len(edges), bool)
    chains = []

    def walk(start, i):
        pts = [np.array(npos[start])[None]]
        ws = []
        n = start
        while True:
            used[i] = True
            e = edges[i]
            pts.append(e["path"] if e["a"] == n else e["path"][::-1])
            ws.append((e["w"], e["L"]))
            n = e["b"] if e["a"] == n else e["a"]
            if ispad(n) or deg[n] != 2:
                break
            nx = [j for j in adj[n] if not used[j]]
            if not nx:
                break
            i = nx[0]
        pts.append(np.array(npos[n])[None])
        return start, n, np.vstack(pts), ws

    for n in list(adj):
        if ispad(n) or deg[n] != 2:
            for i in adj[n]:
                if not used[i]:
                    chains.append(walk(n, i))
    for i in range(len(edges)):
        if not used[i]:
            chains.append(walk(edges[i]["a"], i))

    # fitting
    say("fitting")
    WSET = np.array(p.widths, float)
    deg = defaultdict(int)
    for a, b, _, _ in chains:
        deg[a] += 1
        deg[b] += 1
    prims = []
    out_chains = []
    free = []
    used_pads = np.zeros(len(PX), bool)
    stub = p.stub_mm / s
    for a, b, pts, ws in chains:
        L = float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))
        fa = not ispad(a) and deg[a] == 1
        fb = not ispad(b) and deg[b] == 1
        if fa and fb and L < 5.5 / s:
            continue
        if a == b and ispad(a) and L < 6.4 / s:
            continue
        if ((fa and ispad(b)) or (fb and ispad(a))) and L < stub:
            continue
        w = np.array([x[0] for x in ws])
        l = np.array([x[1] for x in ws])
        o = np.argsort(w)
        cw = np.cumsum(l[o])
        wmed = w[o][np.searchsorted(cw, cw[-1] / 2)]
        wmm = float(WSET[np.argmin(np.abs(WSET - wmed * s))])
        q = _resample(pts, 2.0)
        q = _smooth(q, min(0.26 / s, max(0.086 / s, wmed * 0.8)))
        tol = max(p.tolerance_mm / s, p.tolerance_rel * wmm / s)
        if p.tangential:
            fitted = fit_tangent(q, tol, p.line_preference, p.radius_min_mm / s, p.radius_max_mm / s)
        else:
            fitted = fit_polyline(q, tol, p.radius_min_mm / s, p.radius_max_mm / s)
        for pr in fitted:
            prims.append(pr + (wmm,))
        out_chains.append((a, b, q, wmm))
        for n, fr in ((a, fa), (b, fb)):
            if fr:
                free.append(npos[n])
            if ispad(n) and n[0] == "p":
                used_pads[n[1]] = True
    stats = dict(chains=len(out_chains), elements=len(prims),
                 arcs=sum(1 for x in prims if x[0] == "arc"), free_ends=len(free))
    return TrackResult(prims, out_chains, np.array(free) if free else np.zeros((0, 2)), used_pads, stats)


def render_tracks(prims, shape, mm_per_px, value=255, thickness_scale=1.0):
    img = np.zeros(shape, np.uint8)
    for pr in prims:
        t = max(1, int(round(pr[-1] / mm_per_px * thickness_scale)))
        for pts in prim_points(pr):
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, value, t)
    return img


def prim_points(pr, n=24):
    if pr[0] == "line":
        return [np.array([pr[1], pr[2]])]
    r = circle3(pr[1], pr[2], pr[3])
    if r is None:
        return [np.array([pr[1], pr[3]])]
    c, R = r
    a0, am, a1 = (np.arctan2(*(pt - c)[::-1]) for pt in (pr[1], pr[2], pr[3]))
    ang = np.unwrap([a0, am, a1])
    if not (min(ang[0], ang[2]) <= ang[1] <= max(ang[0], ang[2])):
        ang[2] += 2 * np.pi if ang[2] < ang[0] else -2 * np.pi
    t = np.linspace(ang[0], ang[2], n)
    return [np.c_[c[0] + R * np.cos(t), c[1] + R * np.sin(t)]]
