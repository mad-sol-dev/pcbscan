"""Reading and writing KiCad boards (.kicad_pcb, KiCad 10 format: nets referenced by name).

The parser is deliberately simple: it assumes the file was formatted by KiCad itself
(top-level blocks start with "\\n\\t(" and end with "\\n\\t)").
"""
from __future__ import annotations

import base64
import io
import math
import re
import uuid
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- Parser

def _top_blocks(s: str):
    """Returns (kind, start, end) of all top-level blocks. start points at '('."""
    out = []
    end = s.rstrip().rfind(")")
    i = s.find("\n") + 1
    while True:
        j = s.find("\n\t(", i)
        if j < 0 or j >= end:
            break
        m = re.match(r"\n\t\((\w+)", s[j:j + 40])
        nl = s.find("\n", j + 1)
        line = s[j + 1:nl]
        # single-line blocks: brackets balanced within the line
        if _balanced(line):
            k = nl
        else:
            k = s.find("\n\t)", j + 1) + 3
        out.append((m.group(1), j + 2, k))
        i = k
    return out


def _balanced(line: str) -> bool:
    d = 0
    q = False
    prev = ""
    for c in line:
        if c == '"' and prev != "\\":
            q = not q
        elif not q:
            d += (c == "(") - (c == ")")
        prev = c
    return d == 0


def _sub_blocks(s: str, start: int, end: int):
    """Direct child blocks of a block; start points at the block's '('."""
    out = []
    i = start + 1
    depth = 0
    a = None
    while i < end:
        c = s[i]
        if c == '"':
            j = i + 1
            while s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            i = j + 1
            continue
        if c == "(":
            if depth == 0:
                a = i
            depth += 1
        elif c == ")":
            if depth == 0:
                break
            depth -= 1
            if depth == 0:
                m = re.match(r"\((\w+)", s[a:a + 40])
                out.append((m.group(1) if m else "", a, i + 1))
        i += 1
    return out


def _xy(t: str, key: str):
    m = re.search(r"\(" + key + r" ([-\d.e]+) ([-\d.e]+)(?: ([-\d.e]+))?\)", t)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)), float(m.group(3) or 0)


# --------------------------------------------------------------------------- data types

@dataclass
class Pad:
    ref: str
    pin: str
    x: float          # mm, board coordinates
    y: float
    r: float          # mm, half of the largest side
    thru: bool
    layers: str
    start: int        # text position of the pad block
    end: int


@dataclass
class Via:
    x: float
    y: float
    r: float
    start: int
    end: int


@dataclass
class RefImage:
    x: float
    y: float
    scale: float
    layer: str
    png: bytes


@dataclass
class Board:
    path: str
    text: str
    pads: list = field(default_factory=list)
    vias: list = field(default_factory=list)
    images: list = field(default_factory=list)
    edge_bbox: tuple | None = None   # (xmin, ymin, xmax, ymax) mm

    def pads_on(self, layer: str):
        """Pads on the given copper layer (through-hole pads always)."""
        return [p for p in self.pads if p.thru or layer in p.layers or "*.Cu" in p.layers]


def load_board(path: str, with_images: bool = True) -> Board:
    return parse_board(open(path, encoding="utf-8").read(), path, with_images)


def parse_board(s: str, path: str = "", with_images: bool = True) -> Board:
    b = Board(path=path, text=s)
    pts = []
    for kind, a, e in _top_blocks(s):
        if kind == "footprint":
            head = s[a:a + 2000]
            at = _xy(head, "at")
            refm = re.search(r'\(property "Reference" "([^"]*)"', s[a:e])
            ref = refm.group(1) if refm else "?"
            X, Y, R = at
            ang = math.radians(R)
            for pk, pa, pe in _sub_blocks(s, a, e):
                if pk != "pad":
                    continue
                t = s[pa:pe]
                hm = re.match(r'\(pad "([^"]*)" (\w+)', t)
                pat = _xy(t, "at")
                size = _xy(t, "size") or (1.0, 1.0, 0)
                lay = re.search(r"\(layers ([^)]*)\)", t)
                px, py = pat[0], pat[1]
                gx = X + px * math.cos(ang) + py * math.sin(ang)
                gy = Y - px * math.sin(ang) + py * math.cos(ang)
                b.pads.append(Pad(ref, hm.group(1), gx, gy, max(size[0], size[1]) / 2,
                                  hm.group(2) in ("thru_hole", "np_thru_hole"),
                                  lay.group(1) if lay else "", pa, pe))
        elif kind == "via":
            t = s[a:e]
            at = _xy(t, "at")
            sz = re.search(r"\(size ([\d.]+)", t)
            b.vias.append(Via(at[0], at[1], float(sz.group(1)) / 2, a, e))
        elif kind == "image" and with_images:
            t = s[a:e]
            at = _xy(t, "at")
            sc = re.search(r"\(scale ([\d.e-]+)\)", t)
            ly = re.search(r'\(layer "([^"]+)"\)', t)
            dm = t.find("(data")
            data = re.sub(r'[\s"]', "", t[dm + 5:t.find(")", dm)])
            b.images.append(RefImage(at[0], at[1], float(sc.group(1)) if sc else 1.0,
                                     ly.group(1) if ly else "", base64.b64decode(data)))
        elif kind.startswith("gr_") and '(layer "Edge.Cuts")' in s[a:e]:
            t = s[a:e]
            for m in re.finditer(r"\((?:start|end|xy|mid|center) ([-\d.]+) ([-\d.]+)\)", t):
                pts.append((float(m.group(1)), float(m.group(2))))
    if pts:
        p = np.array(pts)
        b.edge_bbox = (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
    return b


# --------------------------------------------------------------------------- transform

class Transform:
    """Affine mapping scan pixel (x, y; pixel centre = i+0.5) <-> board mm."""

    def __init__(self, M):
        self.M = np.asarray(M, float).reshape(2, 3)
        A = np.vstack([self.M, [0, 0, 1]])
        self.Minv = np.linalg.inv(A)[:2]

    @property
    def mm_per_px(self) -> float:
        return float(math.sqrt(abs(np.linalg.det(self.M[:, :2]))))

    def to_mm(self, x, y):
        x = np.asarray(x, float) + 0.5
        y = np.asarray(y, float) + 0.5
        return (self.M[0, 0] * x + self.M[0, 1] * y + self.M[0, 2],
                self.M[1, 0] * x + self.M[1, 1] * y + self.M[1, 2])

    def to_px(self, X, Y):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        return (self.Minv[0, 0] * X + self.Minv[0, 1] * Y + self.Minv[0, 2] - 0.5,
                self.Minv[1, 0] * X + self.Minv[1, 1] * Y + self.Minv[1, 2] - 0.5)

    def to_list(self):
        return self.M.tolist()


_OPS = {
    "id": lambda a: a,
    "flip_x": lambda a: a[:, ::-1],
    "flip_y": lambda a: a[::-1, :],
    "rot180": lambda a: a[::-1, ::-1],
    "transpose": lambda a: a.T,
    "rot90": lambda a: np.rot90(a, 1),
    "rot270": lambda a: np.rot90(a, 3),
    "antitranspose": lambda a: np.rot90(a, 2).T,
}


def _png_ppi(png: bytes) -> float:
    """Resolution of an embedded PNG, read the way KiCad reads it (default 300 dpi)."""
    i = png.find(b"pHYs")
    if i < 0:
        return 300.0
    ppx = int.from_bytes(png[i + 4:i + 8], "big")
    unit = png[i + 12]
    if unit == 1 and ppx > 0:
        return float(round(ppx * 0.0254))
    return 300.0


def transform_from_reference(board: Board, scan_gray_small: np.ndarray, scan_shape):
    """Finds the embedded reference image that matches the scan (also mirrored or rotated)
    and derives the transform from it. scan_gray_small: downscaled grey image of the scan.
    Returns (Transform, info dict) or (None, info)."""
    import cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    H, W = scan_shape[:2]
    best = None
    for idx, ri in enumerate(board.images):
        im = Image.open(io.BytesIO(ri.png))
        Wr, Hr = im.size
        thumb = np.asarray(im.convert("L").resize((256, 256)), np.float32)
        for name, op in _OPS.items():
            src = op(scan_gray_small)
            sw, sh = (W, H) if src.shape == scan_gray_small.shape else (H, W)
            if abs((sw / sh) - (Wr / Hr)) > 0.02 * (Wr / Hr):
                continue
            t = cv2.resize(np.ascontiguousarray(src).astype(np.float32), (256, 256))
            d = float(np.mean(np.abs(t - thumb)))
            if best is None or d < best[0]:
                best = (d, idx, name, Wr, Hr, ri)
    if best is None:
        return None, {"reason": "no matching reference image in the board"}
    d, idx, name, Wr, Hr, ri = best
    if d > 40:
        return None, {"reason": f"reference image differs too much (difference {d:.1f})"}
    # point correspondence via a coordinate grid: scan pixel centres -> reference pixel centres
    n = 9
    gx, gy = np.meshgrid((np.arange(n) + 0.5) * W / n, (np.arange(n) + 0.5) * H / n)
    sx = _OPS[name](gx)
    sy = _OPS[name](gy)
    rh, rw = sx.shape
    # reference pixel (grid cell) -> reference coordinate
    u, v = np.meshgrid((np.arange(rw) + 0.5) * Wr / rw, (np.arange(rh) + 0.5) * Hr / rh)
    A = np.c_[sx.ravel(), sy.ravel(), np.ones(sx.size)]
    cu = np.linalg.lstsq(A, u.ravel(), rcond=None)[0]
    cv = np.linalg.lstsq(A, v.ravel(), rcond=None)[0]
    ps = 25.4 / _png_ppi(ri.png) * ri.scale
    M = np.array([
        ps * cu, ps * cv,
    ])
    M[0, 2] += ri.x - Wr / 2 * ps
    M[1, 2] += ri.y - Hr / 2 * ps
    info = {"image": idx, "layer": ri.layer, "orientation": name, "difference": round(d, 2),
            "mm_per_px": round(ps * (Wr / W), 6)}
    return Transform(M), info


# --------------------------------------------------------------------------- writing

def _fmt(v):
    return f"{v:.4f}".rstrip("0").rstrip(".")


def tracks_to_text(prims, layer: str, group: str):
    """prims: list of ('line', (x0, y0), (x1, y1), w) or ('arc', p0, pm, p1, w) in mm."""
    items = []
    uu = []
    for pr in prims:
        u = str(uuid.uuid4())
        w = pr[-1]
        if pr[0] == "line":
            (a, b), (c, d) = pr[1], pr[2]
            if math.hypot(a - c, b - d) < 0.005:
                continue
            items.append(f"\t(segment\n\t\t(start {_fmt(a)} {_fmt(b)})\n\t\t(end {_fmt(c)} {_fmt(d)})\n"
                         f"\t\t(width {w:.2f})\n\t\t(layer \"{layer}\")\n\t\t(net \"\")\n\t\t(uuid \"{u}\")\n\t)\n")
        else:
            (a, b), (c, d), (e, f) = pr[1], pr[2], pr[3]
            items.append(f"\t(arc\n\t\t(start {_fmt(a)} {_fmt(b)})\n\t\t(mid {_fmt(c)} {_fmt(d)})\n"
                         f"\t\t(end {_fmt(e)} {_fmt(f)})\n\t\t(width {w:.2f})\n\t\t(layer \"{layer}\")\n"
                         f"\t\t(net \"\")\n\t\t(uuid \"{u}\")\n\t)\n")
        uu.append(u)
    grp = (f"\t(group \"{group}\"\n\t\t(uuid \"{uuid.uuid4()}\")\n"
           f"\t\t(members {' '.join(chr(34) + x + chr(34) for x in uu)})\n\t)\n")
    return "".join(items) + grp, len(uu)


def remove_group(text: str, group: str) -> tuple[str, int]:
    """Removes a group together with its members (e.g. tracks from an earlier run)."""
    blocks = _top_blocks(text)
    members = set()
    gblocks = []
    for kind, a, e in blocks:
        if kind == "group" and text[a:a + 200].startswith(f'(group "{group}"'):
            members |= set(re.findall(r'"([0-9a-f-]{36})"', text[text.find("(members", a):e]))
            gblocks.append((a, e))
    if not gblocks:
        return text, 0
    cut = list(gblocks)
    for kind, a, e in blocks:
        if kind in ("segment", "arc", "via", "gr_line", "gr_arc", "gr_poly"):
            m = re.search(r'\(uuid "([0-9a-f-]{36})"\)', text[a:e])
            if m and m.group(1) in members:
                cut.append((a, e))
    cut.sort()
    out = []
    last = 0
    for a, e in cut:
        # including the leading tab and the following newline
        out.append(text[last:a - 1])
        last = e + 1 if text[e:e + 1] == "\n" else e
    out.append(text[last:])
    return "".join(out), len(cut) - len(gblocks)


def insert_before_end(text: str, items: str) -> str:
    k = text.rstrip().rfind(")")
    return text[:k] + items + text[k:]
