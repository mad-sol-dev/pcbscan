"""Build nets from tracks, vias and pads and write them into the board (KiCad 10: nets by name)."""
from __future__ import annotations

import math
import re
from collections import defaultdict

from .kicad import _top_blocks, _xy, parse_board


def assign_nets(text: str, layers=("F.Cu", "B.Cu"), only_layer: str | None = None,
                overwrite: bool = True):
    """Connects track end points with each other and with the pads/vias whose copper they touch.
    Returns (new text, statistics). Pads without a track keep their net."""
    b = parse_board(text, with_images=False)
    s = b.text
    tracks = []
    for kind, a, e in _top_blocks(s):
        if kind not in ("segment", "arc"):
            continue
        t = s[a:e]
        ly = re.search(r'\(layer "([^"]+)"\)', t)
        if not ly or ly.group(1) not in layers:
            continue
        if only_layer and ly.group(1) != only_layer:
            continue
        st, en = _xy(t, "start"), _xy(t, "end")
        tracks.append((ly.group(1), (st[0], st[1]), (en[0], en[1]), a, e))
    pads = [p for p in b.pads]
    par = {}

    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def u(x, y):
        par[f(x)] = f(y)

    grid = defaultdict(list)
    holes = [("P", i, p.x, p.y, p.r, p.thru, p.layers) for i, p in enumerate(pads)] + \
            [("V", i, v.x, v.y, v.r, True, "") for i, v in enumerate(b.vias)]
    for h in holes:
        grid[(int(h[2] // 3), int(h[3] // 3))].append(h)
    for ti, (ly, p0, p1, _, _) in enumerate(tracks):
        for p in (p0, p1):
            u(("T", ti), ("K", ly, round(p[0], 2), round(p[1], 2)))
            gx, gy = int(p[0] // 3), int(p[1] // 3)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for h in grid[(gx + dx, gy + dy)]:
                        if not (h[5] or ly in h[6] or "*.Cu" in h[6]):
                            continue
                        if math.hypot(p[0] - h[2], p[1] - h[3]) <= h[4] + 0.02:
                            u(("T", ti), (h[0], h[1]))
    for vi, v in enumerate(b.vias):
        for h in grid[(int(v.x // 3), int(v.y // 3))]:
            if h[0] == "P" and math.hypot(v.x - h[2], v.y - h[3]) < 0.1:
                u(("V", vi), ("P", h[1]))
    comp = defaultdict(list)
    for i in range(len(pads)):
        comp[f(("P", i))].append(("P", i))
    for i in range(len(b.vias)):
        comp[f(("V", i))].append(("V", i))
    for i in range(len(tracks)):
        comp[f(("T", i))].append(("T", i))

    def sortkey(i):
        p = pads[i]
        m = re.match(r"([A-Za-z]*)(\d*)", p.ref)
        pin = int(p.pin) if p.pin.isdigit() else 0
        return (m.group(1), int(m.group(2) or 0), pin, p.pin)

    name = {}
    st = dict(nets=0, nets_single_pad=0, nets_without_pad=0, pads_with_net=0)
    nfree = 0
    for r, items in comp.items():
        P = [i for k, i in items if k == "P"]
        T = [i for k, i in items if k == "T"]
        if not T:
            continue
        if P:
            i = min(P, key=sortkey)
            nm = f"Net-({pads[i].ref}-Pad{pads[i].pin})"
            st["pads_with_net"] += len(P)
            if len(P) == 1:
                st["nets_single_pad"] += 1
        else:
            nfree += 1
            nm = f"Scan-open-{nfree:03d}"
            st["nets_without_pad"] += 1
        name[r] = nm
        st["nets"] += 1
    edits = []

    def setnet(a, e, nm):
        t = s[a:e]
        m = re.search(r'\(net "[^"]*"\)', t)
        if m:
            if overwrite or m.group(0) == '(net "")':
                edits.append((a + m.start(), m.end() - m.start(), f'(net "{nm}")'))
        else:
            k = t.rfind("(uuid")
            ind = t[:k].rsplit("\n", 1)[1]
            edits.append((a + k, 0, f'(net "{nm}")\n{ind}'))

    for i, p in enumerate(pads):
        r = f(("P", i))
        if r in name:
            setnet(p.start, p.end, name[r])
    for i, v in enumerate(b.vias):
        r = f(("V", i))
        if r in name:
            setnet(v.start, v.end, name[r])
    for i, t in enumerate(tracks):
        r = f(("T", i))
        if r in name:
            setnet(t[3], t[4], name[r])
    edits.sort()
    out = []
    last = 0
    for pos, ln, txt in edits:
        out.append(s[last:pos])
        out.append(txt)
        last = pos + ln
    out.append(s[last:])
    return "".join(out), st
