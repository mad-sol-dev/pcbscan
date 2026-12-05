"""Project file (JSON) and session: scan + board + masks + parameters."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, fields

import cv2
import numpy as np

from .detect import DETECT_ALIASES, CopperDetector, DetectParams
from .kicad import (Transform, insert_before_end, load_board, remove_group,
                    tracks_to_text, transform_from_reference)
from .nets import assign_nets
from .tracks import TRACK_ALIASES, TrackParams, extract_tracks, render_tracks

# German keys from projects created with version 0.1/0.2
PROJECT_ALIASES = {"lage": "layer", "transformation": "transform", "erkennung": "detect",
                   "masken": "masks", "ausgabe": "output", "netze": "nets", "gruppe": "group"}
MASK_ALIASES = {"ausschluss": "exclude", "anschluss": "connect"}


def _from_dict(cls, d, aliases):
    names = {f.name for f in fields(cls)}
    d = {aliases.get(k, k): v for k, v in (d or {}).items()}
    return cls(**{k: v for k, v in d.items() if k in names})


class Project:
    def __init__(self, path: str | None = None):
        self.path = path
        self.scan = ""
        self.board = ""
        self.layer = "B.Cu"
        self.transform = None
        self.detect = DetectParams()
        self.tracks = TrackParams()
        self.masks = {}
        self.output = ""
        self.nets = True
        self.group = ""
        if path:
            self.load(path)

    # paths are relative to the project file
    def abspath(self, p):
        if not p:
            return p
        if os.path.isabs(p) or not self.path:
            return p
        return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(self.path)), p))

    def relpath(self, p):
        if not p or not self.path:
            return p
        return os.path.relpath(os.path.abspath(p), os.path.dirname(os.path.abspath(self.path)))

    def load(self, path):
        self.path = path
        raw = json.load(open(path, encoding="utf-8"))
        d = {PROJECT_ALIASES.get(k, k): v for k, v in raw.items()}
        self.scan = d.get("scan", "")
        self.board = d.get("board", "")
        self.layer = d.get("layer", "B.Cu")
        self.transform = d.get("transform")
        self.detect = _from_dict(DetectParams, d.get("detect"), DETECT_ALIASES)
        self.tracks = _from_dict(TrackParams, d.get("tracks"), TRACK_ALIASES)
        self.masks = {MASK_ALIASES.get(k, k): v for k, v in (d.get("masks") or {}).items()}
        self.output = d.get("output", "")
        self.nets = d.get("nets", True)
        self.group = d.get("group", "")

    def save(self, path=None):
        if path:
            self.path = path
        d = dict(scan=self.scan, board=self.board, layer=self.layer, transform=self.transform,
                 detect=asdict(self.detect), tracks=asdict(self.tracks), masks=self.masks,
                 output=self.output, nets=self.nets, group=self.group)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=2, ensure_ascii=False)

    @property
    def group_name(self):
        return self.group or f"pcbscan {self.layer}"

    def default_output(self):
        if self.output:
            return self.abspath(self.output)
        base, ext = os.path.splitext(self.abspath(self.board))
        return f"{base}_pcbscan{ext}"

    def mask_path(self, kind):
        if kind in self.masks:
            return self.abspath(self.masks[kind])
        stem = os.path.splitext(os.path.basename(self.path or "project"))[0]
        return self.abspath(f"{stem}_{kind}.png")


class Session:
    """Everything kept in memory for preview, computation and export."""

    def __init__(self, project: Project, log=print):
        self.p = project
        self.log = log
        t = time.time()
        self.img = cv2.imread(project.abspath(project.scan), cv2.IMREAD_COLOR)
        if self.img is None:
            raise FileNotFoundError(project.abspath(project.scan))
        self.H, self.W = self.img.shape[:2]
        self.board = load_board(project.abspath(project.board)) if project.board else None
        self.transform_info = {}
        if project.transform:
            self.T = Transform(project.transform)
            self.transform_info = {"source": "project file"}
        elif self.board is not None and self.board.images:
            small = cv2.resize(cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY), (512, 512),
                               interpolation=cv2.INTER_AREA)
            self.T, self.transform_info = transform_from_reference(self.board, small, self.img.shape)
            if self.T is None:
                raise RuntimeError("No transform: " + self.transform_info.get("reason", ""))
            self.transform_info["source"] = "reference image in board"
        else:
            raise RuntimeError("Board has no reference image: put the transform into the project file")
        self.s = self.T.mm_per_px
        self.det = CopperDetector(self.img, self.s)
        self.exclude = self._load_mask("exclude")
        self.connect = self._load_mask("connect")
        self.clip = self._edge_clip()
        self.copper = None
        self.pads = np.zeros((0, 3))
        self.n_board_pads = 0
        self.result = None
        self.quality = {}
        self.missing = None
        self.overshoot = None
        self.log(f"Loaded in {time.time() - t:.1f} s, {self.W}x{self.H} px, "
                 f"{self.s * 1000:.2f} µm/px, {self.transform_info}")

    # ------------------------------------------------------------- masks
    def _load_mask(self, kind):
        path = self.p.mask_path(kind)
        if os.path.exists(path):
            m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape == (self.H, self.W):
                return (m > 127).astype(np.uint8)
        return np.zeros((self.H, self.W), np.uint8)

    def save_masks(self):
        for kind, m in (("exclude", self.exclude), ("connect", self.connect)):
            path = self.p.mask_path(kind)
            cv2.imwrite(path, m * 255)
            self.p.masks[kind] = self.p.relpath(path)

    def _edge_clip(self):
        clip = np.ones((self.H, self.W), np.uint8)
        if self.board is None or self.board.edge_bbox is None:
            return clip
        x0, y0, x1, y1 = self.board.edge_bbox
        r = self.p.detect.edge_margin_mm
        corners = np.array([(x0 + r, y0 + r), (x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r)])
        px, py = self.T.to_px(corners[:, 0], corners[:, 1])
        clip[:] = 0
        cv2.fillPoly(clip, [np.round(np.c_[px, py]).astype(np.int32)], 1)
        return clip

    # ------------------------------------------------------------- steps
    def preview(self, region):
        return self.det.mask(self.p.detect, region=region, exclude=self.exclude, clip=self.clip)

    def board_pads_px(self):
        if self.board is None:
            return np.zeros((0, 3))
        ps = self.board.pads_on(self.p.layer)
        pts = [(p.x, p.y, p.r) for p in ps] + [(v.x, v.y, v.r) for v in self.board.vias]
        if not pts:
            return np.zeros((0, 3))
        a = np.array(pts)
        x, y = self.T.to_px(a[:, 0], a[:, 1])
        out = np.c_[x, y, a[:, 2] / self.s]
        ok = (out[:, 0] >= 0) & (out[:, 0] < self.W) & (out[:, 1] >= 0) & (out[:, 1] < self.H)
        return out[ok]

    def run(self, progress=None):
        say = progress or self.log
        t0 = time.time()
        self.clip = self._edge_clip()
        say("copper mask")
        self.copper = self.det.mask(self.p.detect, exclude=self.exclude, clip=self.clip)
        bp = self.board_pads_px()
        self.n_board_pads = len(bp)
        say("solder pads")
        extra = self.det.detect_pads(self.p.detect, bp[:, :2], bp[:, 2], self.exclude, self.clip)
        self.pads = np.vstack([bp, extra]) if len(extra) else bp
        self.result = extract_tracks(self.copper, self.pads, self.connect, self.s, self.p.tracks, say)
        say("assessment")
        self.quality = self._quality()
        self.quality["time_s"] = round(time.time() - t0, 1)
        say("done")
        return self.result

    def _quality(self):
        r = self.result
        H, W = self.H, self.W
        zones = np.zeros((H, W), np.uint8)
        for x, y, rr in self.pads:
            cv2.circle(zones, (int(x), int(y)), int(rr + self.p.tracks.pad_clearance_mm / self.s + 3), 1, -1)
        zones |= self.connect
        cu = self.copper & (1 - zones)
        rend = render_tracks(r.prims, (H, W), self.s)
        rend_d = cv2.dilate(rend, np.ones((5, 5), np.uint8)) > 0
        miss = (cu > 0) & ~rend_d
        miss = cv2.morphologyEx(miss.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        over = (rend > 0) & ~(cv2.dilate(self.copper, np.ones((7, 7), np.uint8)) > 0) & (zones == 0)
        self.missing = miss
        self.overshoot = over.astype(np.uint8)
        cu_n = int(cu.sum())
        q = dict(r.stats)
        q["copper_covered_pct"] = round(float(100 * (1 - miss.sum() / max(cu_n, 1))), 1)
        q["copper_uncovered_mm2"] = round(float(miss.sum()) * self.s ** 2, 1)
        q["track_outside_copper_mm2"] = round(float(over.sum()) * self.s ** 2, 1)
        nb = self.n_board_pads
        q["board_pads_connected"] = f"{int(r.pad_used[:nb].sum())} / {nb}"
        q["detected_pads_connected"] = f"{int(r.pad_used[nb:].sum())} / {len(self.pads) - nb}"
        # nets from the chains
        par = {}

        def f(x):
            while par.setdefault(x, x) != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        for a, b, _, _ in r.chains:
            par[f(a)] = f(b)
        comp = {}
        for a, b, _, _ in r.chains:
            for n in (a, b):
                root = f(n)
                comp.setdefault(root, set())
                if isinstance(n, tuple) and n[0] == "p" and n[1] < nb:
                    comp[root].add(n)
        sizes = [len(v) for v in comp.values()]
        q["nets"] = sum(1 for v in sizes if v >= 1)
        q["nets_single_pad"] = sum(1 for v in sizes if v == 1)
        q["pieces_without_pad"] = sum(1 for v in sizes if v == 0)
        return q

    # ------------------------------------------------------------- export
    def export(self, out_path=None, with_nets=None):
        if self.result is None:
            raise RuntimeError("Run the computation first")
        out_path = out_path or self.p.default_output()
        with_nets = self.p.nets if with_nets is None else with_nets
        text = self.board.text
        text, removed = remove_group(text, self.p.group_name)
        prims_mm = []
        for pr in self.result.prims:
            pts = [tuple(float(v) for v in self.T.to_mm(*pt)) for pt in pr[1:-1]]
            prims_mm.append((pr[0], *pts, pr[-1]))
        items, n = tracks_to_text(prims_mm, self.p.layer, self.p.group_name)
        text = insert_before_end(text, items)
        st = {}
        if with_nets:
            text, st = assign_nets(text)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return dict(file=out_path, elements=n, removed_from_earlier_run=removed, **st)
