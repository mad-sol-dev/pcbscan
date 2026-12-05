"""Copper detection in the scan, and solder pad detection."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectParams:
    threshold: float = 22.0         # feature value (brightness above background) that counts as copper
    green_weight: float = 1.5       # how strongly a green tint (substrate) is subtracted
    background_mm: float = 10.7     # window for the local background estimate
    inverted: bool = False          # copper darker than the substrate
    blue_threshold: float = 30.0    # exclude blue wires (0 = off)
    blue_min_mm2: float = 0.7       # minimum area of a blue region
    open_mm: float = 0.06           # remove noise
    close_mm: float = 0.19          # close small gaps
    hole_fill_mm2: float = 1.1      # fill holes in copper smaller than this
    min_area_mm2: float = 0.27      # drop copper islands smaller than this
    edge_margin_mm: float = 0.3     # distance to the board outline (Edge.Cuts)
    # solder pad search (in addition to the pads already in the board)
    pad_search: bool = True
    pad_match: float = 0.74         # correlation above which a pad is accepted
    pad_match_dark: float = 0.55    # lower threshold if the centre is dark (drill hole)


# German keys from projects created with version 0.1/0.2
DETECT_ALIASES = {
    "schwelle": "threshold", "gruen_gewicht": "green_weight", "hintergrund_mm": "background_mm",
    "invertiert": "inverted", "blau_schwelle": "blue_threshold", "blau_min_mm2": "blue_min_mm2",
    "oeffnen_mm": "open_mm", "schliessen_mm": "close_mm", "loecher_mm2": "hole_fill_mm2",
    "min_flaeche_mm2": "min_area_mm2", "rand_mm": "edge_margin_mm", "pad_suche": "pad_search",
    "pad_treffer": "pad_match", "pad_treffer_dunkel": "pad_match_dark",
}


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


class CopperDetector:
    """Holds the scan and intermediate results so the live preview stays fast."""

    def __init__(self, img_bgr: np.ndarray, mm_per_px: float):
        self.img = img_bgr
        self.H, self.W = img_bgr.shape[:2]
        self.s = mm_per_px
        self._bg = None
        self._bg_key = None

    def px(self, mm):
        return mm / self.s

    def px2(self, mm2):
        return mm2 / self.s ** 2

    def background(self, p: DetectParams) -> np.ndarray:
        key = (p.background_mm,)
        if self._bg is not None and self._bg_key == key:
            return self._bg
        f = 16
        small = cv2.resize(self.img, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
        gray = small.astype(np.float32).mean(2)
        k = min(_odd(self.px(p.background_mm) / f), 255)
        bg = cv2.medianBlur(np.clip(gray, 0, 255).astype(np.uint8), k)
        self._bg = cv2.resize(bg, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        self._bg_key = key
        return self._bg

    def feature(self, p: DetectParams, y0, y1, x0, x1) -> np.ndarray:
        im = self.img[y0:y1, x0:x1].astype(np.float32)
        B, G, R = im[..., 0], im[..., 1], im[..., 2]
        gray = (B + G + R) / 3
        bg = self.background(p)[y0:y1, x0:x1].astype(np.float32)
        d = gray - bg
        if p.inverted:
            d = -d
        return d - p.green_weight * np.clip(G - (R + B) / 2, 0, None)

    def mask(self, p: DetectParams, region=None, exclude=None, clip=None) -> np.ndarray:
        """Copper mask (uint8 0/1). region=(x0, y0, x1, y1) for a fast preview."""
        if region is None:
            region = (0, 0, self.W, self.H)
        rx0, ry0, rx1, ry1 = region
        pad = int(self.px(max(p.close_mm, 0.5)) * 3) + 8
        x0, y0 = max(0, rx0 - pad), max(0, ry0 - pad)
        x1, y1 = min(self.W, rx1 + pad), min(self.H, ry1 + pad)
        h, w = y1 - y0, x1 - x0
        m = np.zeros((h, w), np.uint8)
        blue = np.zeros((h, w), np.uint8) if p.blue_threshold > 0 else None
        band = 1024
        for b0 in range(0, h, band):
            b1 = min(h, b0 + band)
            f = self.feature(p, y0 + b0, y0 + b1, x0, x1)
            m[b0:b1] = f > p.threshold
            if blue is not None:
                im = self.img[y0 + b0:y0 + b1, x0:x1].astype(np.float32)
                Bc, Gc, Rc = im[..., 0], im[..., 1], im[..., 2]
                blue[b0:b1] = ((Bc - (Rc + Gc) / 2) > p.blue_threshold) & (im.mean(2) < 170)
        if blue is not None and blue.any():
            n, lab, st, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
            big = np.where(st[:, cv2.CC_STAT_AREA] >= self.px2(p.blue_min_mm2))[0]
            big = big[big > 0]
            if len(big):
                bw = np.isin(lab, big).astype(np.uint8)
                k = _odd(self.px(0.3))
                bw = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                m[bw > 0] = 0
        if exclude is not None:
            m[exclude[y0:y1, x0:x1] > 0] = 0
        if clip is not None:
            m &= clip[y0:y1, x0:x1]
        ko = _odd(self.px(p.open_mm))
        if ko > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
        kc = _odd(self.px(p.close_mm))
        if kc > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        if p.hole_fill_mm2 > 0:
            inv = (1 - m).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            small = np.where(st[:, cv2.CC_STAT_AREA] < self.px2(p.hole_fill_mm2))[0]
            small = small[small > 0]
            if len(small):
                m[np.isin(lab, small)] = 1
        if p.min_area_mm2 > 0:
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            small = np.where(st[:, cv2.CC_STAT_AREA] < self.px2(p.min_area_mm2))[0]
            small = small[small > 0]
            if len(small):
                m[np.isin(lab, small)] = 0
        if exclude is not None:
            m[exclude[y0:y1, x0:x1] > 0] = 0
        if clip is not None:
            m &= clip[y0:y1, x0:x1]
        return m[ry0 - y0:ry1 - y0, rx0 - x0:rx1 - x0]

    # ------------------------------------------------------------------ solder pads
    def detect_pads(self, p: DetectParams, known_px: np.ndarray, known_r_px: np.ndarray,
                    exclude=None, clip=None):
        """Additional solder pads by template matching. The template is the median of the
        pads already in the board. Returns an (n, 3) array: x, y, r in px."""
        if not p.pad_search or len(known_px) < 5:
            return np.zeros((0, 3))
        f = 2
        g = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        gs = cv2.resize(g, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA).astype(np.float32)
        r_med = float(np.median(known_r_px))
        sel = np.abs(known_r_px - r_med) < 0.25 * r_med
        h = int(round(r_med * 1.35 / f))
        patches = []
        for (x, y) in known_px[sel]:
            cx, cy = int(round(x / f)), int(round(y / f))
            if h <= cx < gs.shape[1] - h and h <= cy < gs.shape[0] - h:
                patches.append(gs[cy - h:cy + h, cx - h:cx + h])
        if len(patches) < 5:
            return np.zeros((0, 3))
        T = np.median(patches, 0).astype(np.float32)
        r = cv2.matchTemplate(gs, T, cv2.TM_CCOEFF_NORMED)
        win = _odd(2 * h * 0.9)
        dmax = cv2.dilate(r, np.ones((win, win), np.uint8))
        ys, xs = np.where((r == dmax) & (r > p.pad_match_dark))
        sc = r[ys, xs]
        cx = (xs + h) * f
        cy = (ys + h) * f
        # check for a dark centre (drill hole) on the less certain matches
        keep = []
        yy, xx = np.mgrid[-h:h, -h:h]
        rr = np.hypot(xx, yy)
        inner = rr <= h * 0.25
        ring = (rr >= h * 0.45) & (rr <= h * 0.75)
        for i in np.argsort(-sc):
            ok = sc[i] >= p.pad_match
            if not ok:
                pt = gs[ys[i]:ys[i] + 2 * h, xs[i]:xs[i] + 2 * h]
                if pt.shape == (2 * h, 2 * h):
                    dark = np.percentile(pt[inner], 20) - pt[ring].mean()
                    ok = dark < -25
            if ok:
                keep.append(i)
        cand = np.c_[cx[keep], cy[keep]] if keep else np.zeros((0, 2))
        out = []
        known = known_px if len(known_px) else np.zeros((0, 2))
        for x, y in cand:
            if len(known) and np.min(np.hypot(known[:, 0] - x, known[:, 1] - y)) < r_med * 1.3:
                continue
            if out and min(np.hypot(ox - x, oy - y) for ox, oy, _ in out) < r_med * 2.2:
                continue
            xi, yi = int(x), int(y)
            if not (0 <= xi < self.W and 0 <= yi < self.H):
                continue
            if exclude is not None and exclude[yi, xi]:
                continue
            if clip is not None and not clip[yi, xi]:
                continue
            out.append((x, y, r_med))
        return np.array(out) if out else np.zeros((0, 3))
