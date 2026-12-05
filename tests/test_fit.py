import numpy as np

from pcbscan.tracks import _resample, circle3, fit_polyline, fit_tangent


def corner_path():
    """Straight 200 px, 90 degree bend with r = 60 px, straight 200 px."""
    pts = [(x, 0.0) for x in np.arange(0, 200, 2.0)]
    pts += [(200 + 60 * np.sin(a), 60 - 60 * np.cos(a)) for a in np.linspace(0, np.pi / 2, 60)]
    pts += [(260.0, y) for y in np.arange(60, 260, 2.0)]
    return _resample(np.array(pts, float), 2.0)


def direction(prim, at_end):
    if prim[0] == "line":
        d = prim[2] - prim[1]
        return d / np.hypot(*d)
    c, _ = circle3(prim[1], prim[2], prim[3])
    p = prim[3] if at_end else prim[1]
    r = p - c
    t = np.array([-r[1], r[0]]) / np.hypot(*r)
    ref = prim[3] - prim[2] if at_end else prim[2] - prim[1]
    return t if t @ ref > 0 else -t


def test_corner_becomes_line_arc_line():
    out = fit_tangent(corner_path(), 2.6)
    assert [o[0] for o in out] == ["line", "arc", "line"]
    c, r = circle3(*out[1][1:4])
    assert abs(r - 60) < 3


def test_tangential_has_no_kinks():
    out = fit_tangent(corner_path(), 2.6)
    for a, b in zip(out[:-1], out[1:]):
        assert np.allclose(a[-1], b[1])
        assert direction(a, True) @ direction(b, False) > np.cos(np.radians(1.0))


def test_end_points_are_kept():
    P = corner_path()
    for out in (fit_tangent(P, 2.6), fit_polyline(P, 2.6)):
        assert np.allclose(out[0][1], P[0])
        assert np.allclose(out[-1][-1], P[-1])
