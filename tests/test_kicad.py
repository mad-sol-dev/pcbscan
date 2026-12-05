import json

from pcbscan.kicad import insert_before_end, parse_board, remove_group, tracks_to_text
from pcbscan.nets import assign_nets
from pcbscan.project import Project

BOARD = """(kicad_pcb
\t(version 20260206)
\t(generator "pcbnew")
\t(gr_rect
\t\t(start 0 0)
\t\t(end 50 30)
\t\t(stroke
\t\t\t(width 0.05)
\t\t\t(type default)
\t\t)
\t\t(fill no)
\t\t(layer "Edge.Cuts")
\t\t(uuid "00000000-0000-0000-0000-000000000001")
\t)
\t(footprint "Test:R"
\t\t(layer "F.Cu")
\t\t(uuid "00000000-0000-0000-0000-000000000002")
\t\t(at 10 10)
\t\t(property "Reference" "R1"
\t\t\t(at 0 0 0)
\t\t)
\t\t(pad "1" thru_hole circle
\t\t\t(at 0 0)
\t\t\t(size 1.6 1.6)
\t\t\t(drill 0.8)
\t\t\t(layers "*.Cu" "*.Mask")
\t\t\t(uuid "00000000-0000-0000-0000-000000000003")
\t\t)
\t\t(pad "2" thru_hole circle
\t\t\t(at 10 0)
\t\t\t(size 1.6 1.6)
\t\t\t(drill 0.8)
\t\t\t(layers "*.Cu" "*.Mask")
\t\t\t(uuid "00000000-0000-0000-0000-000000000004")
\t\t)
\t)
\t(footprint "Test:R"
\t\t(layer "F.Cu")
\t\t(uuid "00000000-0000-0000-0000-000000000005")
\t\t(at 10 20 90)
\t\t(property "Reference" "R2"
\t\t\t(at 0 0 0)
\t\t)
\t\t(pad "1" thru_hole circle
\t\t\t(at 0 0)
\t\t\t(size 1.6 1.6)
\t\t\t(drill 0.8)
\t\t\t(layers "*.Cu" "*.Mask")
\t\t\t(uuid "00000000-0000-0000-0000-000000000006")
\t\t)
\t)
)
"""


def test_parse_pads_and_edge():
    b = parse_board(BOARD)
    assert [(p.ref, p.pin) for p in b.pads] == [("R1", "1"), ("R1", "2"), ("R2", "1")]
    assert abs(b.pads[1].x - 20) < 1e-9 and abs(b.pads[1].y - 10) < 1e-9
    assert b.edge_bbox == (0, 0, 50, 30)


def test_tracks_nets_and_group_roundtrip():
    prims = [("line", (10, 10), (10, 20), 0.4),
             ("arc", (20, 10), (22, 12), (24, 10), 0.3)]
    items, n = tracks_to_text(prims, "B.Cu", "pcbscan B.Cu")
    assert n == 2
    text = insert_before_end(BOARD, items)
    text, st = assign_nets(text)
    assert st["nets"] == 2
    assert text.count('(net "Net-(R1-Pad1)")') == 3      # two pads + one track
    assert text.count('(net "Net-(R1-Pad2)")') == 2      # pad + arc
    cleaned, removed = remove_group(text, "pcbscan B.Cu")
    assert removed == 2
    assert "(segment" not in cleaned and "(arc" not in cleaned and "(group" not in cleaned


def test_german_project_keys_still_load(tmp_path):
    f = tmp_path / "old.json"
    f.write_text(json.dumps({
        "scan": "s.png", "board": "b.kicad_pcb", "lage": "F.Cu",
        "erkennung": {"schwelle": 30.0, "rand_mm": 1.0},
        "tracks": {"toleranz_mm": 0.08, "breiten": [0.3, 0.5]},
        "masken": {"ausschluss": "x.png", "anschluss": "y.png"}, "netze": False}))
    p = Project(str(f))
    assert p.layer == "F.Cu" and p.nets is False
    assert p.detect.threshold == 30.0 and p.detect.edge_margin_mm == 1.0
    assert p.tracks.tolerance_mm == 0.08 and p.tracks.widths == [0.3, 0.5]
    assert p.masks == {"exclude": "x.png", "connect": "y.png"}
