import math

from gcode_toolpath_check.gcode import parse_gcode

GCODE = """; header
M83
T0
G1 Z5 F600
;LAYER_CHANGE
;Z:0.2
;HEIGHT:0.2
;TYPE:Outer wall
;WIDTH:0.42
G1 X0 Y0
G1 X10 Y0 E0.5
G1 X10 Y10 E0.5 ; comment
;TYPE:Gap infill
;WIDTH:0.2
G1 X12 Y10 E0.05
T1
;TYPE:Solid infill
;WIDTH:0.45
G0 X0 Y0
G2 X10 Y0 I5 J0 E1.0
;LAYER_CHANGE
;Z:0.4
;HEIGHT:0.2
M600
T0
;TYPE:Ironing
;WIDTH:0.1
G1 X0 Y5 E0.01
G1 Z0.6
G1 X3 Y5
"""


def test_parse_basic(tmp_path):
    p = tmp_path / "a.gcode"
    p.write_text(GCODE)
    d = parse_gcode(str(p), exclude_types=["Ironing"])
    assert d.layers == [0.2]                       # layer 0.4 only has excluded ironing
    assert d.tool_changes == 2                     # T0->T1, T1->T0 while printing
    assert len(d.pauses) == 1
    assert d.arcs == 1
    assert math.isclose(d.max_z, 0.6)
    t0 = d.paths[(0.2, 0)]
    assert [s.type for s in t0] == ["Outer wall", "Outer wall", "Gap infill"]
    assert math.isclose(sum(s.length for s in t0), 22.0)
    assert math.isclose(t0[2].width, 0.2)
    arc = d.paths[(0.2, 1)]
    assert math.isclose(sum(s.length for s in arc), math.pi * 5, rel_tol=0.01)   # half circle, r = 5
    assert "Ironing" in d.excluded_length
    assert math.isclose(d.layer_mid(0.2), 0.1)


def test_absolute_extrusion(tmp_path):
    p = tmp_path / "b.gcode"
    p.write_text("M82\n;Z:0.2\nG92 E0\nG1 X0 Y0 E0\nG1 X5 Y0 E1\nG1 X5 Y5 E1\nG1 X0 Y5 E2\n")
    d = parse_gcode(str(p))
    segs = d.paths[(0.2, 0)]
    assert len(segs) == 2                          # the move with unchanged E is travel
