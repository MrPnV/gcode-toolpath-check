"""Minimal G-code reader for multi-material slicer output.

Understands the comment conventions of OrcaSlicer / PrusaSlicer (``;Z:``, ``;HEIGHT:``,
``;WIDTH:``, ``;TYPE:``) and Bambu Studio (``; Z_HEIGHT:``, ``; LAYER_HEIGHT:``,
``; LINE_WIDTH:``, ``; FEATURE:``), tool changes ``T0..Tn``, relative (M83) and absolute
(M82) extrusion, and G2/G3 arcs given with I/J.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

_RE_Z = re.compile(r"^;\s*(?:Z|Z_HEIGHT):\s*(-?[\d.]+)")
_RE_H = re.compile(r"^;\s*(?:HEIGHT|LAYER_HEIGHT):\s*(-?[\d.]+)")
_RE_W = re.compile(r"^;\s*(?:WIDTH|LINE_WIDTH):\s*(-?[\d.]+)")
_RE_T = re.compile(r"^;\s*(?:TYPE|FEATURE):\s*(.+?)\s*$")
_RE_TOOL = re.compile(r"^T(\d+)$")
_RE_MOVE = re.compile(r"^G0?([0-3])(?![0-9])")
_RE_WORD = re.compile(r"([XYZEFIJR])\s*(-?\d*\.?\d+)")
PAUSE_CMDS = ("M600", "M601", "PAUSE", "M0 ", "M1 ", "M400 U1")


@dataclass
class Segment:
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    type: str

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)


@dataclass
class GcodeData:
    # (layer z, tool index 0-based) -> list of extrusion segments
    paths: dict = field(default_factory=lambda: defaultdict(list))
    layer_height: dict = field(default_factory=dict)   # layer z -> layer height (from comments, if any)
    tool_changes: int = 0
    pauses: list = field(default_factory=list)          # line numbers
    arcs: int = 0
    max_z: float = 0.0
    types: set = field(default_factory=set)
    excluded_length: dict = field(default_factory=lambda: defaultdict(float))

    @property
    def layers(self) -> list:
        return sorted({z for z, _ in self.paths})

    def layer_mid(self, z: float) -> float:
        """Height in the middle of a layer, used to pick the matching design mask."""
        h = self.layer_height.get(z)
        if not h:
            zs = self.layers
            i = zs.index(z)
            h = z - zs[i - 1] if i > 0 else z
        return z - h / 2


def _arc_points(x0, y0, x1, y1, i, j, clockwise, step=0.2):
    cx, cy = x0 + i, y0 + j
    r = math.hypot(i, j)
    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    if clockwise:
        if a1 >= a0:
            a1 -= 2 * math.pi
    else:
        if a1 <= a0:
            a1 += 2 * math.pi
    n = max(2, int(abs(a1 - a0) * r / step) + 1)
    pts = [(cx + r * math.cos(a0 + (a1 - a0) * k / n), cy + r * math.sin(a0 + (a1 - a0) * k / n)) for k in range(1, n)]
    return pts + [(x1, y1)]


def parse_gcode(path: str, exclude_types=()) -> GcodeData:
    exclude = {t.strip().lower() for t in exclude_types if t.strip()}
    d = GcodeData()
    x = y = 0.0
    z_layer = 0.0
    tool = None
    width = 0.4
    typ = "?"
    relative_e = True
    e_abs = 0.0
    printing = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for nr, line in enumerate(fh, 1):
            if line.startswith(";"):
                m = _RE_Z.match(line)
                if m:
                    z_layer = round(float(m.group(1)), 4)
                    printing = True
                    continue
                m = _RE_H.match(line)
                if m:
                    if printing:
                        d.layer_height[z_layer] = float(m.group(1))
                    continue
                m = _RE_W.match(line)
                if m:
                    width = float(m.group(1))
                    continue
                m = _RE_T.match(line)
                if m:
                    typ = m.group(1)
                    continue
                continue
            s = line.split(";", 1)[0].strip()
            if not s:
                continue
            m = _RE_TOOL.match(s)
            if m:
                t = int(m.group(1))
                if printing and tool is not None and t != tool:
                    d.tool_changes += 1
                tool = t
                continue
            if printing and (s + " ").startswith(PAUSE_CMDS):
                d.pauses.append(nr)
            if s.startswith("M82"):
                relative_e = False
                continue
            if s.startswith("M83"):
                relative_e = True
                continue
            if s.startswith("G92"):
                w = dict((k, float(v)) for k, v in _RE_WORD.findall(s))
                if "E" in w:
                    e_abs = w["E"]
                continue
            m = _RE_MOVE.match(s)
            if not m:
                continue
            g = int(m.group(1))
            w = dict((k, float(v)) for k, v in _RE_WORD.findall(s[len(m.group(0)):]))
            nx, ny = w.get("X", x), w.get("Y", y)
            if "Z" in w and printing:
                d.max_z = max(d.max_z, w["Z"])
            if g in (2, 3) and printing:
                d.arcs += 1
            de = 0.0
            if "E" in w:
                if relative_e:
                    de = w["E"]
                else:
                    de = w["E"] - e_abs
                    e_abs = w["E"]
            moved = ("X" in w or "Y" in w) and (nx != x or ny != y)
            if printing and de > 0 and moved and g != 0:
                t = 0 if tool is None else tool
                if g in (2, 3) and ("I" in w or "J" in w):
                    pts = _arc_points(x, y, nx, ny, w.get("I", 0.0), w.get("J", 0.0), g == 2)
                else:
                    pts = [(nx, ny)]
                px_, py_ = x, y
                for qx, qy in pts:
                    seg = Segment(px_, py_, qx, qy, width, typ)
                    if typ.lower() in exclude:
                        d.excluded_length[typ] += seg.length
                    else:
                        d.paths[(z_layer, t)].append(seg)
                        d.types.add(typ)
                    px_, py_ = qx, qy
            x, y = nx, ny
    d.paths = dict(d.paths)
    return d
