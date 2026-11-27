"""Compare the toolpaths of a multi-colour G-code with per-colour design masks."""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .design import Design
from .gcode import GcodeData, parse_gcode

DEFAULT_COLORS = {1: (150, 30, 40), 2: (235, 90, 60), 3: (235, 235, 235), 4: (25, 25, 25),
                  5: (40, 160, 70), 6: (120, 60, 170), 7: (240, 200, 40), 8: (120, 80, 40)}
BACKGROUND = (70, 110, 170)
MISSING = (255, 0, 255)
OVERFLOW = (0, 230, 230)
HOLE = (255, 200, 0)
NOT_FOR_ALIGNMENT = ("skirt", "brim", "prime", "wipe", "purge")


@dataclass
class CheckOptions:
    pixel: float = 0.1                 # mm per design pixel
    raster: int = 2                    # sub-pixels per design pixel for the path raster
    offset: tuple | None = None        # G-code XY of design pixel (0, 0); None = auto alignment
    exclude_types: tuple = ()          # path types left out completely (e.g. Ironing)
    tolerance: float = 0.1             # mm, paths this close to their own colour are not overflow
    thin: float = 0.30                 # mm, extrusion widths below this are "very thin"
    dropped_coverage: float = 0.5      # islands with less own coverage are "dropped details"
    noise: int = 3                     # opening size (sub-pixels) that removes edge noise
    outside_tolerance: float = 0.3     # mm around the part before a path counts as outside
    edge_band: float = 0.2             # mm of the outer outline ignored on the first layer (elephant foot)
    names: dict = field(default_factory=dict)
    colors: dict = field(default_factory=dict)
    images: bool = True

    def name(self, tool):
        return self.names.get(tool, f"tool {tool} (T{tool - 1})")

    def color(self, tool):
        return self.colors.get(tool, DEFAULT_COLORS.get(tool, (200, 200, 200)))


@dataclass
class CheckResult:
    gcode: str
    offset: tuple
    offset_source: str
    layers: list
    rows: list                 # per layer and tool
    holes: list                # per layer
    dropped: list              # dropped detail islands (with pixel indices, see repair)
    thin_by_type: dict         # (z, tool, type) -> mm
    thin_segments: list        # (z, tool, Segment)
    outside: dict              # type -> (segments, mm)
    warnings: list
    stats: dict
    images: dict = field(default_factory=dict)
    layer_mid: dict = field(default_factory=dict)   # layer z -> height in the middle of the layer

    def summary(self):
        return {
            "dropped_count": len(self.dropped),
            "dropped_area_mm2": round(sum(d["area_mm2"] for d in self.dropped), 4),
            "thin_length_mm": round(sum(self.thin_by_type.values()), 3),
            "holes_mm2": round(sum(h["area_mm2"] for h in self.holes), 4),
            "missing_mm2": round(sum(r["missing_mm2"] for r in self.rows), 4),
            "overflow_mm2": round(sum(r["overflow_mm2"] for r in self.rows), 4),
            "outside_mm": round(sum(v[1] for v in self.outside.values()), 3),
        }

    def to_json(self):
        return {
            "gcode": os.path.basename(self.gcode), "offset": list(self.offset), "offset_source": self.offset_source,
            "stats": self.stats, "summary": self.summary(), "rows": self.rows, "holes": self.holes,
            "dropped": [{k: v for k, v in d.items() if k != "pixels"} for d in self.dropped],
            "thin": [{"z": z, "tool": t, "type": ty, "length_mm": round(l, 3)} for (z, t, ty), l in sorted(self.thin_by_type.items())],
            "outside": {k: {"segments": v[0], "length_mm": round(v[1], 3)} for k, v in self.outside.items()},
            "warnings": self.warnings,
        }


# --- helpers -----------------------------------------------------------------------------------

def _up(mask, f):
    return np.repeat(np.repeat(mask, f, 0), f, 1)


def _open(mask, n):
    if n <= 1:
        return mask
    return ndi.binary_opening(mask, structure=np.ones((n, n), bool))


def _grow(mask, r):
    if r <= 0:
        return mask
    return ndi.maximum_filter(mask, size=2 * r + 1)


def _shrink(mask, r):
    if r <= 0:
        return mask
    return ndi.minimum_filter(mask, size=2 * r + 1, mode="constant", cval=0)


def auto_offset(data: GcodeData, design: Design, pixel: float):
    """Centre of the first-layer paths = centre of the design footprint."""
    z1 = data.layers[0]
    xs, ys = [], []
    for (z, _), segs in data.paths.items():
        if z != z1:
            continue
        for s in segs:
            if any(k in s.type.lower() for k in NOT_FOR_ALIGNMENT):
                continue
            xs += [s.x0, s.x1]
            ys += [s.y0, s.y1]
    if not xs:
        raise ValueError("no first-layer paths for auto alignment")
    rows = np.flatnonzero(design.footprint.any(1))
    cols = np.flatnonzero(design.footprint.any(0))
    cx = (cols[0] + cols[-1] + 1) / 2 * pixel
    cy = (rows[0] + rows[-1] + 1) / 2 * pixel
    return ((min(xs) + max(xs)) / 2 - cx, (min(ys) + max(ys)) / 2 - cy)


def rasterize(segs, shape_hi, offset, pixel, f):
    """Draw segments (with their extrusion width and round ends) on a sub-pixel raster."""
    h, w = shape_hi
    im = Image.new("1", (w, h))
    d = ImageDraw.Draw(im)
    k = f / pixel
    ox, oy = offset
    for s in segs:
        a = ((s.x0 - ox) * k, (s.y0 - oy) * k)
        b = ((s.x1 - ox) * k, (s.y1 - oy) * k)
        r = s.width * k / 2
        d.line([a, b], fill=1, width=max(1, round(s.width * k)))
        for p in (a, b):
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=1)
    return np.array(im, dtype=bool)


def _sample_outside(segs, part_grown, offset, pixel):
    """Length of segments outside the (grown) part, per type."""
    out = defaultdict(lambda: [0, 0.0])
    h, w = part_grown.shape
    ox, oy = offset
    step = pixel / 2
    for s in segs:
        n = max(2, int(math.ceil(s.length / step)) + 1)
        t = np.linspace(0, 1, n)
        px = np.floor((s.x0 + (s.x1 - s.x0) * t - ox) / pixel).astype(int)
        py = np.floor((s.y0 + (s.y1 - s.y0) * t - oy) / pixel).astype(int)
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        ok = np.zeros(n, bool)
        ok[inside] = part_grown[py[inside], px[inside]]
        if not ok.all():
            out[s.type][0] += 1
            out[s.type][1] += s.length * (1 - ok.mean())
    return out


# --- main check --------------------------------------------------------------------------------

def check(gcode_path: str, design: Design, opt: CheckOptions, out_dir: str | None = None) -> CheckResult:
    data = parse_gcode(gcode_path, opt.exclude_types)
    if not data.paths:
        raise ValueError("no extrusion paths found in the G-code")
    f, px = opt.raster, opt.pixel
    H, W = design.shape
    if opt.offset is not None:
        offset, src = tuple(opt.offset), "given"
    else:
        offset, src = auto_offset(data, design, px), "auto (centre of first-layer paths)"
    tol = max(0, round(opt.tolerance / px * f))
    band_r = max(0, round(opt.edge_band / px * f))
    out_r = max(0, round(opt.outside_tolerance / px))
    sub_area = (px / f) ** 2

    rows, holes, dropped, warnings = [], [], [], []
    images = {}
    label_cache = {}
    thin_by_type, thin_segments = defaultdict(float), []
    outside = defaultdict(lambda: [0, 0.0])
    layers = data.layers
    first = layers[0]
    footprint_hi = _up(design.footprint, f)
    edge = footprint_hi & ~_shrink(footprint_hi, band_r) if band_r else np.zeros_like(footprint_hi)

    for (z, t), segs in data.paths.items():
        for s in segs:
            if s.width < opt.thin:
                thin_by_type[(z, t + 1, s.type)] += s.length
                thin_segments.append((z, t + 1, s))

    bbox = None
    if opt.images:
        rr = np.flatnonzero(design.all.any(1))
        cc = np.flatnonzero(design.all.any(0))
        m = 10
        bbox = (max(0, cc[0] * f - m), max(0, rr[0] * f - m), min(W * f, (cc[-1] + 1) * f + m), min(H * f, (rr[-1] + 1) * f + m))

    for li, z in enumerate(layers):
        zm = data.layer_mid(z)
        tools_here = sorted({t + 1 for (zz, t) in data.paths if zz == z} | {s.tool for s in design.shells if s.z0 < zm < s.z1})
        ist = {t: rasterize(data.paths.get((z, t - 1), []), (H * f, W * f), offset, px, f) for t in tools_here}
        part = design.part(zm)
        part_hi = _up(part, f)
        every = np.zeros((H * f, W * f), bool)
        for a in ist.values():
            every |= a
        ignore = edge if z == first else np.zeros_like(every)
        hole = _open(part_hi & ~every, opt.noise) & ~ignore
        img = np.zeros((H * f, W * f, 3), np.uint8)
        img[:] = BACKGROUND
        part_grown = _grow(part, out_r)
        for t in tools_here:
            o = _sample_outside(data.paths.get((z, t - 1), []), part_grown, offset, px)
            for k, v in o.items():
                outside[k][0] += v[0]
                outside[k][1] += v[1]
        for t in tools_here:
            sh = design.shell(t, zm)
            a = ist[t]
            has_path = a.any()
            if sh is None:
                if has_path:
                    warnings.append(f"layer z {z:.2f}: {opt.name(t)} has paths although the design has nothing there")
                    img[a] = opt.color(t)
                continue
            if not has_path:
                warnings.append(f"layer z {z:.2f}: {opt.name(t)} is in the design but has NO path")
            b = _up(sh.mask, f)
            missing = _open(b & ~a, opt.noise) & ~ignore
            overflow = _open(a & ~_grow(b, tol), opt.noise) & part_hi
            if sh.key not in label_cache:
                lab, n = ndi.label(sh.mask)
                label_cache[sh.key] = (lab, n)
            lab, n = label_cache[sh.key]
            lab_hi = _up(lab, f)
            size = np.bincount(lab_hi.ravel(), minlength=n + 1)
            cov = np.bincount(lab_hi.ravel(), weights=a.ravel().astype(float), minlength=n + 1)
            weak = [i for i in range(1, n + 1) if cov[i] < opt.dropped_coverage * size[i]]
            if weak:
                objs = ndi.find_objects(lab)
                for i in weak:
                    sl = objs[i - 1]
                    sub = lab[sl] == i
                    yy, xx = np.nonzero(sub)
                    yy = yy + sl[0].start
                    xx = xx + sl[1].start
                    dropped.append({
                        "z": z, "tool": t, "shell": sh.key, "island": i,
                        "area_mm2": round(len(yy) * px * px, 4), "coverage": round(cov[i] / size[i], 3),
                        "x_mm": round((xx.min() + xx.max() + 1) / 2 * px, 2), "y_mm": round((yy.min() + yy.max() + 1) / 2 * px, 2),
                        "w_mm": round((xx.max() - xx.min() + 1) * px, 2), "h_mm": round((yy.max() - yy.min() + 1) * px, 2),
                        "pixels": yy * W + xx,
                    })
            area = b.sum() * sub_area
            rows.append({"z": z, "tool": t, "design_mm2": round(area, 3),
                         "coverage": round((b & a).sum() * sub_area / area, 4) if area else 0.0,
                         "missing_mm2": round(missing.sum() * sub_area, 3), "overflow_mm2": round(overflow.sum() * sub_area, 3),
                         "islands": int(n), "dropped": len(weak)})
            img[a] = opt.color(t)
            img[missing] = MISSING
            img[overflow] = OVERFLOW
        img[hole] = HOLE
        holes.append({"z": z, "area_mm2": round(hole.sum() * sub_area, 3)})
        if opt.images:
            x0, y0, x1, y1 = bbox
            images[z] = Image.fromarray(img[y0:y1, x0:x1])

    stats = {"layers": len(layers), "tool_changes": data.tool_changes, "pauses": len(data.pauses),
             "pause_lines": data.pauses[:20], "max_z": round(data.max_z, 3), "arcs": data.arcs,
             "excluded_mm": {k: round(v, 1) for k, v in data.excluded_length.items()},
             "types": sorted(data.types)}
    res = CheckResult(gcode_path, offset, src, layers, rows, holes, dropped, dict(thin_by_type), thin_segments,
                      {k: tuple(v) for k, v in outside.items()}, warnings, stats, images,
                      {z: data.layer_mid(z) for z in layers})
    if out_dir:
        write_outputs(res, opt, out_dir)
    return res


# --- output ------------------------------------------------------------------------------------

def write_outputs(res: CheckResult, opt: CheckOptions, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(report_markdown(res, opt))
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res.to_json(), fh, indent=1, default=float)
    if not res.images:
        return
    for i, z in enumerate(res.layers, 1):
        res.images[z].save(os.path.join(out_dir, f"layer-{i:02d}-z{z:.2f}.png"))
    contact_sheet(res).save(os.path.join(out_dir, "contact-sheet.png"))


def contact_sheet(res: CheckResult, scale=0.5, cols=2):
    ims = [(z, res.images[z]) for z in res.layers]
    bw, bh = ims[0][1].size
    w, h = max(1, int(bw * scale)), max(1, int(bh * scale))
    rows = math.ceil(len(ims) / cols)
    sheet = Image.new("RGB", (cols * (w + 10) + 10, rows * (h + 30) + 10), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, (z, im) in enumerate(ims):
        x, y = 10 + (i % cols) * (w + 10), 10 + (i // cols) * (h + 30)
        sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y + 18))
        d.text((x, y + 2), f"layer {i + 1}  z {z:.2f} mm", fill=(0, 0, 0))
    return sheet


def report_markdown(res: CheckResult, opt: CheckOptions) -> str:
    s, st = res.summary(), res.stats
    r = [f"# Toolpath check: {os.path.basename(res.gcode)}", "",
         f"- Layers: {st['layers']}, tool changes while printing: {st['tool_changes']}, pauses: {st['pauses']} {st['pause_lines'][:5]}",
         f"- Highest Z while printing: {st['max_z']:.3f} mm, arcs G2/G3: {st['arcs']}",
         f"- Offset G-code -> design: x {res.offset[0]:.3f} mm, y {res.offset[1]:.3f} mm ({res.offset_source})",
         f"- Excluded path types: {', '.join(f'{k} {v} mm' for k, v in st['excluded_mm'].items()) or 'none'}",
         f"- Summary: dropped details {s['dropped_count']} ({s['dropped_area_mm2']:.2f} mm²), very thin paths {s['thin_length_mm']:.1f} mm, "
         f"holes {s['holes_mm2']:.2f} mm², outside the part {s['outside_mm']:.1f} mm", "",
         "| Layer z | Colour | Design mm² | Covered | Missing mm² | Overflow mm² | Islands | Dropped details (< "
         f"{opt.dropped_coverage:.0%} own coverage) |", "|---|---|---|---|---|---|---|---|"]
    by_layer = defaultdict(list)
    for d in res.dropped:
        by_layer[(d["z"], d["tool"])].append(d)
    holes = {h["z"]: h["area_mm2"] for h in res.holes}
    for z in res.layers:
        for row in (x for x in res.rows if x["z"] == z):
            ds = sorted(by_layer[(z, row["tool"])], key=lambda d: -d["area_mm2"])
            txt = "; ".join(f"{d['area_mm2']:.2f} mm² at x{d['x_mm']:.1f}/y{d['y_mm']:.1f} ({d['w_mm']:.1f}×{d['h_mm']:.1f} mm, {d['coverage']:.0%})" for d in ds[:4]) or "-"
            if len(ds) > 4:
                txt += f" ... +{len(ds) - 4}"
            r.append(f"| {z:.2f} | {opt.name(row['tool'])} | {row['design_mm2']:.1f} | {row['coverage']:.1%} | {row['missing_mm2']:.2f} | "
                     f"{row['overflow_mm2']:.2f} | {row['islands']} | {txt} |")
        r.append(f"| {z:.2f} | **holes (no colour)** | | | {holes[z]:.2f} | | | |")
    r += ["", f"## Very thin extrusions (< {opt.thin:.2f} mm width)", "", "| Layer z | Colour | Type | Length mm |", "|---|---|---|---|"]
    thin = [f"| {z:.2f} | {opt.name(t)} | {ty} | {l:.1f} |" for (z, t, ty), l in sorted(res.thin_by_type.items()) if l >= 0.05]
    r += thin or ["| - | - | - | - |"]
    r += ["", f"## Paths outside the part (> {opt.outside_tolerance:.2f} mm)", ""]
    r += [f"- {k}: {v[0]} segments, {v[1]:.1f} mm" for k, v in sorted(res.outside.items())] or ["- none"]
    r += ["", "## Warnings", ""] + ([f"- {w}" for w in res.warnings] or ["- none"])
    r += ["", "Images: layer-NN-zZ.png and contact-sheet.png - colour = path, magenta = design without path, "
          "cyan = overflow into another colour, yellow = hole (no colour), blue = empty.",
          f"First layer: an outer band of {opt.edge_band:.2f} mm is ignored for missing/holes (elephant-foot compensation).",
          "Positions are in design coordinates (mm from the top-left design pixel)."]
    return "\n".join(r) + "\n"
