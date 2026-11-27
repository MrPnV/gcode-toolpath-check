"""Command line interface: ``gtc check ...`` and ``gtc repair ...``."""
from __future__ import annotations

import argparse
import sys

from .check import CheckOptions, check
from .design import Design


def _kv_list(items, conv=str):
    out = {}
    for item in items or []:
        for part in item.split(","):
            if not part.strip():
                continue
            k, v = part.split("=", 1)
            out[int(k)] = conv(v.strip())
    return out


def _hex(v):
    v = v.lstrip("#")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def add_check_args(p):
    p.add_argument("--pixel", type=float, default=0.1, help="mm per design pixel (default 0.1)")
    p.add_argument("--raster", type=int, default=2, help="sub-pixels per design pixel for drawing paths (default 2)")
    p.add_argument("--offset", type=float, nargs=2, metavar=("X", "Y"),
                   help="G-code X/Y of design pixel (0,0); default: auto alignment by the centre of the first-layer paths")
    p.add_argument("--exclude-types", default="", help="comma separated path types to ignore, e.g. Ironing")
    p.add_argument("--tolerance", type=float, default=0.1, help="overflow tolerance in mm (default 0.1)")
    p.add_argument("--thin", type=float, default=0.30, help="width in mm below which an extrusion is 'very thin' (default 0.30)")
    p.add_argument("--edge-band", type=float, default=0.2, help="outer band in mm ignored on the first layer (default 0.2)")
    p.add_argument("--names", action="append", help="tool names, e.g. 1=Red,2=White (tool n = extruder T(n-1))")
    p.add_argument("--colors", action="append", help="preview colours, e.g. 1=#aa2030,2=#ffffff")
    p.add_argument("--no-images", action="store_true", help="skip the PNG output")


def options_from_args(a) -> CheckOptions:
    return CheckOptions(pixel=a.pixel, raster=a.raster, offset=tuple(a.offset) if a.offset else None,
                        exclude_types=tuple(t for t in a.exclude_types.split(",") if t.strip()),
                        tolerance=a.tolerance, thin=a.thin, edge_band=a.edge_band,
                        names=_kv_list(a.names), colors=_kv_list(a.colors, _hex), images=not a.no_images)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gtc", description="Check multi-colour G-code toolpaths against design masks, and repair label images.")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="compare a G-code with design masks")
    c.add_argument("gcode")
    c.add_argument("masks", help="folder with t{tool}_{idx}_{z0}_{z1}.png")
    c.add_argument("out", help="output folder (report.md, result.json, PNGs)")
    add_check_args(c)

    r = sub.add_parser("repair", help="slice -> check -> repair loop on label images")
    r.add_argument("--side", action="append", required=True, metavar="NAME=LABELS.png@Z0:Z1",
                   help="label image (0 = outside, 1..n = tool) of one design side and the height range it covers")
    r.add_argument("--cmd", required=True,
                   help="build+slice shell command template with {labels_NAME} for each side, {out_gcode}, {masks_dir}")
    r.add_argument("--out", required=True, help="output folder (one sub-folder per round)")
    r.add_argument("--lock", action="append", metavar="NAME=MASK.png", help="pixels (non-zero) that are never changed")
    r.add_argument("--rounds", type=int, default=5)
    r.add_argument("--min-width", type=float, default=0.45, help="target minimum feature width in mm (default 0.45)")
    r.add_argument("--w-dropped", type=float, default=1.0, help="score weight per mm² of dropped detail")
    r.add_argument("--w-thin", type=float, default=0.1, help="score weight per mm of very thin path")
    r.add_argument("--w-holes", type=float, default=0.02, help="score weight per mm² of holes")
    r.add_argument("--timeout", type=float, default=1800, help="seconds per build+slice run")
    add_check_args(r)

    d = sub.add_parser("example", help="write the synthetic example (labels, masks, G-code)")
    d.add_argument("out")
    d.add_argument("--fixed", action="store_true", help="slice a design without tiny islands and thin lines")

    s = sub.add_parser("fake-slice", help="toy slicer for tests and demos (NOT a real slicer)")
    s.add_argument("--side", action="append", required=True, metavar="LABELS.png@Z0:Z1")
    s.add_argument("--gcode", required=True)
    s.add_argument("--masks", required=True)
    s.add_argument("--pixel", type=float, default=0.1)
    s.add_argument("--layer", type=float, default=0.2)

    a = ap.parse_args(argv)
    if a.command == "check":
        opt = options_from_args(a)
        res = check(a.gcode, Design.from_dir(a.masks), opt, a.out)
        s_ = res.summary()
        print(f"dropped details: {s_['dropped_count']} ({s_['dropped_area_mm2']:.2f} mm²), very thin paths: {s_['thin_length_mm']:.1f} mm, "
              f"holes: {s_['holes_mm2']:.2f} mm², outside: {s_['outside_mm']:.1f} mm -> {a.out}/report.md")
        return 0
    if a.command == "repair":
        from .repair import RepairOptions, parse_side, repair_loop
        sides = [parse_side(x) for x in a.side]
        locks = {}
        for item in a.lock or []:
            k, v = item.split("=", 1)
            locks[k] = v
        ropt = RepairOptions(rounds=a.rounds, min_width=a.min_width, w_dropped=a.w_dropped, w_thin=a.w_thin,
                             w_holes=a.w_holes, timeout=a.timeout)
        best = repair_loop(sides, a.cmd, a.out, options_from_args(a), ropt, locks)
        print(f"best round: {best['round']}, score {best['score']:.3f} -> {a.out}/repair-report.md")
        return 0
    if a.command == "example":
        from .synth import write_example
        print(write_example(a.out, fixed=a.fixed))
        return 0
    if a.command == "fake-slice":
        from .synth import fake_slice_cli
        fake_slice_cli(a.side, a.gcode, a.masks, a.pixel, a.layer)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
