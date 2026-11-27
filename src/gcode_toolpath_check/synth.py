"""Synthetic example card and a toy slicer for tests and demos.

The toy slicer is NOT a real slicer. It only imitates the behaviour that matters for the
check and the repair loop:

* islands smaller than ``drop_area`` (0.044 mm²) or thinner than ``drop_width`` are dropped,
* regions narrower than ~0.5 mm get single "Gap infill" lines with their real (thin) width,
* everything else gets an "Outer wall" plus "Solid infill" lines of 0.42 mm,
* the top layer of the part gets "Ironing" lines (0.1 mm wide) to test ``--exclude-types``.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import find_contours
from skimage.morphology import disk, skeletonize

from .design import Design, save_masks

OFFSET = (100.0, 80.0)          # G-code position of design pixel (0, 0)
LINE = 0.42

GLYPHS = {
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
}


def _text(lab, text, x, y, cell, value):
    for k, ch in enumerate(text):
        for r, row in enumerate(GLYPHS[ch]):
            for c, v in enumerate(row):
                if v == "1":
                    x0 = x + (k * 6 + c) * cell
                    y0 = y + r * cell
                    lab[y0:y0 + cell, x0:x0 + cell] = value


def card_outline(w=300, h=190, radius=25):
    yy, xx = np.mgrid[0:h, 0:w]
    cx = np.clip(xx, radius, w - 1 - radius)
    cy = np.clip(yy, radius, h - 1 - radius)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2


def example_labels(fixed=False):
    """Return (front, back, core, lock_back) label arrays, 1 px = 0.1 mm, 30 x 19 mm card."""
    out = card_outline()
    h, w = out.shape
    front = np.where(out, 1, 0).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    front[(xx > 190 + (yy // 3)) & out] = 2                      # light band on the right
    _text(front, "GTC", 30, 40, 8, 3)                            # 0.8 mm strokes
    if not fixed:
        front[118:120, 30:180] = 3                               # 0.2 mm hairline (attached to the "G": becomes gap fill)
        front[96:118, 38:41] = 3                                # its connection to the letter
        for x in range(40, 180, 20):                             # 0.3 mm dots: dropped by the slicer
            front[140:143, x:x + 3] = 3
        front[160:167, 60:140] = 3                               # 0.7 mm white bar ...
        front[162:165, 98:101] = 1                               # ... with a 0.3 mm dark "counter" that cannot grow
    back = np.where(out, 3, 0).astype(np.uint8)
    _text(back, "OK", 40, 40, 8, 4)
    lock = np.zeros_like(back)
    qr = np.zeros((12, 12), bool)                                # locked QR-like block, 0.5 mm modules
    rng = np.random.default_rng(7)
    qr[:] = rng.random((12, 12)) > 0.5
    qr[0:3, 0:3] = qr[0:3, 9:12] = qr[9:12, 0:3] = True
    block = np.kron(qr, np.ones((5, 5), bool))
    back[40:100, 200:260][block] = 4
    lock[38:102, 198:262] = 1
    if not fixed:
        back[130:133, 50:53] = 4                                 # tiny black dot outside the lock
        r, c = next((r, c) for r in range(3, 9) for c in range(3, 9) if not qr[r, c])
        back[40 + r * 5 + 2:40 + r * 5 + 4, 200 + c * 5 + 2:200 + c * 5 + 4] = 4   # tiny dot inside the lock: must stay
    core = np.where(out, 1, 0).astype(np.uint8)
    return front, back, core, lock


# --- toy slicer --------------------------------------------------------------------------------

def _thickness(mask):
    edt = ndi.distance_transform_edt(mask)
    return np.where(mask, 2 * edt - 1, 0)


def toy_paths(mask, pixel=0.1, drop_area=0.044, drop_width=0.35, wide=2):
    """Toolpaths (x0, y0, x1, y1, width, type) in design mm for one colour mask."""
    segs = []
    lab, n = ndi.label(mask)
    if not n:
        return segs
    th = _thickness(mask) * pixel
    area = np.bincount(lab.ravel(), minlength=n + 1) * pixel * pixel
    thmax = ndi.maximum(th, lab, index=np.arange(n + 1))
    keep_ids = [i for i in range(1, n + 1) if area[i] >= drop_area and thmax[i] >= drop_width]
    keep = np.isin(lab, keep_ids)
    thick = ndi.binary_opening(keep, structure=disk(wide))
    thin = keep & ~thick
    inner = ndi.binary_erosion(thick, structure=disk(wide))
    for cont in find_contours(np.pad(inner, 1).astype(float), 0.5):
        pts = (cont[:, ::-1] - 1 + 0.5) * pixel
        for a, b in zip(pts[:-1], pts[1:]):
            segs.append((a[0], a[1], b[0], b[1], LINE, "Outer wall"))
    step = max(1, round(0.4 / pixel))
    for y in range(step // 2, mask.shape[0], step):
        row = inner[y]
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            segs.append(((s + 0.5) * pixel, (y + 0.5) * pixel, (e - 0.5) * pixel, (y + 0.5) * pixel, LINE, "Solid infill"))
    if thin.any():
        sk = skeletonize(thin)
        ys, xs = np.nonzero(sk)
        on = set(zip(ys.tolist(), xs.tolist()))
        for y, x in on:
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if (y + dy, x + dx) in on:
                    wdt = float(np.clip(max(th[y, x], th[y + dy, x + dx]), 0.1, 0.45))
                    segs.append(((x + 0.5) * pixel, (y + 0.5) * pixel, (x + dx + 0.5) * pixel, (y + dy + 0.5) * pixel, wdt, "Gap infill"))
    return segs


def write_gcode(path, sides, pixel=0.1, layer=0.2, offset=OFFSET):
    """sides: list of (label array, z0, z1). Writes an Orca-style multi-tool G-code."""
    ox, oy = offset
    zs = []
    for _, z0, z1 in sides:
        z = z0 + layer
        while z <= z1 + 1e-6:
            zs.append(round(z, 3))
            z += layer
    zs = sorted(set(zs))
    top = max(zs)
    out = ["; generated by gcode-toolpath-check toy slicer (not a real slicer)", "M83", "T0", "G28"]
    cur = 0
    for z in zs:
        zm = z - layer / 2
        lab = next(l for l, z0, z1 in sides if z0 < zm < z1)
        out += [";LAYER_CHANGE", f";Z:{z:g}", f";HEIGHT:{layer:g}", f"G1 Z{z:.3f} F600"]
        for t in sorted(int(v) for v in np.unique(lab) if v > 0):
            if t - 1 != cur:
                out.append(f"T{t - 1}")
                cur = t - 1
            last_type, last_w = None, None
            for x0, y0, x1, y1, w, ty in toy_paths(lab == t, pixel):
                if ty != last_type:
                    out.append(f";TYPE:{ty}")
                    last_type = ty
                if w != last_w:
                    out.append(f";WIDTH:{w:.3f}")
                    last_w = w
                e = 0.03 * np.hypot(x1 - x0, y1 - y0) + 1e-4
                out.append(f"G0 X{x0 + ox:.3f} Y{y0 + oy:.3f}")
                out.append(f"G1 X{x1 + ox:.3f} Y{y1 + oy:.3f} E{e:.5f}")
            if z == top:
                m = lab == t
                out += [";TYPE:Ironing", ";WIDTH:0.100"]
                for y in range(2, m.shape[0], 3):
                    xs = np.flatnonzero(m[y])
                    if len(xs) > 10:
                        out.append(f"G0 X{xs[0] * pixel + ox + 0.3:.3f} Y{(y + 0.5) * pixel + oy:.3f}")
                        out.append(f"G1 X{xs[-1] * pixel + ox - 0.3:.3f} Y{(y + 0.5) * pixel + oy:.3f} E0.001")
    out += ["G1 Z10 F600", "M84"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


def parse_side_spec(spec):
    path, zr = spec.rsplit("@", 1)
    z0, z1 = (float(v) for v in zr.split(":"))
    return path, z0, z1


def load_labels(path):
    return np.array(Image.open(path).convert("L")).astype(np.uint8)


def save_labels(lab, path):
    Image.fromarray(lab.astype(np.uint8), mode="L").save(path)


def fake_slice_cli(side_specs, gcode, masks, pixel=0.1, layer=0.2):
    sides = []
    for spec in side_specs:
        p, z0, z1 = parse_side_spec(spec)
        sides.append((load_labels(p), z0, z1))
    save_masks(Design.from_labels(sides), masks)
    write_gcode(gcode, sides, pixel, layer)


EXAMPLE_SIDES = {"front": (0.0, 0.4), "core": (0.4, 0.8), "back": (0.8, 1.2)}


def write_example(out, fixed=False):
    os.makedirs(out, exist_ok=True)
    front, back, core, lock = example_labels(fixed)
    files = {"front": front, "back": back, "core": core}
    for k, v in files.items():
        save_labels(v, os.path.join(out, f"labels_{k}.png"))
    save_labels(lock * 255, os.path.join(out, "lock_back.png"))
    sides = [(files[k], *EXAMPLE_SIDES[k]) for k in ("front", "core", "back")]
    save_masks(Design.from_labels(sides), os.path.join(out, "masks"))
    write_gcode(os.path.join(out, "example.gcode"), sides)
    preview = {0: (200, 200, 200), 1: (150, 30, 40), 2: (235, 90, 60), 3: (235, 235, 235), 4: (25, 25, 25)}
    for k in ("front", "back"):
        rgb = np.zeros(files[k].shape + (3,), np.uint8)
        for v, c in preview.items():
            rgb[files[k] == v] = c
        Image.fromarray(rgb).resize((files[k].shape[1] * 2, files[k].shape[0] * 2), Image.NEAREST).save(os.path.join(out, f"preview_{k}.png"))
    return (f"example written to {out}: labels_front.png, labels_back.png, labels_core.png, lock_back.png, masks/, example.gcode\n"
            f"  gtc check {out}/example.gcode {out}/masks {out}/check --offset {OFFSET[0]} {OFFSET[1]} --exclude-types Ironing")
