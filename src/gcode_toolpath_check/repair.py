"""Repair loop: build+slice -> check -> local repairs on the label images -> repeat.

Only the spots the check reports are touched:

1. dropped islands: grown to ``min_width`` into the surrounding colour if that colour stays at
   least ``min_width`` wide there, otherwise the island is handed to the nearest other colour;
2. thin-path zones (extrusions below ``--thin`` found in the G-code): the narrow part of that
   colour is widened locally, or merged into the neighbour if widening would make the neighbour
   too thin; if the colour is not narrow by itself it is nudged by one pixel;
3. locked pixels (``--lock``) are never changed.

A round is kept only if the score improves; otherwise it is reverted and the loop stops.
Global morphological passes were tried on real parts and made things worse, which is why every
change here is local and verified by slicing again.
"""
from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.morphology import disk

from .check import CheckOptions, CheckResult, check
from .design import Design
from .synth import load_labels, save_labels


@dataclass
class RepairOptions:
    rounds: int = 5
    min_width: float = 0.45
    w_dropped: float = 1.0
    w_thin: float = 0.1
    w_holes: float = 0.02
    zone: float = 0.3          # mm around thin segments that belongs to the repair zone
    timeout: float = 1800


@dataclass
class Side:
    name: str
    path: str
    z0: float
    z1: float


def parse_side(spec: str) -> Side:
    name, rest = spec.split("=", 1)
    path, zr = rest.rsplit("@", 1)
    z0, z1 = (float(v) for v in zr.split(":"))
    return Side(name.strip(), path, z0, z1)


def score(res: CheckResult, ro: RepairOptions):
    s = res.summary()
    return (ro.w_dropped * s["dropped_area_mm2"] + ro.w_thin * s["thin_length_mm"] + ro.w_holes * s["holes_mm2"]), s


# --- local geometry helpers --------------------------------------------------------------------

def need_px(min_width, pixel):
    return int(math.ceil(round(min_width / pixel, 6)))


def open_radius(n):
    return max(1, int(math.ceil((n - 1) / 2)))


def thin_part(mask, r):
    return mask & ~ndi.binary_opening(mask, structure=disk(r))


def thickness(mask):
    return np.where(mask, 2 * ndi.distance_transform_edt(mask) - 1, 0)


def _bbox(mask, margin, shape):
    ys, xs = np.nonzero(mask)
    return (max(0, ys.min() - margin), min(shape[0], ys.max() + 1 + margin),
            max(0, xs.min() - margin), min(shape[1], xs.max() + 1 + margin))


def new_thin_pixels(before, after, colours, changed, r):
    """Pixels of ``colours`` that are narrow after the change but were not before (around ``changed``)."""
    if not changed.any():
        return 0
    pad = 2 * r + 2
    y0, y1, x0, x1 = _bbox(changed, 2 * r + 1, before.shape)
    Y0, Y1, X0, X1 = max(0, y0 - pad), min(before.shape[0], y1 + pad), max(0, x0 - pad), min(before.shape[1], x1 + pad)
    b, a = before[Y0:Y1, X0:X1], after[Y0:Y1, X0:X1]
    inner = np.zeros(b.shape, bool)
    inner[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    n = 0
    for d in colours:
        tb = thin_part(b == d, r)
        ta = thin_part(a == d, r)
        n += int((ta & ~tb & inner).sum())
        if ndi.label(a == d)[1] != ndi.label(b == d)[1]:   # the change cut a neighbour apart or removed a piece of it
            n += 10 ** 6
    return n


def hand_to_nearest(K, pix, c):
    """Give the pixels ``pix`` (colour ``c``) the colour of the nearest pixel of another colour."""
    src = (K > 0) & (K != c) & ~pix
    if not src.any():
        return K, None
    _, (iy, ix) = ndi.distance_transform_edt(~src, return_indices=True)
    K2 = K.copy()
    K2[pix] = K[iy[pix], ix[pix]]
    vals, cnt = np.unique(K2[pix], return_counts=True)
    return K2, int(vals[np.argmax(cnt)])


def repair_island(K, island, c, lock, min_width, pixel):
    """Grow a dropped island to ``min_width`` or hand it to the nearest other colour."""
    if (island & lock).any():
        return K, "locked (unchanged)"
    n = need_px(min_width, pixel)
    r = open_radius(n)
    th = thickness(island).max()
    g = max(1, int(math.ceil((n - th) / 2)))
    grown = ndi.binary_dilation(island, structure=disk(g)) & (K > 0) & ~lock
    ring = grown & ~island & (K != c)
    if ring.any():
        K2 = K.copy()
        K2[ring] = c
        neigh = set(int(v) for v in np.unique(K[ring])) - {0, c}
        ok_self = thickness(grown | island).max() >= n - 0.5
        if ok_self and new_thin_pixels(K, K2, neigh, ring, r) == 0:
            return K2, f"grown by {g * pixel:.2f} mm"
    K2, to = hand_to_nearest(K, island, c)
    if to is None:
        return K, "no neighbour (unchanged)"
    return K2, f"handed to colour {to}"


def repair_thin_zone(K, zone, c, lock, min_width, pixel):
    """Widen the narrow part of colour ``c`` inside ``zone``, merge it, or nudge by one pixel."""
    n = need_px(min_width, pixel)
    r = open_radius(n)
    region = K == c
    tp_all = thin_part(region, r) & zone & ~lock
    if tp_all.any():
        lab, m = ndi.label(tp_all, structure=np.ones((3, 3), bool))
        actions = []
        for i in range(1, m + 1):            # every narrow part on its own: widen it, else merge it
            tp = lab == i
            region = K == c
            th = thickness(region)[tp]
            g = max(1, int(math.ceil((n - float(np.median(th))) / 2)))
            area = ndi.binary_dilation(zone, structure=disk(g))
            grow = ndi.binary_dilation(tp, structure=disk(g)) & area & (K > 0) & ~lock & ~region
            if grow.any():
                K2 = K.copy()
                K2[grow] = c
                neigh = set(int(v) for v in np.unique(K[grow])) - {0, c}
                if new_thin_pixels(K, K2, neigh, grow, r) == 0:
                    K = K2
                    actions.append(f"widened by {g * pixel:.2f} mm")
                    continue
            K2, to = hand_to_nearest(K, tp, c)
            if to is not None:
                K = K2
                actions.append(f"merged into colour {to}")
        if not actions:
            return K, "no neighbour (unchanged)"
        vals, cnt = np.unique(actions, return_counts=True)
        return K, ", ".join(f"{v} ×{k}" if k > 1 else str(v) for v, k in zip(vals, cnt))
    near = ndi.binary_dilation(zone, structure=disk(n))          # the local edges of the region around the thin paths
    grow = ndi.binary_dilation(region & near, structure=disk(1)) & near & (K > 0) & ~lock & ~region
    if grow.any():
        K2 = K.copy()
        K2[grow] = c
        neigh = set(int(v) for v in np.unique(K[grow])) - {0, c}
        if new_thin_pixels(K, K2, neigh, grow, r) == 0:
            return K2, f"nudged by {pixel:.2f} mm"
    return K, "no safe change (unchanged)"


def thin_zones(res: CheckResult, side: Side, tool, shape, opt: CheckOptions, zone_mm):
    """Design-frame mask of the thin segments of one tool on one side."""
    h, w = shape
    im = Image.new("1", (w, h))
    d = ImageDraw.Draw(im)
    ox, oy = res.offset
    k = 1 / opt.pixel
    for z, t, s in res.thin_segments:
        zm = res.layer_mid.get(z, z)
        if t != tool or not (side.z0 < zm < side.z1):
            continue
        a = ((s.x0 - ox) * k, (s.y0 - oy) * k)
        b = ((s.x1 - ox) * k, (s.y1 - oy) * k)
        d.line([a, b], fill=1, width=max(1, round(s.width * k)))
    m = np.array(im, dtype=bool)
    rz = max(1, round(zone_mm / opt.pixel))
    return ndi.binary_dilation(m, structure=disk(rz)) if m.any() else m


def plan_repairs(res: CheckResult, labels: dict, sides: list, locks: dict, opt: CheckOptions, ro: RepairOptions):
    new = {k: v.copy() for k, v in labels.items()}
    changes = []
    for side in sides:
        K = new[side.name]
        lock = locks.get(side.name, np.zeros(K.shape, bool))
        touched = np.zeros(K.shape, bool)      # one change per spot and round; overlapping spots wait for the next round
        guard = need_px(ro.min_width, opt.pixel)
        seen = set()
        for d in sorted(res.dropped, key=lambda d: -d["area_mm2"]):
            zm = res.layer_mid.get(d["z"], d["z"])
            if not (side.z0 < zm < side.z1) or (d["shell"], d["island"]) in seen:
                continue
            seen.add((d["shell"], d["island"]))
            c = d["tool"]
            pix = np.zeros(K.size, bool)
            pix[d["pixels"]] = True
            pix = pix.reshape(K.shape) & (K == c)
            if not pix.any() or (pix & touched).any():
                continue
            lab, _ = ndi.label(K == c)
            ids = set(int(v) for v in np.unique(lab[pix])) - {0}
            island = np.isin(lab, list(ids))
            K2, action = repair_island(K, island, c, lock, ro.min_width, opt.pixel)
            diff = K2 != K
            changes.append({"side": side.name, "kind": "dropped island", "tool": c, "x_mm": d["x_mm"], "y_mm": d["y_mm"],
                            "area_mm2": d["area_mm2"], "action": action, "pixels_changed": int(diff.sum())})
            touched |= ndi.binary_dilation(diff | island, structure=disk(guard))
            K = K2
        tools = sorted({t for _, t, _ in res.thin_segments})
        for c in tools:
            zones = thin_zones(res, side, c, K.shape, opt, ro.zone)
            if not zones.any():
                continue
            lab, n = ndi.label(zones)
            for i in range(1, n + 1):
                zc = lab == i
                if not (K[zc] == c).any():
                    continue
                ys, xs = np.nonzero(zc)
                entry = {"side": side.name, "kind": "thin paths", "tool": c,
                         "x_mm": round(xs.mean() * opt.pixel, 2), "y_mm": round(ys.mean() * opt.pixel, 2)}
                if not ((K == c) & zc & ~lock).any():
                    changes.append({**entry, "action": "locked (unchanged)", "pixels_changed": 0})
                    continue
                if (zc & touched).any():
                    changes.append({**entry, "action": "overlaps another repair - next round", "pixels_changed": 0})
                    continue
                K2, action = repair_thin_zone(K, zc, c, lock, ro.min_width, opt.pixel)
                diff = K2 != K
                changes.append({**entry, "action": action, "pixels_changed": int(diff.sum())})
                if diff.any():
                    touched |= ndi.binary_dilation(diff, structure=disk(guard))
                K = K2
        assert np.array_equal(K[lock], labels[side.name][lock]), "locked pixels changed"
        new[side.name] = K
    return new, changes


# --- loop --------------------------------------------------------------------------------------

def _fill(template, mapping):
    out = template
    for k, v in mapping.items():
        out = out.replace("{" + k + "}", shlex.quote(v))
    return out


def run_round(k, labels, sides, template, out, opt: CheckOptions, ro: RepairOptions):
    rd = os.path.join(out, f"round-{k}")
    os.makedirs(rd, exist_ok=True)
    mapping = {}
    for s in sides:
        p = os.path.join(rd, f"labels_{s.name}.png")
        save_labels(labels[s.name], p)
        mapping[f"labels_{s.name}"] = os.path.abspath(p)
    gcode = os.path.abspath(os.path.join(rd, "out.gcode"))
    masks = os.path.abspath(os.path.join(rd, "masks"))
    os.makedirs(masks, exist_ok=True)
    mapping.update(out_gcode=gcode, masks_dir=masks)
    cmd = _fill(template, mapping)
    with open(os.path.join(rd, "build.log"), "w", encoding="utf-8") as log:
        log.write(f"$ {cmd}\n")
        log.flush()
        p = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, timeout=ro.timeout)
    if p.returncode != 0 or not os.path.exists(gcode):
        raise RuntimeError(f"build+slice command failed in round {k} (exit {p.returncode}), see {rd}/build.log")
    if any(n.endswith(".png") for n in os.listdir(masks)):
        design = Design.from_dir(masks)
    else:
        design = Design.from_labels([(labels[s.name], s.z0, s.z1) for s in sides])
    for s in sides:
        if labels[s.name].shape != design.shape:
            raise ValueError(f"label image {s.name} {labels[s.name].shape} does not match the masks {design.shape}")
    return check(gcode, design, opt, os.path.join(rd, "check"))


def _preview(K, changed=None):
    pal = {0: (200, 200, 200), 1: (150, 30, 40), 2: (235, 90, 60), 3: (235, 235, 235), 4: (25, 25, 25),
           5: (40, 160, 70), 6: (120, 60, 170), 7: (240, 200, 40), 8: (120, 80, 40)}
    rgb = np.zeros(K.shape + (3,), np.uint8)
    for v in np.unique(K):
        rgb[K == v] = pal.get(int(v), (128, 128, 128))
    if changed is not None:
        rgb[changed] = (255, 0, 255)
    return Image.fromarray(rgb)


def repair_loop(sides, template, out, opt: CheckOptions, ro: RepairOptions, lock_paths=None):
    os.makedirs(out, exist_ok=True)
    labels = {s.name: load_labels(s.path) for s in sides}
    locks = {}
    for name, p in (lock_paths or {}).items():
        if name not in labels:
            raise ValueError(f"--lock {name}: no side with that name")
        locks[name] = load_labels(p) > 0
        if locks[name].shape != labels[name].shape:
            raise ValueError(f"lock mask {name} has a different size than its label image")
    res = run_round(0, labels, sides, template, out, opt, ro)
    sc, sm = score(res, ro)
    history = [{"round": 0, "score": sc, **sm, "changes": [], "status": "start"}]
    best = {"round": 0, "score": sc, "labels": labels, "res": res}
    for k in range(1, ro.rounds + 1):
        new, changes = plan_repairs(best["res"], best["labels"], sides, locks, opt, ro)
        if not any(c["pixels_changed"] for c in changes):
            history.append({"round": k, "score": None, "changes": changes, "status": "nothing left to repair - stop"})
            break
        res = run_round(k, new, sides, template, out, opt, ro)
        sc, sm = score(res, ro)
        if sc < best["score"] - 1e-9:
            history.append({"round": k, "score": sc, **sm, "changes": changes, "status": "kept"})
            best = {"round": k, "score": sc, "labels": new, "res": res}
        else:
            history.append({"round": k, "score": sc, **sm, "changes": changes, "status": "reverted (no improvement) - stop"})
            break
    _write_results(out, sides, labels, best, history)
    return {"round": best["round"], "score": best["score"], "history": history}


def _write_results(out, sides, labels0, best, history):
    bdir = os.path.join(out, "best")
    os.makedirs(bdir, exist_ok=True)
    for s in sides:
        save_labels(best["labels"][s.name], os.path.join(bdir, f"labels_{s.name}.png"))
        changed = best["labels"][s.name] != labels0[s.name]
        im = _preview(best["labels"][s.name], changed)
        im.resize((im.width * 2, im.height * 2), Image.NEAREST).save(os.path.join(out, f"changes_{s.name}.png"))
    for tag, k in (("before", 0), ("after", best["round"])):
        src = os.path.join(out, f"round-{k}", "check", "contact-sheet.png")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out, f"{tag}-contact-sheet.png"))
    with open(os.path.join(out, "repair-history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=1, default=float)
    h0 = history[0]
    hb = next(h for h in history if h["round"] == best["round"] and h["score"] is not None)
    r = ["# Repair loop", "",
         f"- Best round: {best['round']} (score {hb['score']:.3f}, start {h0['score']:.3f})",
         f"- Best label images: best/labels_<side>.png; changed pixels: changes_<side>.png (magenta)",
         "- Score = w_dropped × dropped-detail area + w_thin × very-thin path length + w_holes × hole area", "",
         "| | Score | Dropped details | Dropped mm² | Thin paths mm | Holes mm² |", "|---|---|---|---|---|---|",
         f"| before (round 0) | {h0['score']:.3f} | {h0['dropped_count']} | {h0['dropped_area_mm2']:.2f} | {h0['thin_length_mm']:.1f} | {h0['holes_mm2']:.2f} |",
         f"| after (round {best['round']}) | {hb['score']:.3f} | {hb['dropped_count']} | {hb['dropped_area_mm2']:.2f} | {hb['thin_length_mm']:.1f} | {hb['holes_mm2']:.2f} |",
         "", "## Rounds", ""]
    for h in history:
        sc = "-" if h["score"] is None else f"{h['score']:.3f}"
        r.append(f"### Round {h['round']}: score {sc} - {h['status']}")
        done = [c for c in h["changes"] if c["pixels_changed"]]
        if done:
            r += ["", "| Side | Problem | Colour | Position mm | Action | Pixels |", "|---|---|---|---|---|---|"]
            r += [f"| {c['side']} | {c['kind']} | {c['tool']} | x{c['x_mm']:.1f}/y{c['y_mm']:.1f} | {c['action']} | {c['pixels_changed']} |"
                  for c in done]
        rest = [c for c in h["changes"] if not c["pixels_changed"]]
        if rest:
            vals, cnt = np.unique([f"{c['kind']}: {c['action']}" for c in rest], return_counts=True)
            r += ["", "Not changed: " + "; ".join(f"{v} ×{k}" for v, k in zip(vals, cnt))]
        r.append("")
    r.append("Images: before-contact-sheet.png / after-contact-sheet.png; full reports in round-N/check/report.md.")
    with open(os.path.join(out, "repair-report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(r) + "\n")
