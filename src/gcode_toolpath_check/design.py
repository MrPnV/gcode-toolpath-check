"""Per-colour design masks.

File name pattern: ``t{tool}_{idx}_{z0}_{z1}.png`` - design tool ``n`` is printed by extruder
``T(n-1)``, the mask is valid for layers whose middle lies strictly between ``z0`` and ``z1`` (mm).
Any non-zero pixel is "design". All masks of one design must have the same size.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

MASK_RE = re.compile(r"^t(\d+)_(\d+)_(-?[\d.]+)_(-?[\d.]+)\.png$")


@dataclass
class Shell:
    tool: int       # design tool number, 1-based (extruder index + 1)
    idx: int
    z0: float
    z1: float
    mask: np.ndarray  # bool, shape (H, W), row = +Y in model space

    @property
    def key(self):
        return (self.tool, self.idx)


class Design:
    def __init__(self, shells):
        if not shells:
            raise ValueError("no design masks found (expected t{tool}_{idx}_{z0}_{z1}.png)")
        self.shells = sorted(shells, key=lambda s: (s.tool, s.z0))
        sizes = {s.mask.shape for s in self.shells}
        if len(sizes) != 1:
            raise ValueError(f"design masks have different sizes: {sizes}")
        self.shape = self.shells[0].mask.shape
        zmin = min(s.z0 for s in self.shells)
        self.footprint = np.zeros(self.shape, bool)
        for s in self.shells:
            if s.z0 == zmin:
                self.footprint |= s.mask
        self.all = np.zeros(self.shape, bool)
        for s in self.shells:
            self.all |= s.mask

    @classmethod
    def from_dir(cls, path):
        shells = []
        for name in sorted(os.listdir(path)):
            m = MASK_RE.match(name)
            if not m:
                continue
            t, i, z0, z1 = m.groups()
            img = np.array(Image.open(os.path.join(path, name)).convert("L")) > 0
            shells.append(Shell(int(t), int(i), float(z0), float(z1), img))
        return cls(shells)

    @classmethod
    def from_labels(cls, sides):
        """Build masks from label images: ``sides`` = list of (label array, z0, z1)."""
        shells = []
        for k, (lab, z0, z1) in enumerate(sides):
            for t in sorted(int(v) for v in np.unique(lab) if v > 0):
                shells.append(Shell(t, k, z0, z1, lab == t))
        return cls(shells)

    @property
    def tools(self):
        return sorted({s.tool for s in self.shells})

    def shell(self, tool, zmid):
        for s in self.shells:
            if s.tool == tool and s.z0 < zmid < s.z1:
                return s
        return None

    def part(self, zmid):
        out = np.zeros(self.shape, bool)
        for s in self.shells:
            if s.z0 < zmid < s.z1:
                out |= s.mask
        return out


def save_masks(design: Design, path):
    os.makedirs(path, exist_ok=True)
    for s in design.shells:
        Image.fromarray((s.mask * 255).astype(np.uint8)).convert("1").save(
            os.path.join(path, f"t{s.tool}_{s.idx}_{s.z0:.2f}_{s.z1:.2f}.png"))
