import os
import shlex
import sys

import numpy as np

from gcode_toolpath_check.check import CheckOptions
from gcode_toolpath_check.repair import RepairOptions, Side, repair_island, repair_loop, repair_thin_zone
from gcode_toolpath_check.synth import load_labels, write_example

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def test_island_grows_into_wide_neighbour():
    K = np.ones((40, 40), np.uint8)
    K[18:21, 18:21] = 3
    island = K == 3
    K2, action = repair_island(K, island, 3, np.zeros_like(island), 0.45, 0.1)
    assert action.startswith("grown")
    assert (K2 == 3).sum() > 9
    assert (K2 == 3)[19, 19]


def test_island_in_narrow_bar_is_handed_over():
    K = np.ones((40, 60), np.uint8)
    K[16:23, 10:50] = 3          # 0.7 mm bar
    K[18:21, 28:31] = 1          # 0.3 mm counter: growing it would leave 0.1 mm of bar
    island = np.zeros(K.shape, bool)
    island[18:21, 28:31] = True
    K2, action = repair_island(K, island, 1, np.zeros(K.shape, bool), 0.45, 0.1)
    assert action == "handed to colour 3"
    assert (K2[16:23, 10:50] == 3).all()


def test_locked_island_is_not_changed():
    K = np.ones((40, 40), np.uint8)
    K[18:21, 18:21] = 3
    lock = np.zeros(K.shape, bool)
    lock[10:30, 10:30] = True
    K2, action = repair_island(K, K == 3, 3, lock, 0.45, 0.1)
    assert "locked" in action
    assert np.array_equal(K, K2)


def test_thin_line_is_widened_locally():
    K = np.ones((60, 80), np.uint8)
    K[29:31, 10:70] = 3          # 0.2 mm line
    zone = np.zeros(K.shape, bool)
    zone[26:34, 8:72] = True
    K2, action = repair_thin_zone(K, zone, 3, np.zeros(K.shape, bool), 0.45, 0.1)
    assert "widened" in action
    assert (K2[:, 40] == 3).sum() >= 5
    assert (K2[:20] == K[:20]).all() and (K2[40:] == K[40:]).all()   # nothing outside the zone


def test_repair_loop_with_toy_slicer(tmp_path):
    ex = tmp_path / "ex"
    write_example(str(ex))
    py = shlex.quote(sys.executable)
    cmd = (f"PYTHONPATH={shlex.quote(SRC)} {py} -m gcode_toolpath_check fake-slice "
           f"--side {{labels_front}}@0:0.4 --side {shlex.quote(str(ex / 'labels_core.png'))}@0.4:0.8 "
           f"--side {{labels_back}}@0.8:1.2 --gcode {{out_gcode}} --masks {{masks_dir}}")
    sides = [Side("front", str(ex / "labels_front.png"), 0.0, 0.4), Side("back", str(ex / "labels_back.png"), 0.8, 1.2)]
    out = tmp_path / "repair"
    best = repair_loop(sides, cmd, str(out), CheckOptions(exclude_types=("Ironing",)),
                       RepairOptions(rounds=2), {"back": str(ex / "lock_back.png")})
    hist = best["history"]
    assert best["round"] >= 1
    assert best["score"] < hist[0]["score"] * 0.8
    assert os.path.exists(out / "repair-report.md")
    assert os.path.exists(out / "best" / "labels_front.png")
    lock = load_labels(str(ex / "lock_back.png")) > 0
    before = load_labels(str(ex / "labels_back.png"))
    after = load_labels(str(out / "best" / "labels_back.png"))
    assert np.array_equal(before[lock], after[lock])
