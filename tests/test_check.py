import os

import pytest

from gcode_toolpath_check.check import CheckOptions, check
from gcode_toolpath_check.design import Design
from gcode_toolpath_check.synth import OFFSET, write_example


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    out = tmp_path_factory.mktemp("example")
    write_example(str(out))
    return out


def test_check_finds_problems(example, tmp_path):
    opt = CheckOptions(offset=OFFSET, exclude_types=("Ironing",))
    res = check(str(example / "example.gcode"), Design.from_dir(str(example / "masks")), opt, str(tmp_path))
    s = res.summary()
    # seven 0.3 mm dots + the 0.3 mm counter on the front, one dot outside and one inside the lock on the back
    assert s["dropped_count"] >= 9 * 2
    dots = [d for d in res.dropped if d["tool"] == 3 and abs(d["y_mm"] - 14.2) < 0.2]
    assert len({d["x_mm"] for d in dots}) == 7
    assert all(abs(d["area_mm2"] - 0.09) < 1e-6 for d in dots)
    assert s["thin_length_mm"] > 10
    assert not any(ty == "Ironing" for (_, _, ty) in res.thin_by_type)
    assert res.stats["excluded_mm"]["Ironing"] > 0
    assert res.stats["tool_changes"] > 0
    assert s["outside_mm"] == 0
    for name in ("report.md", "result.json", "contact-sheet.png", "layer-01-z0.20.png"):
        assert os.path.exists(tmp_path / name)
    text = (tmp_path / "report.md").read_text()
    assert "Dropped details" in text and "Very thin extrusions" in text


def test_auto_alignment_close_to_true_offset(example):
    opt = CheckOptions(exclude_types=("Ironing",), images=False)
    res = check(str(example / "example.gcode"), Design.from_dir(str(example / "masks")), opt)
    assert abs(res.offset[0] - OFFSET[0]) < 0.15
    assert abs(res.offset[1] - OFFSET[1]) < 0.15


def test_ironing_counts_as_thin_unless_excluded(example):
    opt = CheckOptions(offset=OFFSET, images=False)
    res = check(str(example / "example.gcode"), Design.from_dir(str(example / "masks")), opt)
    assert any(ty == "Ironing" for (_, _, ty) in res.thin_by_type)


def test_clean_design_has_no_dropped_details(tmp_path):
    write_example(str(tmp_path), fixed=True)
    opt = CheckOptions(offset=OFFSET, exclude_types=("Ironing",), images=False)
    res = check(str(tmp_path / "example.gcode"), Design.from_dir(str(tmp_path / "masks")), opt)
    assert res.summary()["dropped_count"] == 0


def test_wrong_offset_shows_overflow(example):
    opt = CheckOptions(offset=(OFFSET[0] + 0.5, OFFSET[1]), exclude_types=("Ironing",), images=False)
    res = check(str(example / "example.gcode"), Design.from_dir(str(example / "masks")), opt)
    good = check(str(example / "example.gcode"), Design.from_dir(str(example / "masks")),
                 CheckOptions(offset=OFFSET, exclude_types=("Ironing",), images=False))
    assert res.summary()["overflow_mm2"] > good.summary()["overflow_mm2"] + 1
