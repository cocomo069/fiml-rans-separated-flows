"""The non-uniqueness table appender refuses to double a variant .

`results/nonuniqueness_table.csv` is the evidence for the non-uniqueness finding and
every consumer reads it as one row per variant. The appender used to append
blindly, so running it twice on one variant left two rows and whichever a reader
hit first won. That is how the superseded profiles10 and profiles3 rows
survived: the rebuild script moves the CSV aside before rebuilding, so the
appender itself never had to notice.

Synthetic: a two-column table in tmp_path, no case and no fields.
"""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "experiments" / "nonuniqueness" / "analyze_variant.py"
pytestmark = pytest.mark.skipif(not MODULE.exists(), reason="nonuniqueness analyze_variant.py not present")


@pytest.fixture(scope="module")
def av():
    spec = importlib.util.spec_from_file_location("e09_analyze_variant", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_first_append_writes_a_header_and_a_row(av, tmp_path):
    p = tmp_path / "table.csv"
    av.append_row(p, dict(variant="seed2", final_misfit_variant=1.977))
    rows = _rows(p)
    assert [r["variant"] for r in rows] == ["seed2"]


def test_a_second_variant_appends(av, tmp_path):
    p = tmp_path / "table.csv"
    av.append_row(p, dict(variant="seed2", final_misfit_variant=1.977))
    av.append_row(p, dict(variant="seed3", final_misfit_variant=1.991))
    assert [r["variant"] for r in _rows(p)] == ["seed2", "seed3"]


def test_the_same_variant_twice_is_refused(av, tmp_path):
    p = tmp_path / "table.csv"
    av.append_row(p, dict(variant="profiles10", final_misfit_variant=2.027))
    with pytest.raises(av.DuplicateVariantRow, match="profiles10"):
        av.append_row(p, dict(variant="profiles10", final_misfit_variant=1.5))
    assert [r["variant"] for r in _rows(p)] == ["profiles10"]
    assert _rows(p)[0]["final_misfit_variant"] == "2.027", "the refused write must not land"


def test_replace_rewrites_the_row_in_place(av, tmp_path):
    """A rerun of one variant, which is what the profiles10 and profiles3
    reruns are, replaces its row and leaves the order alone."""
    p = tmp_path / "table.csv"
    for v, m in (("seed2", 1.977), ("profiles10", 2.027), ("seed3", 1.991)):
        av.append_row(p, dict(variant=v, final_misfit_variant=m))
    av.append_row(p, dict(variant="profiles10", final_misfit_variant=1.88), replace=True)
    rows = _rows(p)
    assert [r["variant"] for r in rows] == ["seed2", "profiles10", "seed3"]
    assert rows[1]["final_misfit_variant"] == "1.88"


def test_replace_on_a_new_variant_still_appends(av, tmp_path):
    p = tmp_path / "table.csv"
    av.append_row(p, dict(variant="seed2", final_misfit_variant=1.977))
    av.append_row(p, dict(variant="ne48", final_misfit_variant=1.999), replace=True)
    assert [r["variant"] for r in _rows(p)] == ["seed2", "ne48"]
