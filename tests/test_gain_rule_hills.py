"""The hill gain rule of scripts/make_aposteriori_table.py.

`tests/test_bfs_gain_rule.py` covers the step's rule (a gain is quoted only when
the headroom clears the metric's noise floor). The hills run a different rule:
`fiml.metrics.gain_fraction`, whose denominator E_base - E_inv is SIGNED. That
sign is the whole point. Where the inversion ended up worse than the baseline on
some metric, the denominator is negative and the ratio changes sign, so a
positive-looking gain would mean the opposite of what it reads. The TBNN scorer once had
exactly that defect, where the denominator had been made
positive. Nothing pinned the property on the hill path, so this file does.

The tests are synthetic: no case, no fields, no solver.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from fiml.metrics import (gain_fraction, reatt_gain_quotable,
                          REATT_GAIN_MIN_HEADROOM, REATT_GAIN_WITHHELD)

TOOLS = Path(__file__).resolve().parents[1] / "scripts"


def _load_tool(name):
    path = TOOLS / (name + ".py")
    if not path.exists():
        pytest.skip("%s not present" % path)
    spec = importlib.util.spec_from_file_location("fiml_tool_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# the gain fraction itself
# --------------------------------------------------------------------------- #

def test_gain_fraction_spans_baseline_to_ceiling():
    # baseline 1.0, inversion (the ceiling) 0.5
    assert gain_fraction(1.0, 1.0, 0.5) == pytest.approx(0.0)    # no better than baseline
    assert gain_fraction(1.0, 0.75, 0.5) == pytest.approx(0.5)   # half way to the ceiling
    assert gain_fraction(1.0, 0.5, 0.5) == pytest.approx(1.0)    # matches the inversion
    assert gain_fraction(1.0, 0.25, 0.5) == pytest.approx(1.5)   # past the ceiling
    assert gain_fraction(1.0, 1.4, 0.5) == pytest.approx(-0.8)   # worse than baseline


def test_gain_fraction_denominator_is_signed_not_absolute():
    """The trap: when the inversion is WORSE than the baseline the headroom is
    negative, and a model that improves on the baseline must come out with a
    negative gain. Taking |headroom| would print +0.5 for the same numbers and
    read as 'recovered half the achievable improvement' when there was none to
    recover. This is that defect."""
    base, inv = 1.0, 1.5              # the inversion made this metric worse
    signed = gain_fraction(base, 0.75, inv)
    assert signed == pytest.approx(-0.5)
    assert signed < 0.0
    assert signed != pytest.approx(abs(base - 0.75) / abs(base - inv))


def test_gain_fraction_is_nan_on_zero_headroom():
    assert math.isnan(gain_fraction(1.0, 0.5, 1.0))


def test_gain_fraction_is_scale_free():
    """It is a ratio of two differences in the same units, so multiplying every
    error by a constant must not move it."""
    for k in (1e-6, 3.0, 1e4):
        assert gain_fraction(k * 1.0, k * 0.75, k * 0.5) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# the tool is wired to that one function
# --------------------------------------------------------------------------- #

def test_aposteriori_table_uses_the_shared_signed_gain():
    """The hill path must not grow a private copy of the rule. If this ever
    fails, scripts/make_aposteriori_table.py has stopped using
    fiml.metrics.gain_fraction and the sign convention is no longer pinned by
    the tests above."""
    mod = _load_tool("make_aposteriori_table")
    assert mod.gain_fraction is gain_fraction


def test_aposteriori_table_hill_entry_reproduces_the_rule():
    """Reproduce the tool's own hill arithmetic on synthetic errors: for each of
    whole, recirculation and reattachment it stores gain_<name> from the signed
    rule and reduction_<name> against the baseline alone."""
    mod = _load_tool("make_aposteriori_table")
    base = dict(E_whole=0.08, E_recirc=0.40, reatt_err=2.00)
    inv = dict(E_whole=0.04, E_recirc=0.28, reatt_err=2.20)   # reattachment got worse
    ml = dict(E_whole=0.06, E_recirc=0.34, reatt_err=1.90)
    e = dict(ml)
    for name, k in [("whole", "E_whole"), ("recirc", "E_recirc"), ("reatt", "reatt_err")]:
        e["gain_" + name] = mod.gain_fraction(base[k], e[k], inv[k])
        denom = base[k]
        e["reduction_" + name] = (denom - e[k]) / denom if denom else float("nan")
    assert e["gain_whole"] == pytest.approx(0.5)
    assert e["gain_recirc"] == pytest.approx(0.5)
    # negative headroom: the model beat the baseline and the gain is negative
    assert e["gain_reatt"] == pytest.approx(-0.5)
    assert e["reduction_reatt"] == pytest.approx(0.05)


# --------------------------------------------------------------------------- #
# the reattachment quotability rule, shared by both table tools
# --------------------------------------------------------------------------- #

def test_reatt_gain_quotable_threshold():
    assert not reatt_gain_quotable(-1.0)
    assert not reatt_gain_quotable(0.0)
    assert not reatt_gain_quotable(REATT_GAIN_MIN_HEADROOM - 1e-9)
    assert reatt_gain_quotable(REATT_GAIN_MIN_HEADROOM)
    assert reatt_gain_quotable(3.0)
    assert not reatt_gain_quotable(None)
    assert not reatt_gain_quotable(float("nan"))


def test_generalization_table_applies_the_shared_rule():
    """The point of M-4: a figure built from the comparison table and a figure
    built from the generalization table must apply the same threshold, so both
    tools read it from the same object rather than each carrying its own 0.5."""
    gen_mod = _load_tool("make_generalization_table")
    assert gen_mod.REATT_GAIN_MIN_HEADROOM is REATT_GAIN_MIN_HEADROOM
    assert gen_mod.REATT_GAIN_WITHHELD == REATT_GAIN_WITHHELD
    assert gen_mod.reatt_gain_quotable is reatt_gain_quotable


def test_no_table_tool_keeps_a_private_copy_of_the_rule():
    """scripts/make_comparison_table.py does its work at import time, so it is
    checked at the source level instead of being executed here: it must import
    the threshold and must not define one of its own."""
    import re
    for name in ("make_comparison_table", "make_generalization_table"):
        path = TOOLS / (name + ".py")
        if not path.exists():
            pytest.skip("%s not present" % path)
        src = path.read_text()
        assert re.search(r"from fiml\.metrics import[^\n]*REATT_GAIN_MIN_HEADROOM", src), \
            "%s does not import the shared threshold" % name
        assert not re.search(r"^REATT_GAIN_MIN_HEADROOM\s*=", src, re.M), \
            "%s defines its own copy of the reattachment quotability rule" % name
