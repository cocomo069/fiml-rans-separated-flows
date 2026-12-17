"""Synthetic tests for fiml.metrics._reversed_intervals.

Every reattachment number in the project comes out of this function: it turns a
wall signal into the list of reversed-flow regions, longest first, and
`primary_bubble` then quotes the longest one's end as x_reatt and the rest as
secondary regions. Until now it had no test of its own; `tests/test_metrics.py`
covers `find_sign_changes`, `separation_point` and `reattachment_length`, which
are the first-crossing functions it replaced.

The signals here are built by hand so the answer is known exactly. Samples are
spaced 0.1 apart and carry the values +1 and -1, so a sign change between two
neighbouring samples interpolates to the midpoint between them: a block of
negative samples from a to b becomes the interval (a - 0.05, b + 0.05).
"""
from __future__ import annotations

import numpy as np
import pytest

from fiml.metrics import _reversed_intervals, reversed_intervals_open

LX = 9.0
DX = 0.1


def signal(lo, hi, negatives):
    """Samples of a +1/-1 wall signal on [lo, hi] at spacing DX, negative on the
    closed x ranges in `negatives`."""
    n = int(round((hi - lo) / DX)) + 1
    x = np.round(lo + DX * np.arange(n), 10)
    s = np.ones(n)
    for a, b in negatives:
        s[(x >= a - 1e-9) & (x <= b + 1e-9)] = -1.0
    return x, s


def lengths(regions):
    return [round(b - a, 10) for a, b in regions]


# --------------------------------------------------------------------------- #
# periodic wall: which region is the primary one
# --------------------------------------------------------------------------- #

def test_longest_region_comes_first():
    x, s = signal(0.0, LX, [(2.0, 3.0), (5.0, 7.0)])
    regions = _reversed_intervals(x, s, LX)
    assert len(regions) == 2
    assert regions[0] == pytest.approx((4.95, 7.05))
    assert regions[1] == pytest.approx((1.95, 3.05))
    assert lengths(regions) == pytest.approx([2.1, 1.1])


def test_three_regions_are_ordered_longest_first():
    """The secondary list `primary_bubble` publishes is regions[1:], so the
    ordering is the whole content of that list."""
    x, s = signal(0.0, LX, [(1.0, 1.4), (3.0, 5.0), (6.0, 6.9)])
    regions = _reversed_intervals(x, s, LX)
    assert len(regions) == 3
    assert lengths(regions) == pytest.approx([2.1, 1.0, 0.5])
    assert regions[0] == pytest.approx((2.95, 5.05))
    assert regions[1] == pytest.approx((5.95, 6.95))
    assert regions[2] == pytest.approx((0.95, 1.45))


def test_no_crossings_gives_no_regions():
    x, s = signal(0.0, LX, [])
    assert _reversed_intervals(x, s, LX) == []


def test_everywhere_reversed_gives_no_regions():
    """No sign change anywhere, so there is no boundary to report. The caller
    (`primary_bubble`) turns an empty list into NaN positions and n_regions 0,
    which is the honest answer for a field with no reattachment point."""
    x, s = signal(0.0, LX, [(0.0, LX)])
    assert _reversed_intervals(x, s, LX) == []


# --------------------------------------------------------------------------- #
# periodic wall: the seam
# --------------------------------------------------------------------------- #

def test_seam_straddling_region_is_merged_and_measured_the_short_way():
    """A bubble that begins late in the domain and ends early in the next period
    appears as two half regions at the two ends of the sample list. They are one
    physical region and are merged through the seam, with the end carried past
    Lx so that x_reatt - x_sep is the true length."""
    x, s = signal(0.0, LX, [(0.0, 1.0), (4.0, 4.5), (8.0, LX)])
    regions = _reversed_intervals(x, s, LX)
    assert len(regions) == 2, "the two halves at the ends are one region, not two"
    a, b = regions[0]
    assert (a, b) == pytest.approx((7.95, 10.05))
    assert b > LX, "the merged region's end must be carried past the seam"
    assert b - a == pytest.approx(2.1)
    assert regions[1] == pytest.approx((3.95, 4.55))


def test_seam_merge_can_be_the_secondary_region():
    """Merging is about topology, not about which region wins: an interior
    region longer than the merged pair still comes first."""
    x, s = signal(0.0, LX, [(0.0, 0.5), (3.0, 5.0), (8.5, LX)])
    regions = _reversed_intervals(x, s, LX)
    assert len(regions) == 2
    assert regions[0] == pytest.approx((2.95, 5.05))          # length 2.1
    assert regions[1] == pytest.approx((8.45, 9.55))          # length 1.1, merged
    assert regions[1][1] > LX


def test_half_a_seam_region_is_closed_at_the_domain_edge():
    """Reversed at the first sample and nowhere near the last: there is no
    second half to merge with, so the region is closed at the start of the
    sample list rather than silently dropped."""
    x, s = signal(0.0, LX, [(0.0, 1.0)])
    regions = _reversed_intervals(x, s, LX)
    assert len(regions) == 1
    assert regions[0][0] == pytest.approx(x[0])
    assert regions[0][1] == pytest.approx(1.05)

    x, s = signal(0.0, LX, [(8.0, LX)])
    regions = _reversed_intervals(x, s, LX)
    assert len(regions) == 1
    assert regions[0][0] == pytest.approx(7.95)
    assert regions[0][1] == pytest.approx(x[-1])


# --------------------------------------------------------------------------- #
# non-periodic wall: the step
# --------------------------------------------------------------------------- #

def test_step_path_ignores_upstream_and_open_ended_regions():
    """With periodic=False the intervals are those of `reversed_intervals_open`
    downstream of xmin, longest first: a reversed patch upstream of the step
    edge is not a bubble of this flow, and a region still reversed at the last
    sample has no reattachment point to report."""
    x, s = signal(-1.0, 10.0, [(-0.8, -0.4), (1.0, 2.0), (4.0, 7.0), (9.5, 10.0)])
    regions = _reversed_intervals(x, s, LX, periodic=False, xmin=0.0)
    assert len(regions) == 2
    assert regions[0] == pytest.approx((3.95, 7.05))
    assert regions[1] == pytest.approx((0.95, 2.05))
    assert all(a >= 0.0 for a, _ in regions)


def test_step_path_does_not_merge_across_the_ends():
    """The same signal that merges on a periodic wall must not merge on the
    step: the two ends of the step's lower wall are not the same place."""
    x, s = signal(0.0, LX, [(0.0, 1.0), (8.0, LX)])
    per = _reversed_intervals(x, s, LX, periodic=True)
    npr = _reversed_intervals(x, s, LX, periodic=False, xmin=0.0)
    assert len(per) == 1 and per[0][1] > LX
    # open at the last sample, so only the region at the start is closed
    assert len(npr) == 1
    assert npr[0] == pytest.approx((0.0, 1.05))


def test_step_path_region_open_at_xmin_starts_at_xmin():
    x, s = signal(0.0, 6.0, [(0.0, 1.0), (3.0, 3.5)])
    regions = _reversed_intervals(x, s, LX, periodic=False, xmin=0.0)
    assert regions[0] == pytest.approx((0.0, 1.05))
    assert regions[1] == pytest.approx((2.95, 3.55))


def test_step_path_matches_reversed_intervals_open_up_to_ordering():
    """The step branch adds nothing to `reversed_intervals_open` except the
    sort, so it must return the same set of intervals."""
    x, s = signal(0.0, 10.0, [(1.0, 2.0), (4.0, 7.0)])
    ivals, _ = reversed_intervals_open(x, s, 0.0)
    regions = _reversed_intervals(x, s, LX, periodic=False, xmin=0.0)
    assert sorted(map(tuple, regions)) == sorted(map(tuple, ivals))
    assert [round(b - a, 10) for a, b in regions] == sorted(
        [round(b - a, 10) for a, b in ivals], reverse=True)
