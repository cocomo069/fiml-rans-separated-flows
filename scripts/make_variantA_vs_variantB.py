#!/usr/bin/env python3
"""Variant A against variant B, a posteriori: results/variantA_vs_variantB.{md,json}.

    python scripts/make_variantA_vs_variantB.py

One row per case, injection mode and metric, holding each variant's gain in
percentage points and the last-8-snapshot band in points beside it (measured
inside one uninterrupted run), plus the difference. The table was previously produced by an ad hoc
script that left no file behind; this is that table with its rules made explicit
and shared with the other two table tools, so the three cannot drift apart.

Rules:
  Hills: gain fractions come from the a posteriori record (whole-field E_U,
    recirculation E_U, reattachment error). The reattachment row carries the
    project's single quotability rule, fiml.metrics.REATT_GAIN_MIN_HEADROOM,
    the same object scripts/make_comparison_table.py and
    scripts/make_generalization_table.py apply: below 0.5 h of headroom the gain
    is withheld rather than printed. The headroom is a property of the case, so
    it is the same for both variants and a row is withheld for both or neither.
  Step: the headroom rule, already applied inside the
    record by fiml.bfs.gain_with_headroom; its label is printed verbatim.
  Rows named in APOST_A_LONG_ROWS take their variant-A gain AND band from a
    longer rerun. The 3000-iteration variant-A PH-a05 coupled run is still
    moving (bands 32.3, 81.9 and 20.6 points), so the project's own rule does
    not allow it to be quoted as a point value; the 6000-iteration rerun
    supplies that row, and every row records the iteration it was scored at.

Inputs, each overridable by environment variable:
  APOST_B, STEADY_B          experiments/aposteriori/
  APOST_A, STEADY_A          experiments/aposteriori_variant_a/
  APOST_A_LONG, STEADY_A_LONG  experiments/aposteriori_variant_a_ph-a05_6000/
  APOST_A_LONG_ROWS          "PH-a05:coupled"
  OUT_MD                     results/variantA_vs_variantB.md
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

R = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(R / "src"))

from fiml.metrics import (REATT_GAIN_MIN_HEADROOM, REATT_GAIN_WITHHELD,  # noqa: E402
                          reatt_gain_quotable)

CASES = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15", "PH-Re10595", "BFS"]
MODES = ["coupled", "frozen300"]
# (metric label, gain key in the record, band key in the steadiness row)
HILL_METRICS = [("E_U whole", "gain_whole", "gainpts_E_whole"),
                ("E_U recirc", "gain_recirc", "gainpts_E_recirc"),
                ("reattachment", "gain_reatt", "gainpts_reatt")]
STEP_METRICS = [("E_prof", "gain_E_prof", "gainpts_E_prof"),
                ("E_prof_low", "gain_E_prof_low", "gainpts_E_prof_low"),
                ("x_r_error", "gain_x_r_error", "gainpts_x_r_error"),
                ("E_cf", "gain_E_cf", "gainpts_E_cf")]
FLAG_DROP_POINTS = 5.0          # frozen300 whole-field gain drop that earns a FLAG
NAN = float("nan")


def _p(var, default):
    return Path(os.environ.get(var, str(default)))


def _records(path):
    return {r["case"]: r for r in json.loads(Path(path).read_text())}


def _steady(path):
    p = Path(path)
    if not p.exists():
        return {}
    return {(r["case"], r["mode"]): r for r in json.loads(p.read_text())}


def _band(steady, case, mode, key):
    r = steady.get((case, mode)) or {}
    v = r.get(key)
    return None if v is None else float(v)


def hill_row(case, mode, metric, gkey, bkey, rec_b, rec_a, st_b, st_a, ft_b, ft_a,
             sb_key, sa_key):
    """One (case, mode, metric) row on a hill."""
    mb = rec_b["ml"].get(mode, {})
    ma = rec_a["ml"].get(mode, {})
    gb = mb.get(gkey)
    ga = ma.get(gkey)
    quoted_b = quoted_a = None
    if metric == "reattachment":
        # the same headroom for both variants: the baseline and the inverted
        # ceiling belong to the case, not to the network
        ht = rec_b["baseline"]["reatt_err"] - rec_b["inversion"]["reatt_err"]
        if not reatt_gain_quotable(ht):
            quoted_b = quoted_a = REATT_GAIN_WITHHELD
            gb = ga = None
    row = dict(case=case, mode=mode, metric=metric,
               gain_B_pts=(None if gb is None else 100.0 * float(gb)),
               band_B_pts=_band(st_b, case, mode, bkey),
               gain_A_pts=(None if ga is None else 100.0 * float(ga)),
               band_A_pts=_band(st_a, case, mode, bkey),
               quoted_B=quoted_b, quoted_A=quoted_a,
               final_time_B=ft_b, final_time_A=ft_a)
    row["A_minus_B_pts"] = (None if (row["gain_A_pts"] is None or row["gain_B_pts"] is None)
                            else row["gain_A_pts"] - row["gain_B_pts"])
    return row


def step_row(case, mode, metric, gkey, bkey, rec_b, rec_a, st_b, st_a, ft_b, ft_a):
    mb = rec_b["ml"].get(mode, {})
    ma = rec_a["ml"].get(mode, {})
    gob = mb.get(gkey) or {}
    goa = ma.get(gkey) or {}
    gb = gob.get("gain") if gob.get("meaningful") else None
    ga = goa.get("gain") if goa.get("meaningful") else None
    row = dict(case=case, mode=mode, metric=metric,
               gain_B_pts=(None if gb is None else 100.0 * float(gb)),
               band_B_pts=_band(st_b, case, mode, bkey),
               gain_A_pts=(None if ga is None else 100.0 * float(ga)),
               band_A_pts=_band(st_a, case, mode, bkey),
               quoted_B=gob.get("label"), quoted_A=goa.get("label"),
               final_time_B=ft_b, final_time_A=ft_a)
    row["A_minus_B_pts"] = (None if (row["gain_A_pts"] is None or row["gain_B_pts"] is None)
                            else row["gain_A_pts"] - row["gain_B_pts"])
    return row


def main():
    ap_b = _p("APOST_B", R / "experiments" / "aposteriori" / "aposteriori_results.json")
    st_b_p = _p("STEADY_B", ap_b.parent / "steadiness_results.json")
    ap_a = _p("APOST_A", R / "experiments" / "aposteriori_variant_a" / "aposteriori_results.json")
    st_a_p = _p("STEADY_A", ap_a.parent / "steadiness_results.json")
    ap_l = _p("APOST_A_LONG", R / "experiments" / "aposteriori_variant_a_ph-a05_6000" / "aposteriori_results.json")
    st_l_p = _p("STEADY_A_LONG", ap_l.parent / "steadiness_results.json")

    rec_b, rec_a = _records(ap_b), _records(ap_a)
    st_b, st_a = _steady(st_b_p), _steady(st_a_p)
    rec_l = _records(ap_l) if ap_l.exists() else {}
    st_l = _steady(st_l_p)

    overrides, override_notes = {}, []
    for spec in os.environ.get("APOST_A_LONG_ROWS", "PH-a05:coupled").split():
        case, _, mode = spec.partition(":")
        if case not in rec_l:
            override_notes.append(dict(case=case, mode=mode, applied=False,
                                       reason="case not in %s" % ap_l))
            continue
        for block in ("baseline", "inversion"):
            for k, v in rec_a[case][block].items():
                w = rec_l[case][block].get(k)
                if isinstance(v, (int, float)) and isinstance(w, (int, float)) \
                        and not (math.isnan(float(v)) and math.isnan(float(w))) \
                        and abs(float(v) - float(w)) > 1e-9:
                    raise SystemExit("superseding record does not match on %s %s.%s: %r against %r"
                                     % (case, block, k, v, w))
        overrides[(case, mode)] = True
        override_notes.append(dict(
            case=case, mode=mode, applied=True, source=str(ap_l.relative_to(R)),
            superseded_final_time=rec_a[case]["ml"][mode].get("final_time"),
            final_time=rec_l[case]["ml"][mode].get("final_time"),
            reason="the superseded run is not steady at its stopping point, so its "
                   "gains are not point values under the project's own rule"))

    rows = []
    for case in CASES:
        if case not in rec_b or case not in rec_a:
            continue
        for mode in MODES:
            use_l = overrides.get((case, mode), False)
            ra = rec_l[case] if use_l else rec_a[case]
            sa = st_l if use_l else st_a
            ft_b = (rec_b[case]["ml"].get(mode) or {}).get("final_time")
            ft_a = (ra["ml"].get(mode) or {}).get("final_time")
            if rec_b[case].get("geometry") == "bfs":
                for metric, gkey, bkey in STEP_METRICS:
                    rows.append(step_row(case, mode, metric, gkey, bkey,
                                         rec_b[case], ra, st_b, sa, ft_b, ft_a))
            else:
                for metric, gkey, bkey in HILL_METRICS:
                    rows.append(hill_row(case, mode, metric, gkey, bkey,
                                         rec_b[case], ra, st_b, sa, ft_b, ft_a,
                                         None, None))

    flagged = sorted({r["case"] for r in rows
                      if r["mode"] == "frozen300" and r["metric"] == "E_U whole"
                      and r["A_minus_B_pts"] is not None
                      and r["A_minus_B_pts"] < -FLAG_DROP_POINTS})

    def gcell(row, side):
        q = row["quoted_" + side]
        g = row["gain_%s_pts" % side]
        if g is None:
            return q or "not scored"
        if row["case"] == "BFS":
            return q or "%.1f %%" % g
        return "%.1f" % g

    def dcell(row):
        if row["A_minus_B_pts"] is None:
            return "n/a"
        s = "%.1f" % row["A_minus_B_pts"]
        if (row["mode"] == "frozen300" and row["metric"] == "E_U whole"
                and row["case"] in flagged):
            s += " FLAG"
        return s

    def bcell(v):
        return "" if v is None else "%.2f" % v

    lines = ["# Variant A against variant B, a posteriori", "",
             "Gains in percentage points; bands are the last-8-snapshot spreads in points "
             "(measured inside one run).", "",
             "Reattachment gains on the hills follow the project's single quotability rule "
             "(fiml.metrics.REATT_GAIN_MIN_HEADROOM, %.1f h of headroom), the same rule the "
             "comparison and generalization tables apply, so a figure built from any of the "
             "three agrees with the others." % REATT_GAIN_MIN_HEADROOM, ""]
    applied = [n for n in override_notes if n.get("applied")]
    if applied:
        lines.append("Rows read from a longer variant-A rerun, because the standard run is not "
                     "steady at its stopping point:")
        lines.append("")
        for n in applied:
            lines.append("- %s %s: variant A at %s iterations (%s), not %s."
                         % (n["case"], n["mode"], n["final_time"], n["source"],
                            n["superseded_final_time"]))
        lines.append("")
    lines += ["| case | mode | metric | B gain | B band | A gain | A band | A - B | B iters | A iters |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (r["case"], r["mode"], r["metric"], gcell(r, "B"), bcell(r["band_B_pts"]),
                        gcell(r, "A"), bcell(r["band_A_pts"]), dcell(r),
                        r["final_time_B"] or "", r["final_time_A"] or ""))
    lines += ["", "Flagged hills (frozen300 whole-field gain drop above %.0f points): %r"
              % (FLAG_DROP_POINTS, flagged), ""]
    md = "\n".join(lines) + "\n"

    out_md = _p("OUT_MD", R / "results" / "variantA_vs_variantB.md")
    out_json = out_md.with_suffix(".json")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for p in (out_md, out_json):
        if p.exists():
            shutil.copy(p, str(p) + ".bak_" + stamp)

    payload = dict(
        rows=rows, flagged=flagged,
        generated=datetime.now().isoformat(timespec="seconds"),
        sources=dict(variant_B=str(ap_b.relative_to(R)), variant_B_steadiness=str(st_b_p.relative_to(R)),
                     variant_A=str(ap_a.relative_to(R)), variant_A_steadiness=str(st_a_p.relative_to(R)),
                     variant_A_long=(str(ap_l.relative_to(R)) if ap_l.exists() else None)),
        row_overrides=override_notes,
        reattachment_gain_rule=dict(
            min_headroom_h=REATT_GAIN_MIN_HEADROOM,
            source="fiml.metrics.REATT_GAIN_MIN_HEADROOM, shared with the comparison and "
                   "generalization tables",
            withheld_label=REATT_GAIN_WITHHELD))

    for path, text in ((out_md, md), (out_json, json.dumps(payload, indent=2))):
        tmp = path.with_name(path.name + ".tmp_write")
        tmp.write_text(text)
        tmp.replace(path)
    print(md)
    print("wrote %s and %s (%d rows)" % (out_md, out_json, len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
