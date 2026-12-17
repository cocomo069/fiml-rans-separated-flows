#!/usr/bin/env python3
"""Assemble the generalization table.

    python scripts/make_generalization_table.py

Inputs (each overridable by environment variable, missing inputs are reported
and their rows left out, never invented):
  APOST_B       variant-B a posteriori results, space separated list
                (default experiments/aposteriori/aposteriori_results.json)
  APOST_A       variant-A a posteriori results
                (default experiments/aposteriori_variant_a/aposteriori_results.json)
  APOST_A_LONG  longer variant-A reruns that supersede individual rows of APOST_A
                (default experiments/aposteriori_variant_a_ph-a05_6000/aposteriori_results.json)
  APOST_A_LONG_ROWS  which rows they supersede, "case:mode" separated by spaces
                (default "PH-a05:coupled")
  OVERLAP       results/feature_overlap.json
  BFS_RESULTS   experiments/campaign/BFS_results.json
  OUT_CSV       results/generalization_table.csv  (a .json sidecar is written beside it)

One row per variant, case and injection mode. Roles: in variant B the hills
PH-a08, PH-a10, PH-a15 are training cases, PH-a12 is held out (interpolation),
PH-a05 held out (slope extrapolation), PH-Re10595 held out (Reynolds number), BFS
held out (geometry); in variant A the step is a training case.

Primary field metric: whole-field E_U on the hills, E_prof on the step. Gains on
the step carry the headroom rule (quoted only above the
metric's resolution). Reattachment gains carry the project's single quotability
rule, `fiml.metrics.REATT_GAIN_MIN_HEADROOM`, the same object
scripts/make_comparison_table.py applies: on the hills a reattachment gain is
printed only when the reattachment headroom reaches 0.5 h, and is withheld
otherwise, so a figure built from this table cannot disagree with a figure built
from the comparison table. `headroom_reatt` carries the headroom the rule was
applied to and `reatt_gain_raw` is the numeric gain, NaN wherever it is withheld.

`final_time` records the iteration each row was scored at. Rows named in
APOST_A_LONG_ROWS are read from the longer rerun instead of the standard record:
the 3000-iteration variant-A PH-a05 coupled run is still moving (steadiness
bands 32.3, 81.9 and 20.6 points of gain fraction), so the project's own rule
does not allow it to be quoted as a point value and the 6000-iteration rerun
supplies that row. The baseline and inversion of a superseding record are
checked against the record it supersedes before its row is used.

`ood_cloud` names the training cloud the out-of-distribution fractions were
measured against. There is only one cloud: the variant-B training cases. The
variant-A rows therefore carry variant-B distances, which is why the variant-A
step row can read role "train" and still show a large OOD fraction.

The OOD-versus-gain correlation over the variant-B test cases, frozen300,
is a Spearman rank correlation on the primary field gain, flagged as mixing
metrics, with D_U as the second column when every test case carries it (the hill
records do not, so it is reported as not computed until they do).
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

R = Path(os.environ.get("FIML_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(R / "src"))

from fiml.metrics import (REATT_GAIN_MIN_HEADROOM, REATT_GAIN_WITHHELD,  # noqa: E402
                          reatt_gain_quotable)

NAN = float("nan")
OOD_CLOUD_B = "variant B training cloud (PH-a08, PH-a10, PH-a15)"
OOD_CLOUD_A = (OOD_CLOUD_B + "; not variant A's own training set, "
               "which also holds the step window")
TRAIN_B = ["PH-a08", "PH-a10", "PH-a15"]
ROLES_B = {"PH-a08": "train", "PH-a10": "train", "PH-a15": "train",
           "PH-a12": "held out, interpolation", "PH-a05": "held out, slope extrapolation",
           "PH-Re10595": "held out, Reynolds number", "BFS": "held out, geometry"}
CAPTION = ("Generalization of the learned closure. Hill rows use whole-field E_U against DNS/LES; "
           "step rows use E_prof against the Driver and Seegmiller profiles (points, not volume; "
           "observed subset, not the whole field; experiment, not DNS), so field errors are not "
           "comparable across the two geometries. Reattachment errors are in h on the hills and "
           "in H on the step. Comparable: OOD fractions (same features, cloud and threshold), "
           "region counts, gain fractions as dimensionless ratios, D_U. Reattachment gains "
           "follow one project-wide rule: withheld on the hills below %.1f h of headroom."
           % REATT_GAIN_MIN_HEADROOM)


def _paths(var, default):
    return [Path(p) for p in os.environ.get(var, str(default)).split()]


def _load_results(paths, missing):
    out = {}
    for p in paths:
        if not p.exists():
            missing.append(str(p))
            continue
        for r in json.loads(p.read_text()):
            out[r["case"]] = r
    return out


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x


def _same_case_basis(a, b, case):
    """A superseding record must be the same case scored against the same
    baseline and the same inversion, otherwise its row is not comparable with
    the rows around it."""
    bad = []
    for block in ("baseline", "inversion"):
        for k, v in (a.get(block) or {}).items():
            w = (b.get(block) or {}).get(k)
            if isinstance(v, (int, float)) and isinstance(w, (int, float)):
                if not (math.isnan(float(v)) and math.isnan(float(w))) and abs(float(v) - float(w)) > 1e-9:
                    bad.append("%s %s.%s: %r against %r" % (case, block, k, v, w))
    return bad


def rows_for(variant, results, overlap, overrides=None, notes=None):
    overrides = overrides or {}
    rows = []
    for case, r in results.items():
        role = ROLES_B.get(case, "unknown")
        if variant == "A" and case == "BFS":
            role = "train"
        is_bfs = r.get("geometry") == "bfs"
        held = (overlap or {}).get("held_out", {}).get(case) or {}
        loco = (overlap or {}).get("leave_one_case_out", {}).get(case) or {}
        oo = held or loco
        for mode in ("coupled", "frozen300"):
            rec, src = overrides.get((variant, case, mode), (r, None))
            if src is not None:
                bad = _same_case_basis(r, rec, case)
                if bad:
                    raise SystemExit("superseding record does not match: " + "; ".join(bad))
                if notes is not None:
                    notes.append(dict(variant=variant, case=case, mode=mode, source=src,
                                      superseded_final_time=(r["ml"].get(mode) or {}).get("final_time"),
                                      final_time=(rec["ml"].get(mode) or {}).get("final_time")))
            m = rec["ml"].get(mode, {})
            ok = m.get("status") == "ok"
            row = dict(variant=variant, case=case, role=role, mode=mode, status=m.get("status", "missing"),
                       final_time=m.get("final_time"),
                       ood_cloud=(OOD_CLOUD_A if variant == "A" else OOD_CLOUD_B) if oo else None)
            if is_bfs:
                k = "E_prof"
                b, i = rec["baseline"][k], rec["inversion"][k]
                g = m.get("gain_E_prof", {}) if ok else {}
                gx = m.get("gain_x_r_error", {}) if ok else {}
                row.update(primary_metric="E_prof", E_base=b, E_inv=i, E_ml=m.get(k) if ok else None,
                           headroom=b - i, resolution=rec["resolution"][k],
                           gain_raw=g.get("gain"), gain_quoted=g.get("label"),
                           gain_raw_not_meaningful=g.get("gain_raw_not_meaningful"),
                           gain_meaningful=g.get("meaningful"),
                           secondary_metric="E_prof_low",
                           secondary_gain=(m.get("gain_E_prof_low", {}).get("label") if ok else None),
                           reatt_error_base=rec["baseline"]["x_r_error"], reatt_error_inv=rec["inversion"]["x_r_error"],
                           reatt_error_ml=m.get("x_r_error") if ok else None,
                           headroom_reatt=rec["baseline"]["x_r_error"] - rec["inversion"]["x_r_error"],
                           reatt_gain=(gx.get("label") if ok else None),
                           reatt_gain_raw=(gx.get("gain") if ok else None),
                           E_cf_gain=(m.get("gain_E_cf", {}).get("label") if ok else None),
                           n_regions_ml=m.get("n_regions") if ok else None,
                           D_U=m.get("D_U_window") if ok else None,
                           ood_fraction_cells=oo.get("ood_fraction_cells"),
                           ood_scope="window",
                           ood_fraction_whole_domain=(oo.get("whole_domain") or {}).get("ood_fraction_cells"))
            else:
                b, i = rec["baseline"]["E_whole"], rec["inversion"]["E_whole"]
                # one project-wide reattachment quotability rule (see fiml.metrics)
                ht = rec["baseline"]["reatt_err"] - rec["inversion"]["reatt_err"]
                quotable = reatt_gain_quotable(ht)
                row.update(primary_metric="E_U whole", E_base=b, E_inv=i, E_ml=m.get("E_whole") if ok else None,
                           headroom=b - i, resolution=None,
                           gain_raw=m.get("gain_whole") if ok else None,
                           gain_quoted=("%.1f %%" % (100 * m["gain_whole"])) if ok else None,
                           secondary_metric="E_U recirculation",
                           secondary_gain=("%.1f %%" % (100 * m["gain_recirc"])) if ok else None,
                           reatt_error_base=rec["baseline"]["reatt_err"], reatt_error_inv=rec["inversion"]["reatt_err"],
                           reatt_error_ml=m.get("reatt_err") if ok else None,
                           headroom_reatt=ht,
                           reatt_gain=(("%.1f %%" % (100 * m["gain_reatt"])) if quotable
                                       else REATT_GAIN_WITHHELD) if ok else None,
                           reatt_gain_raw=(float(m["gain_reatt"]) if quotable else NAN) if ok else None,
                           E_cf_gain=None, n_regions_ml=m.get("n_regions") if ok else None,
                           D_U=m.get("D_U") if ok else None,
                           ood_fraction_cells=oo.get("ood_fraction_cells"),
                           ood_scope="whole domain" if held else ("LOCO" if loco else None),
                           ood_fraction_whole_domain=None)
            rows.append(row)
    return rows


def spearman(x, y):
    from scipy.stats import spearmanr
    rho, p = spearmanr(x, y)
    return dict(spearman_rho=float(rho), p=float(p), n=len(x))


def main():
    missing = []
    res_b = _load_results(_paths("APOST_B", R / "experiments" / "aposteriori" / "aposteriori_results.json"), missing)
    res_a = _load_results(_paths("APOST_A", R / "experiments" / "aposteriori_variant_a" / "aposteriori_results.json"), missing)
    ov_path = Path(os.environ.get("OVERLAP", str(R / "results" / "feature_overlap.json")))
    overlap = json.loads(ov_path.read_text()) if ov_path.exists() else None
    if overlap is None:
        missing.append(str(ov_path))
    bfs_path = Path(os.environ.get("BFS_RESULTS", str(R / "experiments" / "campaign" / "BFS_results.json")))
    bfs_inv = json.loads(bfs_path.read_text()) if bfs_path.exists() else None
    if bfs_inv is None:
        missing.append(str(bfs_path))

    # M-3: individual variant-A rows read from a longer rerun
    long_paths = _paths("APOST_A_LONG",
                        R / "experiments" / "aposteriori_variant_a_ph-a05_6000" / "aposteriori_results.json")
    res_a_long = _load_results([p for p in long_paths if p.exists()], [])
    for p in long_paths:
        if not p.exists():
            missing.append(str(p))
    overrides = {}
    for spec in os.environ.get("APOST_A_LONG_ROWS", "PH-a05:coupled").split():
        case, _, mode = spec.partition(":")
        if case in res_a_long:
            overrides[("A", case, mode)] = (res_a_long[case],
                                            str(long_paths[0].relative_to(R)) if long_paths else spec)
        else:
            missing.append("superseding row %s (case not in APOST_A_LONG)" % spec)

    override_notes = []
    rows = rows_for("B", res_b, overlap) + rows_for("A", res_a, overlap, overrides, override_notes)
    tests = [r for r in rows if r["variant"] == "B" and r["mode"] == "frozen300"
             and r["role"].startswith("held out") and r["status"] == "ok"]
    corr = dict(cases=[r["case"] for r in tests])
    # step gains are NaN unless their headroom exceeds the resolution:
    # such cases are excluded from the correlation and listed
    pts = [(r["ood_fraction_cells"], r["gain_raw"]) for r in tests
           if r["ood_fraction_cells"] is not None and r["gain_raw"] is not None
           and math.isfinite(_f(r["gain_raw"]))]
    corr["n_used"] = len(pts)
    corr["excluded"] = [dict(case=r["case"], reason=("no OOD fraction" if r["ood_fraction_cells"] is None else
                                                     "gain not quotable (NaN: headroom negative or at or below "
                                                     "the resolution) or not scored"))
                        for r in tests
                        if not (r["ood_fraction_cells"] is not None and r["gain_raw"] is not None
                                and math.isfinite(_f(r["gain_raw"])))]
    if len(pts) >= 3:
        corr["primary_field_gain"] = spearman([p[0] for p in pts], [p[1] for p in pts])
        if any(r["primary_metric"] == "E_prof" for r in tests):
            corr["flag"] = "mixes metrics: E_U whole on hills, E_prof on the step"
    else:
        corr["primary_field_gain"] = "not computed: %d test cases with OOD and gain" % len(pts)
    dpts = [(r["ood_fraction_cells"], r["D_U"]) for r in tests if r["D_U"] is not None]
    if len(dpts) == len(tests) and len(dpts) >= 3:
        corr["D_U"] = spearman([p[0] for p in dpts], [p[1] for p in dpts])
    else:
        corr["D_U"] = "not computed: D_U present for %d of %d test cases" % (len(dpts), len(tests))

    out_csv = Path(os.environ.get("OUT_CSV", str(R / "results" / "generalization_table.csv")))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["variant", "case", "role", "mode", "status", "final_time", "primary_metric",
              "E_base", "E_inv", "E_ml",
              "headroom", "resolution", "gain_raw", "gain_quoted", "gain_raw_not_meaningful", "gain_meaningful","secondary_metric", "secondary_gain",
              "reatt_error_base", "reatt_error_inv", "reatt_error_ml", "headroom_reatt",
              "reatt_gain", "reatt_gain_raw", "E_cf_gain",
              "n_regions_ml", "D_U", "ood_fraction_cells", "ood_scope", "ood_cloud",
              "ood_fraction_whole_domain"]
    tmp = out_csv.with_name(out_csv.name + ".tmp_write")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out_csv)
    side = dict(caption=CAPTION, correlation=corr, missing_inputs=missing, n_rows=len(rows),
                reattachment_gain_rule=dict(
                    min_headroom_h=REATT_GAIN_MIN_HEADROOM,
                    source="fiml.metrics.REATT_GAIN_MIN_HEADROOM, shared with scripts/make_comparison_table.py",
                    withheld_label=REATT_GAIN_WITHHELD),
                ood_cloud=dict(B=OOD_CLOUD_B, A=OOD_CLOUD_A),
                row_overrides=override_notes,
                bfs_inversion=(dict(stop_reason=bfs_inv["eki"]["stop_reason"],
                                    misfit_history=bfs_inv["eki"]["misfit_history"],
                                    caps=bfs_inv.get("caps")) if bfs_inv else None))
    out_json = out_csv.with_suffix(".json")
    tmpj = out_json.with_name(out_json.name + ".tmp_write")
    tmpj.write_text(json.dumps(side, indent=2))
    tmpj.replace(out_json)
    print("wrote %s (%d rows)" % (out_csv, len(rows)))
    print(json.dumps(side, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
