#!/usr/bin/env python3
"""tbnn_apriori.py: a priori tables for the TBNN, and the frozen anisotropy files.

    python -u scripts/tbnn_apriori.py                    # five hills and PH-Re10595, results/weights/tbnn_2d.txt

Per case with a converged SST baseline:
  * b_TBNN evaluated once on the baseline (before and after the realizability box) and written as
    <bfrozen-root>/<case>/bTBNN0/bFrozen (the frozen0 column);
  * where reference/TauDNS exists: b_DNS written as <bfrozen-root>/<case>/bDNS/bFrozen (the ceiling;
    excluded cells carry b = 0, isotropic), and RMSE per component (cell and volume
    weighted), R^2 and Frobenius RMSE for b_SST, b_TBNN raw and b_TBNN on the shear-layer, recirculation and wall regions,
    every number with its cell count, and the gain 1 - RMSE(b_TBNN)/RMSE(b_SST);
  * diagnostics: invariant-clip and realizability-clip fractions, and the fraction of cells whose
    standardised invariants lie outside the training range (from results/tbnn_training.json).
Writes results/tbnn_apriori.json and results/tbnn_apriori.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from fiml import tbnn  # noqa: E402
from fiml.io import read_field  # noqa: E402

COMPS = {"xx": 0, "xy": 1, "yy": 3, "zz": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(tbnn.ALL_HILLS) + ["PH-Re10595"])
    ap.add_argument("--time", action="append", default=[], help="CASE=TIME")
    ap.add_argument("--weights", default=str(R / "results" / "weights" / "tbnn_2d.txt"))
    ap.add_argument("--training-json", default=str(R / "results" / "tbnn_training.json"))
    ap.add_argument("--sst-case-template", default=str(R / "cases" / "periodic_hills" / "{case}_SST"))
    ap.add_argument("--dns-case-template", default=str(R / "cases" / "periodic_hills" / "{case}"))
    ap.add_argument("--ywall-template", default=str(R / "experiments" / "campaign" / "runs" / "{case}" / "frozen" / "2000" / "yWall"))
    ap.add_argument("--bfrozen-root", default=str(R / "runs" / "tbnn_runs" / "bfrozen"))
    ap.add_argument("--out-json", default=str(R / "results" / "tbnn_apriori.json"))
    a = ap.parse_args()
    time_of = dict(t.split("=", 1) for t in a.time)

    w = tbnn.read_tbnn_weights(a.weights)
    xr = None
    tj = Path(a.training_json)
    if tj.exists():
        rng = json.loads(tj.read_text()).get("training_input_range")
        if rng:
            xr = (np.array(rng["x_min"]), np.array(rng["x_max"]))
    results = {}
    for case in a.cases:
        sst = Path(a.sst_case_template.format(case=case))
        rec = dict(sst_case=str(sst))
        try:
            t = time_of.get(case) or tbnn.latest_time(sst)
        except Exception as exc:  # noqa: BLE001
            t = None
            rec["status"] = f"no SST case: {exc}"
        if t is None or str(t) == "0":
            rec.setdefault("status", "no SST baseline solution")
            results[case] = rec
            print(f"{case}: {rec['status']}")
            continue
        st = tbnn.sst_state(sst, t)
        n = st["n"]
        T = np.stack([st["T1"], st["T2"], st["T3"]], axis=1)
        ev = tbnn.eval_tbnn(w, st["I1"], st["I2"], T, clip_realizable=True)
        p0 = tbnn.write_bfrozen(Path(a.bfrozen_root) / case, "bTBNN0", ev["b"])
        # the control run's frozen field: the baseline's own anisotropy
        p2 = tbnn.write_bfrozen(Path(a.bfrozen_root) / case, "bSST", st["bSST"])
        # the discrete gradient is not traceless in-plane, so T1 = S carries a
        # trace into b_TBNN and T1..T3 span the 2-D anisotropy exactly only up to that trace
        S = st["S"]
        trS = np.abs(S[:, 0, 0] + S[:, 1, 1])
        magS = np.sqrt(np.sum(S ** 2, axis=(1, 2)))
        rS = trS[magS > 0] / magS[magS > 0]
        trb = np.abs(ev["b"][:, 0] + ev["b"][:, 3] + ev["b"][:, 5])
        rec["trace_finding"] = dict(
            trS_over_magS_median=float(np.median(rS)), trS_over_magS_p99=float(np.percentile(rS, 99)),
            trS_over_magS_max=float(rS.max()), n_cells_above_1e_3=int((rS > 1e-3).sum()),
            abs_trace_bTBNN_median=float(np.median(trb)), abs_trace_bTBNN_max=float(trb.max()))
        rec.update(time=t, n_cells=n, bTBNN0=str(p0), bSST=str(p2),
                   invariant_clip=dict(n=ev["n_inv_clipped"], fraction=ev["n_inv_clipped"] / n),
                   realizability_clip=dict(n=ev["n_real_clipped"], fraction=ev["n_real_clipped"] / n))
        if xr is not None:
            x_raw = (np.stack([st["I1"], st["I2"]], 1) - w.mu) / w.sigma
            ood = np.any((x_raw < xr[0]) | (x_raw > xr[1]), axis=1)
            rec["out_of_training_range"] = dict(n=int(ood.sum()), fraction=float(ood.mean()))
        dnsc = Path(a.dns_case_template.format(case=case))
        if (dnsc / "reference" / "TauDNS").exists():
            dns = tbnn.dns_anisotropy(dnsc, n)
            p1 = tbnn.write_bfrozen(Path(a.bfrozen_root) / case, "bDNS", dns["b"])
            valid = dns["valid"]
            Uref = read_field(dnsc / "reference" / "UDNS", n_cells=n).values
            yp = Path(a.ywall_template.format(case=case))
            if yp.exists():
                y = read_field(yp, n_cells=n).values
                regions = tbnn.region_masks_sst(Uref, y, st["G"])
            else:
                regions = dict(whole=np.ones(n, bool), reversed=Uref[:, 0] < 0.0)
                rec["note"] = f"no yWall at {yp}: near-wall, shear and core regions not computed"
            regions = {k: v & valid for k, v in regions.items()}
            mets = {name: tbnn.apriori_metrics(b, dns["b"], st["V"], regions)
                    for name, b in (("SST", st["bSST"]), ("TBNN_raw", ev["b_raw"]), ("TBNN", ev["b"]))}
            gains = {}
            for rg in regions:
                if mets["SST"][rg]["n_cells"] == 0:
                    continue
                gains[rg] = dict(n_cells=mets["SST"][rg]["n_cells"])
                for cn in COMPS:
                    rs, rt = mets["SST"][rg][cn]["rmse_cell"], mets["TBNN"][rg][cn]["rmse_cell"]
                    gains[rg][cn] = 1.0 - rt / rs if rs > 0 else None
                gains[rg]["frob6"] = 1.0 - mets["TBNN"][rg]["frob6_rmse_cell"] / mets["SST"][rg]["frob6_rmse_cell"]
            rec.update(bDNS=str(p1), n_label_excluded=dns["n_excluded"], metrics=mets, gains=gains,
                       xz_yz_max_abs_TBNN=float(np.abs(ev["b"][:, [2, 4]]).max()))
        else:
            rec["note"] = "no TauDNS: no a priori metrics and no ceiling"
        rec["status"] = "ok"
        results[case] = rec
        print(f"{case}: done" + (f", whole-field Frobenius gain {rec['gains']['whole']['frob6']:.3f}" if "gains" in rec else ""))

    out = Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(weights=a.weights, cases=results), indent=2, default=float))
    lines = ["# TBNN a priori", "", f"weights `{a.weights}`", "",
             "Each entry: RMSE of b_TBNN / RMSE of b_SST (gain = 1 - ratio), against b_DNS, cell weighted, label-valid",
             "cells; cell counts in brackets. Frobenius = RMSE over the six unique components.", "",
             "| case | region (cells) | xx | xy | yy | zz | Frobenius | realizability clip | invariant clip | outside training range |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for case, rec in results.items():
        if rec.get("status") != "ok":
            lines.append(f"| {case} | {rec.get('status')} | | | | | | | | |")
            continue
        diag = (f"{100 * rec['realizability_clip']['fraction']:.2f} % | {100 * rec['invariant_clip']['fraction']:.2f} % | "
                + (f"{100 * rec['out_of_training_range']['fraction']:.2f} %" if "out_of_training_range" in rec else "n/a"))
        if "gains" not in rec:
            lines.append(f"| {case} | no TauDNS | | | | | | {diag} |")
            continue
        for rg, g in rec["gains"].items():
            mt, ms = rec["metrics"]["TBNN"][rg], rec["metrics"]["SST"][rg]
            vals = " | ".join(f"{mt[c]['rmse_cell']:.4f} / {ms[c]['rmse_cell']:.4f} ("
                              + ("n/a" if g[c] is None else f"{g[c]:+.3f}") + ")" for c in COMPS)
            lines.append(f"| {case} | {rg} ({g['n_cells']}) | {vals} | {mt['frob6_rmse_cell']:.4f} / "
                         f"{ms['frob6_rmse_cell']:.4f} ({g['frob6']:+.3f}) | {diag} |")
    lines += ["", "## Trace of S", "",
              "| case | cells | median abs(tr S)/abs(S) | 99th percentile | max | cells above 1e-3 | median abs(tr b_TBNN) | max abs(tr b_TBNN) |",
              "|---|---|---|---|---|---|---|---|"]
    for case, rec in results.items():
        tf = rec.get("trace_finding")
        if tf:
            lines.append(f"| {case} | {rec['n_cells']} | {tf['trS_over_magS_median']:.2e} | {tf['trS_over_magS_p99']:.2e} | "
                         f"{tf['trS_over_magS_max']:.2e} | {tf['n_cells_above_1e_3']} | {tf['abs_trace_bTBNN_median']:.2e} | "
                         f"{tf['abs_trace_bTBNN_max']:.2e} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
