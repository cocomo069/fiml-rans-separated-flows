#!/usr/bin/env python3
"""make_tbnn_table.py: score the TBNN a posteriori matrix.

Mirrors make_aposteriori_table.py and reuses its code path (masked_E_U and health are imported from
that file, not copied), with the SST baseline in place of SA and the bDNS propagation as the ceiling.

Per case and run: whole-field E_U, E_U on the reference reversed-flow mask (Uref_x < 0), the
reattachment of the largest reversed-flow region with the number of regions and the bubble length, each at the final time and over the last TAIL snapshots. Where the
case has TauDNS: the a posteriori b_ij error of the written bModel (whole field and reversed flow,
label-valid cells, counts beside every number) and E_uv from uv = 2 k b_xy (fiml.metrics.E_uv uses
the Boussinesq stress only and would mis-score a nonlinear model). The SST baseline's E_uv
uses its Boussinesq stress, which is exact for it.

Gain fractions (E_SST - E_run)/(E_SST - E_ceiling) are quoted only where the headroom is at least
0.1 h in reattachment and at least 10 percent of E_SST in error; otherwise the raw errors are
reported and the gain is withheld with the reason. Tail spreads are converted to percentage points of
gain where a gain is quoted.

Environment (defaults in brackets):
  CASES              [PH-a05 PH-a08 PH-a10 PH-a12 PH-a15 PH-Re10595]
  MODES              [bdns frozen0 frozen300 coupled]
  CEILING_MODE       [bdns]
  RUN_ROOT           [~/fiml/runs/tbnn_runs]
  RUN_DIR_TEMPLATE   [{root}/{case}_{mode}]   a diverged run with a {..}_fallback sibling is scored from it
  SST_DIR_TEMPLATE   [~/fiml/cases/periodic_hills/{case}_SST]
  REF_CASE_TEMPLATE  [~/fiml/cases/periodic_hills/{case}]   reference/UDNS
  DNS_CASE_TEMPLATE  [same as REF_CASE_TEMPLATE]            reference/TauDNS
  TAIL               [8]
  OUT_JSON           [~/fiml/results/tbnn_aposteriori.json]  (.md written beside it)
  OUT_CSV            [~/fiml/results/tbnn_comparison_rows.csv]  rows for results/comparison_table.csv
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.io import read_field, read_cell_volumes  # noqa: E402
from fiml.metrics import primary_bubble, primary_bubble_from_field  # noqa: E402
from fiml import tbnn  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_aposteriori_table", R / "scripts" / "make_aposteriori_table.py")
_mat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mat)
masked_E_U = _mat.masked_E_U
health = _mat.health

CASES = os.environ.get("CASES", "PH-a05 PH-a08 PH-a10 PH-a12 PH-a15 PH-Re10595").split()
MODES = os.environ.get("MODES", "bdns bsst frozen300 coupled").split()
CEIL = os.environ.get("CEILING_MODE", "bdns")
CONTROL = os.environ.get("CONTROL_MODE", "bsst")      # frozen bSST control run
FROZEN_MODES = ("bdns", "frozen0", "frozen300")         # columns the control floor applies to
# control floor per metric = |E_control - E_SST| + tail spread of the control run
RUN_ROOT = os.environ.get("RUN_ROOT", str(R / "runs" / "tbnn_runs"))
RUN_T = os.environ.get("RUN_DIR_TEMPLATE", "{root}/{case}_{mode}")
SST_T = os.environ.get("SST_DIR_TEMPLATE", str(R / "cases" / "periodic_hills" / "{case}_SST"))
REF_T = os.environ.get("REF_CASE_TEMPLATE", str(R / "cases" / "periodic_hills" / "{case}"))
DNS_T = os.environ.get("DNS_CASE_TEMPLATE", REF_T)
TAIL = int(os.environ.get("TAIL", "8"))
OUT_JSON = Path(os.environ.get("OUT_JSON", str(R / "results" / "tbnn_aposteriori.json")))
OUT_CSV = Path(os.environ.get("OUT_CSV", str(R / "results" / "tbnn_comparison_rows.csv")))
KEYS = (("E_whole", "whole-field E_U"), ("E_recirc", "recirculation E_U"), ("reatt_err", "reattachment error (h)"))


def times_of(d: Path):
    return sorted([p.name for p in d.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name) and p.name != "0"],
                  key=int)


def flow_entry(case_dir: Path, t: str, n: int, Uref, V, recirc, x_ref):
    U = read_field(case_dir / t / "U", n_cells=n).values
    bub = primary_bubble(case_dir, time=t, source="velocity")
    return dict(time=t, E_whole=masked_E_U(U, Uref, V, np.ones(n, bool)), E_recirc=masked_E_U(U, Uref, V, recirc),
                reatt_err=abs(bub["x_reatt"] - x_ref), x_reatt=bub["x_reatt"], x_sep=bub["x_sep"],
                bubble_length=bub["length"], n_regions=bub["n_regions"])


def e_uv(uv, uv_ref, V):
    return float(np.sqrt(np.sum(V * (uv - uv_ref) ** 2) / np.sum(V * uv_ref ** 2)))


def aniso_entry(b, k, dns, V, recirc):
    valid = dns["valid"]
    regions = dict(whole=valid, reversed=valid & recirc)
    m = tbnn.apriori_metrics(b, dns["b"], V, regions)
    uv = 2.0 * k * b[:, 1]
    return dict(b_error=m, E_uv=e_uv(uv[valid], dns["tau"][valid, 1], V[valid]), n_label_valid=int(valid.sum()),
                n_label_excluded=int((~valid).sum()))


def score_case(case):
    sst = Path(SST_T.format(case=case, R=R, root=RUN_ROOT))
    ref = Path(REF_T.format(case=case, R=R, root=RUN_ROOT))
    dnsc = Path(DNS_T.format(case=case, R=R, root=RUN_ROOT))
    out = dict(case=case, sst_case=str(sst))
    ts = times_of(sst) if sst.exists() else []
    if not ts:
        out["status"] = "no SST baseline solution"
        return out
    n = tbnn.n_cells_of(sst)
    V = read_cell_volumes(sst)
    Uref = read_field(ref / "reference" / "UDNS", n_cells=n).values
    recirc = Uref[:, 0] < 0.0
    x_ref = primary_bubble_from_field(sst, Uref)["x_reatt"]
    has_dns = (dnsc / "reference" / "TauDNS").exists()
    dns = tbnn.dns_anisotropy(dnsc, n) if has_dns else None
    out.update(n_cells=n, recirc_cells=int(recirc.sum()), x_reatt_reference=x_ref, has_TauDNS=has_dns)

    tb = ts[-1]
    base = flow_entry(sst, tb, n, Uref, V, recirc, x_ref)
    if has_dns:
        st = tbnn.state_arrays(sst, tb, tb)
        a = aniso_entry(tbnn.b_sst(st["G"], st["nut"], st["k"]), st["k"], dns, V, recirc)
        uv_b = -st["nut"] * (st["G"][:, 0, 1] + st["G"][:, 1, 0])
        a["E_uv_boussinesq_check"] = e_uv(uv_b[dns["valid"]], dns["tau"][dns["valid"], 1], V[dns["valid"]])
        base.update(a)
    out["sst"] = base

    runs = {}
    for mode in MODES:
        d = Path(RUN_T.format(root=RUN_ROOT, case=case, mode=mode))
        rec = dict(dir=str(d), status="missing")
        if (d / "log.simpleFoam").exists():
            h = health((d / "log.simpleFoam").read_text(errors="ignore"))
            fb = Path(str(d) + "_fallback")
            if h["diverged"] and (fb / "log.simpleFoam").exists():
                rec["primary_diverged_at"] = h["last_time"]
                d = fb
                h = health((d / "log.simpleFoam").read_text(errors="ignore"))
                rec.update(dir=str(d), fallback=True)
            txt = (d / "log.simpleFoam").read_text(errors="ignore")
            h["n_bounding_k"] = len(re.findall(r"bounding k,", txt))
            h["n_bounding_omega"] = len(re.findall(r"bounding omega,", txt))
            rec["health"] = h
            tt = times_of(d)
            if h["diverged"] or not tt:
                rec["status"] = "diverged" if h["diverged"] else "no snapshots"
            else:
                try:
                    fin = flow_entry(d, tt[-1], n, Uref, V, recirc, x_ref)
                    tail = [flow_entry(d, t, n, Uref, V, recirc, x_ref) for t in tt[-TAIL:]]
                    fin["tail_times"] = [e["time"] for e in tail]
                    for k, _ in KEYS:
                        vals = [e[k] for e in tail]
                        fin[k + "_tail_spread"] = float(np.max(vals) - np.min(vals))
                    if has_dns and (d / tt[-1] / "bModel").exists():
                        b = read_field(d / tt[-1] / "bModel", n_cells=n).values
                        k_run = read_field(d / tt[-1] / "k", n_cells=n).values
                        fin.update(aniso_entry(b, k_run, dns, V, recirc))
                    rec.update(fin)
                    rec["status"] = "ok"
                except Exception as exc:  # noqa: BLE001
                    rec["status"] = f"error: {type(exc).__name__}: {exc}"
        runs[mode] = rec
    out["runs"] = runs

    # The frozen bSST control run's departure from SST is the floor of the frozen columns; a frozen
    # column (the ceiling, frozen0, frozen300) whose difference from SST is smaller than the floor is not
    # interpreted. The floor is reported beside every column, coupled included, for reference.
    ctrl = runs.get(CONTROL, {})
    floors = {}
    for k, _ in KEYS:
        if ctrl.get("status") == "ok":
            floors[k] = abs(ctrl[k] - base[k]) + ctrl[k + "_tail_spread"]
    out["control_floor"] = floors if floors else None
    for mode, rec in runs.items():
        if rec.get("status") != "ok" or mode == CONTROL:
            continue
        rec["within_floor"] = {k: (abs(rec[k] - base[k]) < floors[k]) if k in floors else None for k, _ in KEYS}
        rec["floor_applies"] = mode in FROZEN_MODES

    ceil = runs.get(CEIL, {})
    for mode, rec in runs.items():
        if rec.get("status") != "ok" or mode in (CEIL, CONTROL):
            continue
        gains = {}
        for k, _ in KEYS:
            if ceil.get("status") != "ok":
                gains[k] = dict(gain=None, reason="no ceiling run")
                continue
            head = base[k] - ceil[k]
            # SIGNED test: a ceiling that is worse than SST (negative headroom) gives no gain fraction at all
            # . Comparing abs(head) would turn a run that is worse than SST into a
            # positive "gain" whenever the ceiling is worse too (negative over negative). Found and fixed on the
            small = (head < 0.1) if k == "reatt_err" else (head < 0.1 * base[k])
            if small:
                why = ("ceiling not better than SST (headroom negative)" if head <= 0
                       else "headroom below threshold")
                gains[k] = dict(gain=None, headroom=head, reason=why)
            else:
                gains[k] = dict(gain=(base[k] - rec[k]) / head, headroom=head,
                                tail_pp=100.0 * rec[k + "_tail_spread"] / abs(head))
        rec["gains"] = gains
    out["status"] = "ok"
    return out


def fmt(x, f="%.4f"):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f % x


def main():
    results = [score_case(c) for c in CASES]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, default=float))

    lines = ["# TBNN a posteriori matrix", "",
             "SST baseline, bDNS propagation (ceiling) and the TBNN modes. Gain = (E_SST - E_run)/(E_SST - E_bDNS),",
             "withheld where the headroom is below 0.1 h (reattachment) or 10 % of E_SST (errors). Tail = spread over",
             f"the last {TAIL} snapshots of the run.", ""]
    rows = []
    for label_key, label in KEYS:
        lines += ["", f"## {label}", "", "| case | SST | control floor | " + " | ".join(MODES) + " |",
                  "|---|---|---|" + "---|" * len(MODES)]
        for r in results:
            if r.get("status") != "ok":
                lines.append(f"| {r['case']} | {r.get('status')} | |" + " |" * len(MODES))
                continue
            cells = []
            for m in MODES:
                rec = r["runs"].get(m, {})
                if rec.get("status") != "ok":
                    cells.append(rec.get("status", "missing"))
                    continue
                g = rec.get("gains", {}).get(label_key)
                s = fmt(rec[label_key]) + f" (tail {rec[label_key + '_tail_spread']:.1e})"
                if rec.get("fallback"):
                    s += " [fallback relax 0.1 ramp 500]"
                if rec.get("floor_applies") and rec.get("within_floor", {}).get(label_key):
                    s += ", WITHIN CONTROL FLOOR: not interpreted"
                if g and g.get("gain") is not None:
                    s += f", gain {100 * g['gain']:.1f} % +- {g['tail_pp']:.2f} pp"
                elif g:
                    s += f", gain withheld: {g['reason']}"
                cells.append(s)
            fl = (r.get("control_floor") or {}).get(label_key)
            lines.append(f"| {r['case']} | {fmt(r['sst'][label_key])} | {fmt(fl, '%.2e')} | " + " | ".join(cells) + " |")
            rows.append([r["case"], label, fmt(r["sst"][label_key])] +
                        [fmt(r["runs"].get(m, {}).get(label_key)) if r["runs"].get(m, {}).get("status") == "ok"
                         else r["runs"].get(m, {}).get("status", "missing") for m in MODES])
    lines += ["", "## Anisotropy of the written bModel (label-valid cells)", "",
              "| case | run | cells | Frobenius RMSE whole | Frobenius RMSE reversed (cells) | E_uv |", "|---|---|---|---|---|---|"]
    for r in results:
        if r.get("status") != "ok" or not r.get("has_TauDNS"):
            continue
        for name, rec in [("SST", r["sst"])] + [(m, r["runs"][m]) for m in MODES]:
            if "b_error" not in rec:
                continue
            be = rec["b_error"]
            lines.append(f"| {r['case']} | {name} | {be['whole']['n_cells']} | {be['whole']['frob6_rmse_cell']:.4f} | "
                         f"{be['reversed'].get('frob6_rmse_cell', float('nan')):.4f} ({be['reversed']['n_cells']}) | {rec['E_uv']:.4f} |")
    md = "\n".join(lines) + "\n"
    OUT_JSON.with_suffix(".md").write_text(md)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "metric", "SST"] + [("bDNS_ceiling" if m == CEIL else "bSST_control" if m == CONTROL
                                                 else f"TBNN_{m}") for m in MODES])
        w.writerows(rows)
    print(md)
    bad = [f"{r['case']}/{m}: {rec.get('status')}" for r in results if r.get("status") == "ok"
           for m, rec in r["runs"].items() if rec.get("status") != "ok"]
    if bad:
        print("NOT SCORED: " + "; ".join(bad), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
