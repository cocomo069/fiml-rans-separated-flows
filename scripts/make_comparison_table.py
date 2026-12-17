#!/usr/bin/env python3
"""Assemble results/comparison_table.csv (and a .json sidecar with the notes) for the
three-way comparison.

One row per (case, method). Every value is read from a results file; nothing is recomputed
from fields except gains, which are recomputed from the stored errors with the printing
rules below and asserted equal to the stored gains where those exist.

Sources:
  SA baseline, FIML ceiling / frozen / coupled: experiments/aposteriori/
      aposteriori_results.json and steadiness_results.json (variant B, the headline closure)
  SST baseline: results/sst_baselines.json (also the SA secondary-region list)
  SpaRTA hills: results/sparta_hills.json; SpaRTA PH-Re10595: results/sparta_re10595.json and
      results/sparta_gate_re10595.json; per-run steadiness from results/steadiness/steadiness_<case>.json
  TBNN: results/tbnn_aposteriori.json

Rules:
  FIML gain = (E_SA - E_ml)/(E_SA - E_inv), printed only when the headroom is positive; the
  reattachment gain only when the headroom reaches fiml.metrics.REATT_GAIN_MIN_HEADROOM
  (0.5 h). That constant is imported, not repeated here, and
  scripts/make_generalization_table.py imports the same one, so a figure built from
  either table applies one rule. On the step the E_U metrics do not
  exist (the reference is profiles and skin friction); the step's quotable gains live in the
  generalization table, so step rows here carry reattachment only and no gain.
  SpaRTA and TBNN never carry a gain. SpaRTA has no ceiling (headroom NaN); TBNN headroom is
  E_SST - E_bDNS, negative on every hill.
  reduction_*_own = (E_carrier - E)/E_carrier against the method's own carrier baseline.
  The step's reattachment headroom is negative (the inversion moved x_r the wrong way by
  0.0008 H), so reduction_reatt_own is left NaN on every step row: a ratio against a carrier
  error the inversion could not beat says nothing about the closure and a figure could read
  it as one. The step rows carry positions, not reductions, by design.

  band_reatt is the reattachment error band and every row states the rule it was measured
  with in band_reatt_basis. The SpaRTA bands used to be copied from
  scripts/hill_snapshot_steadiness.py, whose verdict is built on the FIRST wall-shear crossing;
  on PH-a05, PH-a08 and PH-a10 the SpaRTA states carry a secondary bubble, so the first
  crossing is not the primary bubble and that band described the drift of a different
  feature. They are now recomputed here from fiml.metrics.primary_bubble over the same two
  snapshots the steadiness verdict used, with the same per-1000-iteration scaling, so every
  band in the column belongs to the number beside it.
"""
import csv
import json
import math
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))

from fiml.metrics import REATT_GAIN_MIN_HEADROOM, primary_bubble  # noqa: E402
RES = R / "results"
E11 = R / "experiments" / "aposteriori"
H = R / "cases" / "periodic_hills"
NAN = float("nan")

HILLS = ["PH-a05", "PH-a08", "PH-a10", "PH-a12", "PH-a15", "PH-Re10595"]
ROLE = {
    "PH-a08": "train", "PH-a10": "train", "PH-a15": "train",
    "PH-a12": "held out, interpolation",
    "PH-a05": "held out, slope extrapolation",
    "PH-Re10595": "held out, Reynolds number",
    "BFS": "held out, geometry",
}
FIML_NOTE = "relax 0.3, ramp 200, 3000 iterations"

COLUMNS = [
    "case", "role", "method", "carrier", "settings_note", "status", "time",
    "E_U_whole", "E_U_recirc", "recirc_cells", "x_sep", "x_reatt", "bubble_length",
    "reatt_error", "n_regions", "secondary_regions",
    "reduction_whole_own", "reduction_recirc_own", "reduction_reatt_own",
    "headroom_whole", "headroom_recirc", "headroom_reatt",
    "gain_whole", "gain_recirc", "gain_reatt",
    "band_whole", "band_recirc", "band_reatt", "band_reatt_basis",
    "published_ratio", "measured_ratio_cell", "measured_ratio_volume", "gate_passed",
    "source_file",
]


BASIS_SNAPSHOT8 = "primary bubble, peak-to-peak over the last 8 snapshots of the run"
BASIS_TAIL8 = "primary bubble, tail spread over 8 snapshots"
BASIS_DRIFT = "primary bubble, drift per 1000 iterations between the last two snapshots"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sparta_reatt_drift(case_dir, interval):
    """Reattachment drift per 1000 iterations of the PRIMARY bubble, over the
    same two snapshots the run's steadiness verdict was taken on.

    The stored `dxr_h_per_1000` of scripts/hill_snapshot_steadiness.py is built on
    the first wall-shear crossing, which is not the primary bubble on a state
    that carries a secondary one, so it is not reused here. Returns
    (value, basis_note); the value is NaN when the snapshots are gone.
    """
    case_dir = Path(case_dir)
    if not interval or len(interval) != 2 or not case_dir.exists():
        return NAN, "not recomputed: no steadiness interval or case directory"
    t0, t1 = interval
    names = []
    for t in (t0, t1):
        cand = [("%d" % int(t)) if float(t).is_integer() else None, repr(float(t)), str(t)]
        hit = next((c for c in cand if c and (case_dir / c / "U").exists()), None)
        if hit is None:
            return NAN, "not recomputed: no U field at time %s in %s" % (t, case_dir.name)
        names.append(hit)
    x0 = primary_bubble(case_dir, time=names[0], source="velocity")["x_reatt"]
    x1 = primary_bubble(case_dir, time=names[1], source="velocity")["x_reatt"]
    dt = float(t1) - float(t0)
    if not dt:
        return NAN, "not recomputed: zero interval"
    return abs(x1 - x0) * 1000.0 / dt, BASIS_DRIFT


def fnum(x):
    return NAN if x is None else float(x)


def reduction(base, val):
    if base is None or val is None or not math.isfinite(base) or not math.isfinite(val) or base == 0:
        return NAN
    return (base - val) / base


def new_row(case, method, carrier, source, **kw):
    r = {c: "" for c in COLUMNS}
    r.update(case=case, role=ROLE[case], method=method, carrier=carrier, source_file=source)
    for c in ("E_U_whole", "E_U_recirc", "x_sep", "x_reatt", "bubble_length", "reatt_error",
              "reduction_whole_own", "reduction_recirc_own", "reduction_reatt_own",
              "headroom_whole", "headroom_recirc", "headroom_reatt",
              "gain_whole", "gain_recirc", "gain_reatt",
              "band_whole", "band_recirc", "band_reatt",
              "published_ratio", "measured_ratio_cell", "measured_ratio_volume"):
        r[c] = NAN
    r.update(kw)
    return r


def put_errors(r, E_whole, E_recirc, x_sep, x_reatt, reatt_err, n_regions):
    r.update(E_U_whole=fnum(E_whole), E_U_recirc=fnum(E_recirc), x_sep=fnum(x_sep),
             x_reatt=fnum(x_reatt), reatt_error=fnum(reatt_err),
             n_regions="" if n_regions is None else int(n_regions))
    if math.isfinite(r["x_sep"]) and math.isfinite(r["x_reatt"]):
        r["bubble_length"] = r["x_reatt"] - r["x_sep"]


def put_reductions(r, carrier_row):
    r["reduction_whole_own"] = reduction(carrier_row["E_U_whole"], r["E_U_whole"])
    r["reduction_recirc_own"] = reduction(carrier_row["E_U_recirc"], r["E_U_recirc"])
    r["reduction_reatt_own"] = reduction(carrier_row["reatt_error"], r["reatt_error"])


ap = {x["case"]: x for x in load(E11 / "aposteriori_results.json")}
steady = {(x["case"], x["mode"]): x for x in load(E11 / "steadiness_results.json")}
sstb = load(RES / "sst_baselines.json")
sph = load(RES / "sparta_hills.json")
spre = load(RES / "sparta_re10595.json")
gate = load(RES / "sparta_gate_re10595.json")
tbnn = {x["case"]: x for x in load(RES / "tbnn_aposteriori.json")}

rows = []
checks = []
sparta_band_audit = []


def check(name, a, b, tol=1e-9):
    ok = (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol
    checks.append((name, a, b, ok))
    if not ok:
        raise SystemExit("CHECK FAILED: %s: %r against %r" % (name, a, b))


def xi1_divergence(case_dir):
    logs = sorted(Path(case_dir).glob("log.*")) if Path(case_dir).exists() else []
    if not logs:
        return None
    times = re.findall(r"^Time = (\S+)", logs[-1].read_text(errors="replace"), flags=re.M)
    return times[-1] if times else None


for case in HILLS:
    a = ap[case]
    x_ref = a["x_reatt_reference"]
    recirc = int(a["recirc_cells"])
    src_ap = "experiments/aposteriori/aposteriori_results.json"

    # ---- SA baseline
    b = a["baseline"]
    sa = new_row(case, "SA baseline", "SA", src_ap + "; results/sst_baselines.json",
                 settings_note="converged SA, snapshot-steady", status="ok",
                 time=int(a["restart_time"]), recirc_cells=recirc)
    put_errors(sa, b["E_whole"], b["E_recirc"], b["x_sep"], b["x_reatt"], b["reatt_err"], b["n_regions"])
    sab = sstb[case]["SA"]
    check("%s SA E_U vs sst_baselines" % case, sa["E_U_whole"], float(sab["E_U"]))
    check("%s SA E_U_recirc vs sst_baselines" % case, sa["E_U_recirc"], float(sab["E_U_reversed_ref"]))
    check("%s recirc cells" % case, float(recirc), float(sab["reversed_ref_cells"]), 0)
    sa["secondary_regions"] = json.dumps(sab["bubble"].get("secondary", []))
    rows.append(sa)

    # ---- SST baseline
    s = sstb[case]["SST"]
    sst = new_row(case, "SST baseline", "SST", "results/sst_baselines.json",
                  settings_note="converged k-omega SST, snapshot-steady", status="ok",
                  time=int(s["time"]), recirc_cells=int(s["reversed_ref_cells"]))
    sb = s["bubble"]
    put_errors(sst, s["E_U"], s["E_U_reversed_ref"], sb["x_sep"], sb["x_reatt"],
               abs(sb["x_reatt"] - x_ref), sb["n_regions"])
    sst["secondary_regions"] = json.dumps(sb.get("secondary", []))
    rows.append(sst)

    # ---- FIML ceiling
    inv = a["inversion"]
    ceil = new_row(case, "FIML inverted ceiling", "SA", src_ap,
                   settings_note="frozen inverted beta, ensemble-mean posterior", status="ok",
                   time="", recirc_cells=recirc)
    put_errors(ceil, inv["E_whole"], inv["E_recirc"], inv["x_sep"], inv["x_reatt"], inv["reatt_err"], inv["n_regions"])
    put_reductions(ceil, sa)
    hw = b["E_whole"] - inv["E_whole"]
    hr = b["E_recirc"] - inv["E_recirc"]
    ht = b["reatt_err"] - inv["reatt_err"]
    ceil.update(headroom_whole=hw, headroom_recirc=hr, headroom_reatt=ht)
    rows.append(ceil)

    # ---- FIML frozen300 and coupled
    for mode, label in (("frozen300", "FIML frozen"), ("coupled", "FIML coupled")):
        m = a["ml"][mode]
        r = new_row(case, label, "SA", src_ap + "; experiments/aposteriori/steadiness_results.json",
                    settings_note=FIML_NOTE + ("" if mode == "coupled" else ", network frozen after iteration 300"),
                    status="ok" if m.get("status") == "ok" and not m.get("diverged") else "diverged",
                    time=int(m.get("final_time", m.get("last_time"))), recirc_cells=recirc)
        put_errors(r, m["E_whole"], m["E_recirc"], m["x_sep"], m["x_reatt"], m["reatt_err"], m["n_regions"])
        put_reductions(r, sa)
        r.update(headroom_whole=hw, headroom_recirc=hr, headroom_reatt=ht)
        gw = (b["E_whole"] - m["E_whole"]) / hw if hw > 0 else NAN
        gr = (b["E_recirc"] - m["E_recirc"]) / hr if hr > 0 else NAN
        gt = (b["reatt_err"] - m["reatt_err"]) / ht if ht >= REATT_GAIN_MIN_HEADROOM else NAN
        check("%s %s stored gain_whole" % (case, mode), gw, float(m["gain_whole"]))
        check("%s %s stored gain_recirc" % (case, mode), gr, float(m["gain_recirc"]))
        if math.isfinite(gt):
            check("%s %s stored gain_reatt" % (case, mode), gt, float(m["gain_reatt"]))
        r.update(gain_whole=gw, gain_recirc=gr, gain_reatt=gt)
        st = steady.get((case, mode))
        if st and st.get("status") == "ok":
            r.update(band_whole=st["spread_E_whole"], band_recirc=st["spread_E_recirc"],
                     band_reatt=st["spread_reatt"], band_reatt_basis=BASIS_SNAPSHOT8)
        rows.append(r)

    # ---- SpaRTA
    if case == "PH-Re10595":
        sp_states = {"SpaRTA M1": spre["SpaRTA M(1) consistent, xi 0.1"], "SpaRTA M2": spre["SpaRTA M(2) consistent, xi 0.1"]}
        sp_src = "results/sparta_re10595.json; results/sparta_gate_re10595.json"
        check("%s SST E_U sparta_re10595 vs sst_baselines" % case, float(spre["SST baseline"]["E_U"]), sst["E_U_whole"])
    else:
        sp_states = {"SpaRTA M1": sph[case]["states"]["SpaRTA M(1) consistent, xi 0.1"],
                     "SpaRTA M2": sph[case]["states"]["SpaRTA M(2) consistent, xi 0.1"]}
        sp_src = "results/sparta_hills.json"
        check("%s reference x_reatt hills scorer vs a posteriori" % case,
              float(sph[case]["reference_bubble"]["x_reatt"]), float(x_ref), 1e-6)
    for label, tag in (("SpaRTA M1", "M1c"), ("SpaRTA M2", "M2c")):
        p = sp_states[label]
        it = xi1_divergence(H / ("%s_SpaRTA_%s" % (case, tag)))
        note = "consistent production sign; xi = 0.1 on b^Delta (diverged at xi = 1%s)" % (
            ", iteration %s" % it if it else "")
        r = new_row(case, label, "SST", sp_src, settings_note=note,
                    status="ok" if p.get("status", "ok") == "ok" else "diverged",
                    time=int(p["time"]), recirc_cells=int(p["reversed_ref_cells"]))
        pb = p["bubble"]
        put_errors(r, p["E_U"], p["E_U_reversed_ref"], pb["x_sep"], pb["x_reatt"],
                   abs(pb["x_reatt"] - x_ref), pb["n_regions"])
        r["secondary_regions"] = json.dumps(pb.get("secondary", []))
        put_reductions(r, sst)
        sts = p.get("steadiness_at_stop") or {}
        chk = sts.get("checks") or {}
        if chk:
            r["band_whole"] = float(chk.get("dE_U_rel_per_1000", NAN)) * r["E_U_whole"]
            # MINOR 6: recomputed on the primary bubble, not copied from the
            # first-crossing steadiness verdict
            band, basis = sparta_reatt_drift(H / ("%s_SpaRTA_%s_xi01" % (case, tag)),
                                             sts.get("interval"))
            r["band_reatt"] = band
            r["band_reatt_basis"] = basis
            sparta_band_audit.append(dict(
                case=case, method=label, first_crossing_drift=float(chk.get("dxr_h_per_1000", NAN)),
                primary_bubble_drift=(None if math.isnan(band) else band),
                n_regions=r["n_regions"], basis=basis))
        if case == "PH-Re10595":
            key = "PH-Re10595_SpaRTA_%s_xi01" % tag
            r["published_ratio"] = float(gate["published_ratios_PH10595"]["M1" if tag == "M1c" else "M2"])
            r["measured_ratio_cell"] = float(gate["cases"][key]["ratio_cell"])
            r["measured_ratio_volume"] = float(gate["cases"][key]["ratio_volume"])
            if tag == "M1c":
                r["gate_passed"] = bool(gate["gate"]["passed"])
        rows.append(r)

    # ---- TBNN
    t = tbnn[case]
    check("%s TBNN SST E_U vs sst_baselines" % case, float(t["sst"]["E_whole"]), sst["E_U_whole"])
    runs = t["runs"]
    bd = runs.get("bdns", {})
    if bd.get("status") == "ok":
        th = (sst["E_U_whole"] - bd["E_whole"], sst["E_U_recirc"] - bd["E_recirc"], sst["reatt_error"] - bd["reatt_err"])
    else:
        th = (NAN, NAN, NAN)
    for key, label, base_note in (
            ("bdns", "TBNN DNS-anisotropy ceiling", "b frozen to the DNS anisotropy"),
            ("bsst", "TBNN SST-anisotropy control", "b frozen to the SST anisotropy (injection control)"),
            ("frozen300", "TBNN frozen", "network frozen after iteration 300"),
            ("coupled", "TBNN coupled", "network every iteration"),
            ("frozen0", "TBNN frozen0", "b evaluated once on the SST baseline")):
        run = runs.get(key)
        r = new_row(case, label, "SST", "results/tbnn_aposteriori.json", recirc_cells=recirc)
        r.update(headroom_whole=th[0], headroom_recirc=th[1], headroom_reatt=th[2])
        if run is None:
            r.update(status="pending", settings_note=base_note)
            rows.append(r)
            continue
        if run.get("status") == "missing":
            r.update(status="not run", settings_note=base_note + "; no DNS Reynolds stress for this case")
            rows.append(r)
            continue
        note = base_note
        if run.get("fallback"):
            note += "; relax 0.1, ramp 500 (fallback; production settings diverged at iteration %s)" % run.get("primary_diverged_at")
        elif key in ("frozen300", "coupled", "frozen0"):
            note += "; relax 0.3, ramp 200"
        if run.get("status") != "ok":
            last = (run.get("health") or {}).get("last_time")
            r.update(status="diverged", settings_note=note + ("; fallback run diverged by iteration %s" % last if run.get("fallback") and last else ""))
            rows.append(r)
            continue
        r.update(status="ok", settings_note=note, time=int(run["time"]))
        put_errors(r, run["E_whole"], run["E_recirc"], run["x_sep"], run["x_reatt"], run["reatt_err"], run["n_regions"])
        put_reductions(r, sst)
        r.update(band_whole=run.get("E_whole_tail_spread", NAN), band_recirc=run.get("E_recirc_tail_spread", NAN),
                 band_reatt=run.get("reatt_err_tail_spread", NAN), band_reatt_basis=BASIS_TAIL8)
        rows.append(r)

# ---- the step: SA baseline and FIML rows (reattachment only), other methods not run
a = ap["BFS"]
src_ap = "experiments/aposteriori/aposteriori_results.json"
step_note = "E_U not defined on the step (experimental profiles and skin friction); quotable step gains are in the generalization table"
b = a["baseline"]
sa = new_row("BFS", "SA baseline", "SA", src_ap, settings_note=step_note, status="ok", time=int(a["restart_time"]),
             recirc_cells="")
sa.update(x_reatt=float(b["x_r"]), reatt_error=float(b["x_r_error"]), n_regions=int(b["n_regions"]))
rows.append(sa)
inv = a["inversion"]
ht = b["x_r_error"] - inv["x_r_error"]
ceil = new_row("BFS", "FIML inverted ceiling", "SA", src_ap, settings_note=step_note, status="ok", time="", recirc_cells="")
# MINOR 14: reduction_reatt_own stays NaN on every step row. The step's reattachment
# headroom is negative, so a reduction against the SA carrier error is a ratio the
# inversion itself could not beat; the step rows carry positions, not reductions.
ceil.update(x_reatt=float(inv["x_r"]), reatt_error=float(inv["x_r_error"]), n_regions=int(inv["n_regions"]),
            headroom_reatt=ht)
rows.append(ceil)
assert ht < 0, "the step reattachment headroom was negative when MINOR 14 was written; it is now %r" % ht
for mode, label in (("frozen300", "FIML frozen"), ("coupled", "FIML coupled")):
    m = a["ml"][mode]
    r = new_row("BFS", label, "SA", src_ap + "; experiments/aposteriori/steadiness_results.json",
                settings_note=FIML_NOTE.replace("3000", str(m.get("final_time"))) + "; " + step_note,
                status="ok" if m.get("status") == "ok" and not m.get("diverged") else "diverged",
                time=int(m.get("final_time")), recirc_cells="")
    r.update(x_reatt=float(m["x_r"]), reatt_error=float(m["x_r_error"]), n_regions=int(m["n_regions"]),
             headroom_reatt=ht)
    st = steady.get(("BFS", mode))
    if st and st.get("status") == "ok" and "spread_x_r_error" in st:
        r["band_reatt"] = st["spread_x_r_error"]
        r["band_reatt_basis"] = BASIS_SNAPSHOT8
    rows.append(r)
for label, carrier in (("SST baseline", "SST"), ("SpaRTA M1", "SST"), ("SpaRTA M2", "SST"),
                       ("TBNN DNS-anisotropy ceiling", "SST"), ("TBNN SST-anisotropy control", "SST"),
                       ("TBNN frozen", "SST"), ("TBNN coupled", "SST"), ("TBNN frozen0", "SST")):
    rows.append(new_row("BFS", label, carrier, "", status="not run",
                        settings_note="no k-omega SST carrier was run on the step", recirc_cells=""))

# ---- sanity: no gain on SpaRTA or TBNN rows; every FIML hill headroom positive
for r in rows:
    if r["method"].startswith(("SpaRTA", "TBNN")):
        assert all(not math.isfinite(r[g]) for g in ("gain_whole", "gain_recirc", "gain_reatt")), r
    if r["method"] in ("FIML frozen", "FIML coupled") and r["case"] != "BFS":
        assert r["headroom_whole"] > 0 and r["headroom_recirc"] > 0, r
    if r["case"] == "BFS" and r["method"].startswith("FIML"):
        assert math.isnan(r["reduction_reatt_own"]), r
    if isinstance(r["band_reatt"], float) and math.isfinite(r["band_reatt"]):
        assert r["band_reatt_basis"], "a band with no stated basis: %r" % r

out_csv = RES / "comparison_table.csv"
out_json = RES / "comparison_table.json"
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
for p in (out_csv, out_json):
    if p.exists():
        shutil.copy(p, str(p) + ".bak_" + stamp)


def fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else repr(v)
    return v


tmp_csv = out_csv.with_name(out_csv.name + ".tmp_write")
with tmp_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    for r in rows:
        w.writerow({k: fmt(v) for k, v in r.items()})
tmp_csv.replace(out_csv)

notes = {
    "generated": datetime.now().isoformat(timespec="seconds"),
    "schema": "one row per case and method",
    "fiml_closure": "variant B, full training budget (experiments/aposteriori)",
    "gain_rule": "FIML only: (E_SA - E_ml)/(E_SA - E_inv) when headroom > 0; reattachment gain only when headroom >= %.1f h" % REATT_GAIN_MIN_HEADROOM,
    "reduction_rule": "(E_carrier - E)/E_carrier against the method's own carrier (SA for FIML, SST for SpaRTA and TBNN)",
    "bands": "FIML: spread over the last 8 snapshots (steadiness_results.json); TBNN: tail spread over 8 snapshots; "
             "SpaRTA: drift per 1000 iterations at the stopping point (E_U drift converted to absolute), no recirculation band. "
             "Every reattachment band states its rule in band_reatt_basis; the SpaRTA ones are recomputed here on the "
             "primary bubble rather than copied from the first-crossing steadiness verdict (MINOR 6).",
    "sparta_band_reatt_audit": sparta_band_audit,
    "step_reduction_reatt_own": "NaN on every step row: the step reattachment headroom is negative (MINOR 14)",
    "sparta": "consistent production sign; the paper-literal sign on PH-Re10595 differs by 0.4 percent in the gate ratio and is in results/sparta_re10595.json",
    "step": "SST, SpaRTA and TBNN were not run on the step; FIML rows carry reattachment only",
    "checks": [dict(name=n, a=x, b=y, ok=o) for n, x, y, o in checks],
    "n_rows": len(rows),
}
tmp_json = out_json.with_name(out_json.name + ".tmp_write")
tmp_json.write_text(json.dumps(dict(notes=notes, rows=rows), indent=2, default=lambda v: None), encoding="utf-8")
tmp_json.replace(out_json)

print("rows: %d, checks passed: %d" % (len(rows), len(checks)))
print("%-11s %-29s %-8s %6s %8s %8s %7s %4s %8s %8s %8s" % ("case", "method", "status", "time", "E_U", "E_Urec", "reatt", "nreg", "red_wh", "gain_wh", "gain_rt"))
for r in rows:
    def s(v, f="%.4f"):
        return "-" if v == "" or (isinstance(v, float) and math.isnan(v)) else (f % v)
    print("%-11s %-29s %-8s %6s %8s %8s %7s %4s %8s %8s %8s" % (
        r["case"], r["method"][:29], r["status"], r["time"], s(r["E_U_whole"]), s(r["E_U_recirc"]),
        s(r["reatt_error"], "%.3f"), r["n_regions"], s(r["reduction_whole_own"], "%+.3f"),
        s(r["gain_whole"], "%+.3f"), s(r["gain_reatt"], "%+.3f")))
