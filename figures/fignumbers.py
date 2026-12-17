"""fignumbers.py: the single source of every number a figure annotation quotes.

Each entry names its source file and field; nothing is typed. Derived entries
(a headroom, a spread, a reduction) name their formula and inputs. Figure
scripts call `fignumbers.get(key)`; `text` and `tex` apply the one formatter.

    python figures/fignumbers.py [--out DIR] [--collect]

writes numbers<suffix>.json (key -> value, unit, source, field, formatted,
status). A key whose source is missing is written with
status "pending"; `--strict` turns that into a failure.
`--collect` merges the scalar values figure scripts printed (<name>_plotted.json)
under keys prefixed `fig`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

import common
from common import P, load_json, load_csv, MissingInput

CASE_KEY = OrderedDict([("PH-a05", "phaFive"), ("PH-a08", "phaEight"), ("PH-a10", "phaTen"),
                        ("PH-a12", "phaTwelve"), ("PH-a15", "phaFifteen"),
                        ("PH-Re10595", "reTenFiveNineFive"), ("BFS", "bfs")])
MODE_KEY = {"frozen300": "Frozen", "coupled": "Coupled"}
METRIC_KEY = {"E_whole": "EWhole", "E_recirc": "ERecirc", "reatt_err": "ReattErr",
              "x_reatt": "XReatt", "x_sep": "XSep", "n_regions": "Regions"}
NUM_WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}


@dataclass
class Entry:
    key: str
    source: str
    field: str
    unit: str          # "", "h", "H", "percent" (stored as fraction), "count", "pct" (already percent), "text", "bool"
    digits: int
    fn: Callable[[], Any]


SPEC: "OrderedDict[str, Entry]" = OrderedDict()


def add(key, source, field, unit, digits, fn):
    if not re.fullmatch(r"[A-Za-z]+", key):
        raise ValueError(f"macro key must be letters only: {key}")
    if key in SPEC:
        raise ValueError(f"duplicate key {key}")
    SPEC[key] = Entry(key, source, field, unit, digits, fn)


def _step_str(s):
    if isinstance(s, frozenset):
        return "[" + ",".join(f"{k}={v}" for k, v in sorted(s)) + "]"
    if isinstance(s, tuple):
        return f"[{s[0]}={s[1]}]"
    if isinstance(s, int):
        return f"[{s}]"
    return str(s)


def sel(**match):
    """A selector matching one record of a list on several fields at once."""
    return frozenset(match.items())


def jget(obj, steps):
    for s in steps:
        if isinstance(s, (tuple, frozenset)):
            pairs = sorted(s) if isinstance(s, frozenset) else [(s[0], s[1])]
            hits = [d for d in obj if all(d.get(k) == v for k, v in pairs)]
            if len(hits) != 1:
                raise KeyError(f"selector {_step_str(s)} matched {len(hits)}")
            obj = hits[0]
        else:
            obj = obj[s]
    return obj


def jsrc(key, rel, steps, unit="", digits=4):
    add(key, rel, ".".join(_step_str(s) for s in steps), unit, digits,
        lambda rel=rel, steps=tuple(steps): jget(load_json(P(rel)), steps))


def csrc(key, rel, match, col, unit="", digits=4):
    field = ",".join(f"{k}={v}" for k, v in match.items()) + f":{col}"
    add(key, rel, field, unit, digits,
        lambda rel=rel, match=dict(match), col=col: common.csv_row(load_csv(P(rel)), **match)[col])


def derived(key, formula, deps, fn, unit="", digits=4):
    add(key, "derived", f"{formula} from {', '.join(deps)}", unit, digits,
        lambda deps=tuple(deps), fn=fn: fn(*[get(d) for d in deps]))


_cache: dict = {}


def get(key):
    if key not in _cache:
        v = SPEC[key].fn()
        if isinstance(v, (np.generic,)):
            v = v.item()
        _cache[key] = v
    return _cache[key]


def available(key) -> bool:
    try:
        get(key)
        return True
    except (MissingInput, KeyError, FileNotFoundError):
        return False


# --------------------------------------------------------------------------- #
# Formatting: the one formatter for figure annotations
# --------------------------------------------------------------------------- #

def _fixed(v, d):
    s = f"{v:.{d}f}"
    return "0" if re.fullmatch(r"-?0\.?0*", s) and d == 0 else s


def fmt_value(v, unit, digits, tex=False):
    if unit == "text":
        return str(v)
    if unit == "bool":
        return "yes" if v else "no"
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if unit == "count":
        s = f"{int(round(v)):d}"
        if len(s) > 4:
            sep = "\\," if tex else "\u2009"
            s = re.sub(r"(\d)(?=(\d{3})+$)", r"\1" + sep, s)
        return s
    if unit == "percent":
        v = 100.0 * v
    if unit in ("percent", "pct"):
        s = _fixed(v, digits)
        return s + ("\\%" if tex else " percent")
    av = abs(v)
    if av != 0 and av < 10 ** (-digits):
        e = int(math.floor(math.log10(av)))
        m = v / 10 ** e
        return (f"${m:.1f}\\times 10^{{{e}}}$" if tex else f"{m:.1f} x 10^{e}")
    return _fixed(v, digits)


def text(key):
    e = SPEC[key]
    return fmt_value(get(key), e.unit, e.digits, tex=False)


def tex(key):
    e = SPEC[key]
    return fmt_value(get(key), e.unit, e.digits, tex=True)


# --------------------------------------------------------------------------- #
# The specification
# --------------------------------------------------------------------------- #

def _spec():
    AP = f"{common.E11B}/aposteriori_results.json"
    ST = f"{common.E11B}/steadiness_results.json"
    for case in common.HILLS_RE:
        ck = CASE_KEY[case]
        jsrc(f"{ck}RecircCells", AP, [("case", case), "recirc_cells"], "count", 0)
        jsrc(f"{ck}RefXReatt", AP, [("case", case), "x_reatt_reference"], "h", 3)
        jsrc(f"{ck}RefRegions", AP, [("case", case), "reference_n_regions"], "count", 0)
        for state, sk in (("baseline", "Baseline"), ("inversion", "Inversion")):
            for m, mk in METRIC_KEY.items():
                unit = "count" if m == "n_regions" else ("h" if m in ("reatt_err", "x_reatt", "x_sep") else "")
                jsrc(f"{ck}{sk}{mk}", AP, [("case", case), state, m], unit,
                     0 if unit == "count" else (3 if unit == "h" else 4))
        for mode, mk_ in MODE_KEY.items():
            for m, mk in METRIC_KEY.items():
                unit = "count" if m == "n_regions" else ("h" if m in ("reatt_err", "x_reatt", "x_sep") else "")
                jsrc(f"{ck}{mk_}{mk}", AP, [("case", case), "ml", mode, m], unit,
                     0 if unit == "count" else (3 if unit == "h" else 4))
            for g, gk in (("gain_whole", "GainWhole"), ("gain_recirc", "GainRecirc"),
                          ("gain_reatt", "GainReatt")):
                jsrc(f"{ck}{mk_}{gk}", AP, [("case", case), "ml", mode, g], "percent", 1)
            for s, sk in (("spread_E_whole", "BandWhole"), ("spread_E_recirc", "BandRecirc"),
                          ("spread_reatt", "BandReatt"), ("gainpts_E_whole", "BandPtsWhole"),
                          ("gainpts_E_recirc", "BandPtsRecirc"), ("gainpts_reatt", "BandPtsReatt")):
                unit = "h" if s == "spread_reatt" else ""
                digits = 2 if s.startswith("gainpts") else (4 if unit == "h" else 5)
                jsrc(f"{ck}{mk_}{sk}", ST, [sel(case=case, mode=mode), s], unit, digits)
            for s, sk in (("n_snapshots", "Snapshots"), ("first_time", "FirstTime"),
                          ("last_time", "LastTime")):
                jsrc(f"{ck}{mk_}{sk}", ST, [sel(case=case, mode=mode), s], "count", 0)
        for m, mk in (("EWhole", "Whole"), ("ERecirc", "Recirc"), ("ReattErr", "Reatt")):
            derived(f"{ck}Headroom{mk}", "baseline minus inversion",
                    [f"{ck}Baseline{m}", f"{ck}Inversion{m}"], lambda a, b: a - b,
                    "h" if mk == "Reatt" else "", 3 if mk == "Reatt" else 4)
        for mode, mk_ in MODE_KEY.items():
            derived(f"{ck}{mk_}ExtraRegions",
                    "more reversed-flow regions than the reference",
                    [f"{ck}{mk_}Regions", f"{ck}RefRegions"], lambda a, b: bool(a > b),
                    "bool", 0)
        derived(f"{ck}ReattQuotable", f"reattachment headroom >= {common.REATT_HEADROOM_MIN_H} h",
                [f"{ck}HeadroomReatt"], lambda hr: bool(hr >= common.REATT_HEADROOM_MIN_H), "bool", 0)
        derived(f"{ck}BaselineReattErrorPct", "(baseline x_r - reference x_r) / reference x_r",
                [f"{ck}BaselineXReatt", f"{ck}RefXReatt"],
                lambda a, b: (a - b) / b, "percent", 1)

    # campaign records (seven inversions)
    for case in common.HILLS_RE + [common.BFS]:
        ck = CASE_KEY[case]
        rel = f"{common.E07}/{case}_results.json"
        jsrc(f"{ck}StopReason", rel, ["eki", "stop_reason"], "text")
        jsrc(f"{ck}Iterations", rel, ["eki", "n_iter_run"], "count", 0)
        jsrc(f"{ck}ForwardSolves", rel, ["n_forward_solves"], "count", 0)
        jsrc(f"{ck}FailedSolves", rel, ["n_failed_forward_solves"], "count", 0)
        jsrc(f"{ck}MisfitInitial", rel, ["sanity", "misfit_at_beta1"], "", 2)
        jsrc(f"{ck}MisfitFinal", rel, ["eki", "misfit_history", -1], "", 3)
        jsrc(f"{ck}SpreadFirst", rel, ["eki", "spread_history", 0], "", 3)
        jsrc(f"{ck}SpreadLast", rel, ["eki", "spread_history", -1], "", 3)
        jsrc(f"{ck}TauSquared", rel, ["sanity", "tau2"], "", 3)
        jsrc(f"{ck}WallClockS", rel, ["wall_clock_s"], "", 0)
        # The driver's own timer measures one launch, so it undercounts every
        # resumed run. The table keys below read the log-derived value instead.
        add(f"{ck}WallClockH", "results/wall_clock.json", f"runs.{case}.wall_clock_s / 3600",
            "", 2, lambda case=case: common.run_hours(case)[0])
        add(f"{ck}WallClockResumed", "results/wall_clock.json", f"runs.{case}.resumed",
            "bool", 0, lambda case=case: common.run_hours(case)[1])
        add(f"{ck}Workers", "results/wall_clock.json", f"runs.{case}.workers",
            "", 1, lambda case=case: common.run_workers(case)[0])
        jsrc(f"{ck}NObs", rel, ["n_obs"], "count", 0)
        jsrc(f"{ck}Collapsed", rel, ["eki", "ensemble_collapsed"], "bool", 0)
        if case != common.BFS:
            jsrc(f"{ck}TraceCapture", rel, ["kl_trace_capture_fraction"], "", 3)
            jsrc(f"{ck}RidgeAspect", rel, ["ridge_shape", "aspect_ratio"], "", 2)
            jsrc(f"{ck}RidgeX", rel, ["ridge_shape", "x_centroid"], "h", 2)
            jsrc(f"{ck}RidgeY", rel, ["ridge_shape", "y_centroid"], "h", 2)
            jsrc(f"{ck}UCrest", rel, ["u_crest_ref"], "", 6)
            jsrc(f"{ck}Cells", rel, ["n_cells"], "count", 0)
    jsrc("tauSquared", f"{common.E07}/PH-a10_results.json", ["sanity", "tau2"], "", 3)
    # Median inferred correction over each case's own baseline recirculation.
    # One precision for all of them, so the step can be read straight against
    # the training hills without the reader converting between two roundings.
    jsrc("phaTenMedianBetaRecirc", f"{common.E07}/PH-a10_results.json",
         ["median_beta_recirculation"], "", 3)
    # the mask that median was taken over, which is the driver's baseline
    # recirculation, not the reference reversed-flow mask the a posteriori
    # recirculation error uses
    add("phaTenMedianBetaRecircCells", "results/seed_spread_PH-a10.json",
        "recirculation_base.n_cells", "count", 0,
        lambda: common.seed_spread("PH-a10")["recirculation_base"]["n_cells"])
    for case in ("PH-a05", "PH-a08", "PH-a12", "PH-a15"):
        jsrc(f"{CASE_KEY[case]}MedianBetaRecirc", f"{common.E07}/{case}_results.json",
             ["median_beta_recirculation"], "", 3)
    jsrc("reTenFiveNineFiveMedianBetaRecirc", f"{common.E07}/PH-Re10595_results.json",
         ["median_beta_recirculation"], "", 2)

    # baseline table (five hills)
    BT = "results/baseline_table.csv"
    for case in common.HILLS:
        ck = CASE_KEY[case]
        for col, k, unit, d in (("cells", "MeshCells", "count", 0), ("x_reatt_ref", "TableRefXReatt", "h", 3),
                                ("x_reatt_sa", "TableSaXReatt", "h", 3), ("x_sep_ref", "TableRefXSep", "h", 3),
                                ("x_sep_sa", "TableSaXSep", "h", 3), ("reatt_error_pct", "SaReattErrorPct", "pct", 1),
                                ("n_regions_ref", "TableRefRegions", "count", 0),
                                ("n_regions_sa", "TableSaRegions", "count", 0), ("alpha", "Alpha", "", 1)):
            csrc(f"{ck}{k}", BT, {"case": case}, col, unit, d)
    for case in common.HILLS_RE:
        ck = CASE_KEY[case]
        derived(f"{ck}CrestRe", "u_crest_ref * h / nu (case.json)", [f"{ck}UCrest"],
                lambda u, case=case: u * common.case_cfg(case).h / common.case_cfg(case).nu, "", 0)

    # SST baselines
    SB = "results/sst_baselines.json"
    for case in common.HILLS_RE:
        ck = CASE_KEY[case]
        jsrc(f"{ck}SstEWhole", SB, [case, "SST", "E_U"], "", 4)
        jsrc(f"{ck}SstERecirc", SB, [case, "SST", "E_U_reversed_ref"], "", 4)
        jsrc(f"{ck}SstXReatt", SB, [case, "SST", "bubble", "x_reatt"], "h", 3)
        jsrc(f"{ck}SstRegions", SB, [case, "SST", "bubble", "n_regions"], "count", 0)
        jsrc(f"{ck}ReversedRefCells", SB, [case, "SST", "reversed_ref_cells"], "count", 0)

    # seed ensemble
    # All five hills, PH-a10 included. Its records are named after the variant
    # rather than the case and its region spreads live in their own file, so
    # both go through the readers in common rather than through a path built
    # here; leaving it out is how the figure layer lost the one hill whose
    # recovered reattachment is not reproducible.
    seed_cases = common.SEED_CASES
    for case in seed_cases:
        ck = CASE_KEY[case]
        src = "results/seed_spread_regions.json" if case != "PH-a10" \
            else "results/seed_spread_PH-a10.json"
        for reg, rk in (("recirculation_base", "Recirc"), ("reversed_reference", "Reversed")):
            add(f"{ck}Seed{rk}Cells", src, f"{reg}.n_cells", "count", 0,
                lambda case=case, reg=reg: common.seed_spread(case)[reg]["n_cells"])
            add(f"{ck}Seed{rk}Rms", src, f"{reg}.mean of the pairwise RMS", "", 2,
                lambda case=case, reg=reg: common.seed_spread(case)[reg]["mean_pair_rms_log_beta"])
            add(f"{ck}Seed{rk}MedianSpread", src, f"{reg}.relative spread of medians",
                "percent", 0,
                lambda case=case, reg=reg: common.seed_spread(case)[reg]["relative_spread_of_medians"])
        for seed in (2, 3):
            rel = f"{common.E09}/{common.seed_record_name(case, seed)}_results.json"
            sw = NUM_WORD[seed]
            jsrc(f"{ck}Seed{sw}GainWhole", rel, ["E_U", "whole_field", "gain_fraction"], "percent", 1)
            jsrc(f"{ck}Seed{sw}XReatt", rel, ["bubble", "recovered", "x_reatt"], "h", 3)
            jsrc(f"{ck}Seed{sw}ReattErr", rel, ["reattachment_error", "recovered"], "h", 3)
            jsrc(f"{ck}Seed{sw}MisfitFinal", rel, ["eki", "misfit_history", -1], "", 3)
            jsrc(f"{ck}Seed{sw}Regions", rel, ["bubble", "recovered", "n_regions"], "count", 0)
            jsrc(f"{ck}Seed{sw}StopReason", rel, ["eki", "stop_reason"], "text")
            jsrc(f"{ck}Seed{sw}Iterations", rel, ["eki", "n_iter_run"], "count", 0)
            jsrc(f"{ck}Seed{sw}ForwardSolves", rel, ["n_forward_solves"], "count", 0)
        rel1 = f"{common.E07}/{case}_results.json"
        jsrc(f"{ck}SeedOneGainWhole", rel1, ["E_U", "whole_field", "gain_fraction"], "percent", 1)
        jsrc(f"{ck}SeedOneXReatt", rel1, ["bubble", "recovered", "x_reatt"], "h", 3)
        jsrc(f"{ck}SeedOneReattErr", rel1, ["reattachment_error", "recovered"], "h", 3)
        derived(f"{ck}SeedReattErrSpread", "max - min over the three initial ensembles",
                [f"{ck}Seed{w}ReattErr" for w in ("One", "Two", "Three")],
                lambda *v: max(v) - min(v), "h", 3)
        derived(f"{ck}SeedGainWholeSpreadPts", "100 x (max - min) over seeds 1 to 3",
                [f"{ck}Seed{w}GainWhole" for w in ("One", "Two", "Three")],
                lambda *g: 100.0 * (max(g) - min(g)), "", 1)
        derived(f"{ck}SeedXReattSpread", "max - min over seeds 1 to 3",
                [f"{ck}Seed{w}XReatt" for w in ("One", "Two", "Three")],
                lambda *g: max(g) - min(g), "h", 3)
    rms_keys = [f"{CASE_KEY[c]}Seed{r}Rms" for c in seed_cases for r in ("Recirc", "Reversed")]
    cell_keys = [f"{CASE_KEY[c]}Seed{r}Cells" for c in seed_cases for r in ("Recirc", "Reversed")]
    derived("seedRmsMin", "minimum", rms_keys, lambda *v: min(v), "", 2)
    derived("seedRmsMax", "maximum", rms_keys, lambda *v: max(v), "", 2)
    derived("seedCellsMin", "minimum", cell_keys, lambda *v: min(v), "count", 0)
    derived("seedCellsMax", "maximum", cell_keys, lambda *v: max(v), "count", 0)

    # steadiness summary
    band_keys = [f"{CASE_KEY[c]}{MODE_KEY[m]}BandPts{x}" for c in common.HILLS_RE
                 for m in common.MODES for x in ("Whole", "Recirc", "Reatt")]
    frozen_band_keys = [k for k in band_keys if "Frozen" in k]
    derived("bandPtsMax", "maximum over hill and Reynolds-number rows", band_keys, lambda *v: max(v), "", 2)
    derived("frozenBandPtsMax", "maximum over frozen rows", frozen_band_keys, lambda *v: max(v), "", 2)

    # feature overlap
    FO = "results/feature_overlap.json"
    jsrc("oodThreshold", FO, ["threshold"], "", 4)
    jsrc("oodTrainingCells", FO, ["training_pool_cells"], "count", 0)
    # The threshold is set on a fixed-seed subsample of the training pool, not
    # on every training cell, and a caption that says otherwise overstates it.
    jsrc("oodSubsampleCells", FO, ["subsample"], "count", 0)
    for case in ("PH-a12", "PH-a05", "PH-Re10595", "BFS"):
        ck = CASE_KEY[case]
        jsrc(f"{ck}OodCells", FO, ["held_out", case, "ood_fraction_cells"], "percent", 1)
        jsrc(f"{ck}OodVolume", FO, ["held_out", case, "ood_fraction_volume"], "percent", 1)
        jsrc(f"{ck}OodNCells", FO, ["held_out", case, "n_cells"], "count", 0)
        for reg, rk in (("recirculation", "Recirc"), ("attached_bl", "Attached"), ("core", "Core"),
                        ("shear_layer", "Shear")):
            jsrc(f"{ck}Ood{rk}NCells", FO, ["held_out", case, "regions", reg, "n_cells"], "count", 0)
            jsrc(f"{ck}Ood{rk}Cells", FO, ["held_out", case, "regions", reg, "ood_fraction_cells"],
                 "percent", 1)
    for g, gk in (("gain_whole", "Whole"), ("gain_reatt", "Reatt")):
        for s, sk in (("pearson_r", "Pearson"), ("spearman_rho", "Spearman"), ("pearson_p", "PearsonP"),
                      ("spearman_p", "SpearmanP"), ("n_used", "NUsed")):
            jsrc(f"ood{sk}{gk}", FO, ["ood_vs_gain_correlation", g, s],
                 "count" if s == "n_used" else "", 0 if s == "n_used" else 2)
    jsrc("oodCorrelationN", FO, ["ood_vs_gain_correlation", "n"], "count", 0)

    # regression
    FI = "results/feature_importance.csv"
    for i in range(1, 8):
        csrc(f"importanceEta{NUM_WORD[i]}", FI, {"feature": f"eta{i}"}, "mean_increase", "", 3)
    RT = "results/regression_table.csv"
    split_key = {"train_pooled": "Train", "loco_PH-a08": "LocoPhaEight", "loco_PH-a10": "LocoPhaTen",
                 "loco_PH-a15": "LocoPhaFifteen", "heldout_PH-a12": "HeldPhaTwelve",
                 "heldout_PH-a05": "HeldPhaFive"}
    # The pre-registered input set carries no set token in its key, so the keys
    # that were already in use keep their names; the two ablation sets add one.
    FEATURE_SET_KEY = OrderedDict([("all7", ""), ("eta145", "ThreeInput"),
                                   ("no_eta37", "NoEtaThreeSeven")])
    for model in ("MLP", "RF", "GBT"):
        for fs, fk in FEATURE_SET_KEY.items():
            for split, sk in split_key.items():
                cols = [("r2_whole", "RTwoWhole")]
                if fs == "all7":
                    cols.append(("r2_recirc_only", "RTwoRecirc"))
                for col, colk in cols:
                    csrc(f"reg{model.capitalize()}{fk}{sk}{colk}", RT,
                         {"feature_set": fs, "model": model, "split": split,
                          "variant": "B"}, col, "", 3)

    # Reduced-input ablation, a posteriori at the full training budget. The
    # discussion sets these against the pre-registered set case by case, so
    # each one is a key rather than a sentence.
    RED3 = "experiments/aposteriori_reduced_eta145/aposteriori_results.json"
    for case in common.HILLS_RE:
        ck = CASE_KEY[case]
        CK = ck[0].upper() + ck[1:]
        for mode, mk_ in MODE_KEY.items():
            jsrc(f"redThree{CK}{mk_}GainWhole", RED3,
                 [("case", case), "ml", mode, "gain_whole"], "percent", 1)
            jsrc(f"redThree{CK}{mk_}EWhole", RED3,
                 [("case", case), "ml", mode, "E_whole"], "", 4)
            jsrc(f"redThree{CK}{mk_}Regions", RED3,
                 [("case", case), "ml", mode, "n_regions"], "count", 0)

    # PH-Re10595 topology, SpaRTA, gate
    TP = "results/re10595_topology.json"
    for st, sk in (("LES reference", "Les"), ("baseline SA", "Sa"), ("inverted (frozen beta)", "Inv"),
                   ("ML coupled", "Coupled"), ("ML frozen300", "Frozen")):
        for m, mk in (("x_sep", "XSep"), ("x_reatt", "XReatt"), ("n_regions", "Regions")):
            jsrc(f"topo{sk}{mk}", TP, [st, m], "count" if m == "n_regions" else "h", 0 if m == "n_regions" else 3)
    for st, sk in (("inverted (frozen beta)", "Inv"), ("ML coupled", "Coupled")):
        jsrc(f"topo{sk}SecondaryStart", TP, [st, "secondary", 0, 0], "h", 2)
        jsrc(f"topo{sk}SecondaryEnd", TP, [st, "secondary", 0, 1], "h", 2)
    SP = "results/sparta_re10595.json"
    for st, sk in (("SST baseline", "Sst"), ("SpaRTA M(1) consistent, xi 0.1", "SpartaOne"),
                   ("SpaRTA M(2) consistent, xi 0.1", "SpartaTwo")):
        jsrc(f"spRe{sk}EWhole", SP, [st, "E_U"], "", 4)
        jsrc(f"spRe{sk}ERecirc", SP, [st, "E_U_reversed_ref"], "", 4)
        jsrc(f"spRe{sk}XReatt", SP, [st, "bubble", "x_reatt"], "h", 3)
        jsrc(f"spRe{sk}Regions", SP, [st, "bubble", "n_regions"], "count", 0)
        jsrc(f"spRe{sk}Time", SP, [st, "time"], "text")
    jsrc("spReReversedCells", SP, ["SST baseline", "reversed_ref_cells"], "count", 0)
    for sk in ("SpartaOne", "SpartaTwo"):
        derived(f"spRe{sk}RedWhole", "(E_SST - E) / E_SST", ["spReSstEWhole", f"spRe{sk}EWhole"],
                lambda a, b: (a - b) / a, "percent", 1)
        derived(f"spRe{sk}RedRecirc", "(E_SST - E) / E_SST", ["spReSstERecirc", f"spRe{sk}ERecirc"],
                lambda a, b: (a - b) / a, "percent", 1)
        derived(f"spRe{sk}RedReatt", "(|xr_SST - xr_LES| - |xr - xr_LES|) / |xr_SST - xr_LES|",
                ["spReSstXReatt", f"spRe{sk}XReatt", "topoLesXReatt"],
                lambda s, m, r: (abs(s - r) - abs(m - r)) / abs(s - r), "percent", 1)
    GT = "results/sparta_gate_re10595.json"
    jsrc("gateRatioCell", GT, ["gate", "ratio_cell"], "", 3)
    jsrc("gateRatioVolume", GT, ["gate", "ratio_volume"], "", 3)
    jsrc("gatePassed", GT, ["gate", "passed"], "bool", 0)
    jsrc("gateBandLow", GT, ["gate_band", 0], "", 2)
    jsrc("gateBandHigh", GT, ["gate_band", 1], "", 2)
    jsrc("gatePublishedOne", GT, ["published_ratios_PH10595", "M1"], "", 3)
    jsrc("gatePublishedTwo", GT, ["published_ratios_PH10595", "M2"], "", 3)
    jsrc("gateTwoRatioCell", GT, ["cases", "PH-Re10595_SpaRTA_M2c_xi01", "ratio_cell"], "", 3)
    jsrc("gateTwoRatioVolume", GT, ["cases", "PH-Re10595_SpaRTA_M2c_xi01", "ratio_volume"], "", 3)

    # TBNN
    TA = "results/tbnn_apriori.json"
    TP2 = "results/tbnn_aposteriori.json"
    for case in common.HILLS:
        ck = CASE_KEY[case]
        jsrc(f"{ck}TbnnFrobSst", TA, ["cases", case, "metrics", "SST", "whole", "frob6_rmse_cell"], "", 3)
        jsrc(f"{ck}TbnnFrobTbnn", TA, ["cases", case, "metrics", "TBNN", "whole", "frob6_rmse_cell"], "", 3)
        jsrc(f"{ck}TbnnLabelCells", TA, ["cases", case, "metrics", "SST", "whole", "n_cells"], "count", 0)
    for case in common.HILLS_RE:
        ck = CASE_KEY[case]
        jsrc(f"{ck}TbnnFrozenDivergedAt", TP2, [("case", case), "runs", "frozen300", "primary_diverged_at"],
             "count", 0)
        jsrc(f"{ck}TbnnCoupledStatus", TP2, [("case", case), "runs", "coupled", "status"], "text")
    jsrc("tbnnNetwork", "results/tbnn_training.json", ["settings", "network"], "text")

    # backward-facing step
    BR = f"{common.E07}/BFS_results.json"
    for st, sk in (("baseline", "Baseline"), ("inversion", "Inversion")):
        for m, mk, unit, d in (("E_prof", "EProf", "", 4), ("E_prof_low", "EProfLow", "", 4),
                               ("E_cf", "ECf", "", 4), ("x_r", "Xr", "H", 3), ("x_r_error", "XrErr", "H", 3),
                               ("n_regions", "Regions", "count", 0),
                               ("E_prof_strict_reversed", "EProfStrict", "", 3)):
            jsrc(f"bfs{sk}{mk}", BR, ["metrics", st, m], unit, d)
    for m, mk in (("E_prof", "EProf"), ("E_prof_low", "EProfLow"), ("E_cf", "ECf"), ("x_r_error", "XrErr")):
        jsrc(f"bfsResolution{mk}", BR, ["metrics", "resolution", m], "H" if m == "x_r_error" else "", 4)
        jsrc(f"bfsHeadroom{mk}", BR, ["metrics", "headroom", m, "headroom"], "H" if m == "x_r_error" else "", 4)
        jsrc(f"bfsMeaningful{mk}", BR, ["metrics", "headroom", m, "meaningful"], "bool", 0)
    for m, mk in (("profile_points", "ProfilePoints"), ("low_points", "LowPoints"), ("cf_points", "CfPoints"),
                  ("strict_reversed_points", "StrictPoints"), ("window_cells", "WindowCells")):
        jsrc(f"bfs{mk}", BR, ["metrics", "counts", m], "count", 0)
    # The step's inferred correction over its own reversed-flow region, so the
    # prose can set it beside the hills' medians rather than assert a contrast.
    for reg, rk in (("recirculation", "Recirc"), ("attached_bl", "Attached"),
                    ("core", "Core")):
        jsrc(f"bfsMedianBeta{rk}", BR, ["metrics", "region_medians", reg, "median_beta"],
             "", 3)
        jsrc(f"bfsMedianBeta{rk}Cells", BR,
             ["metrics", "region_medians", reg, "n_cells"], "count", 0)
    jsrc("bfsTraceCapture", BR, ["kl", "trace_capture_40"], "", 3)
    jsrc("bfsMeshCells", BR, ["n_cells"], "count", 0)
    jsrc("bfsURef", BR, ["u_ref"], "", 4)
    BA = [("case", "BFS")]
    for variant, vk, rel in (("B", "", AP), ("A", "VariantA", f"{common.E12A}/aposteriori_results.json")):
        for mode, mk_ in MODE_KEY.items():
            for m, mk, unit, d in (("E_prof", "EProf", "", 4), ("E_prof_low", "EProfLow", "", 4),
                                   ("E_cf", "ECf", "", 4), ("x_r", "Xr", "H", 3),
                                   ("x_r_error", "XrErr", "H", 3), ("n_regions", "Regions", "count", 0),
                                   ("final_time", "FinalTime", "text", 0)):
                jsrc(f"bfs{vk}{mk_}{mk}", rel, BA + ["ml", mode, m], unit, d)
            jsrc(f"bfs{vk}{mk_}GainCf", rel, BA + ["ml", mode, "gain_E_cf", "gain"], "percent", 1)
    for mode, mk_ in MODE_KEY.items():
        jsrc(f"bfs{mk_}BandXrErr", ST, [sel(case="BFS", mode=mode), "spread_x_r_error"], "H", 5)
        jsrc(f"bfs{mk_}BandPtsCf", ST, [sel(case="BFS", mode=mode), "gainpts_E_cf"], "", 3)
        jsrc(f"bfs{mk_}BandExceeds", ST, [sel(case="BFS", mode=mode), "exceeds_quoting_resolution"],
             "bool", 0)
        jsrc(f"bfs{mk_}BandLastTime", ST, [sel(case="BFS", mode=mode), "last_time"], "count", 0)
        jsrc(f"bfs{mk_}BandSnapshots", ST, [sel(case="BFS", mode=mode), "n_snapshots"],
             "count", 0)
        jsrc(f"bfs{mk_}BandFirstTime", ST, [sel(case="BFS", mode=mode), "first_time"],
             "count", 0)
        jsrc(f"bfs{mk_}BandSpreadCf", ST, [sel(case="BFS", mode=mode), "spread_E_cf"],
             "", 6)

    # verification
    VF = "results/verification_flatplate.json"
    jsrc("flatplateCf", VF, ["cf_at_x097"], "", 6)
    jsrc("flatplateTime", VF, ["time"], "text")
    jsrc("flatplateRelDiff", VF, ["comparisons", "FUN3D incompressible SA, N=13056 (same grid)",
                                  "relative_difference"], "percent", 3)
    for lvl, lk in (("l3_re36k", "LThree"), ("l2", "LTwo")):
        rel = f"results/verification_bfs_{lvl}.json"
        jsrc(f"step{lk}Xr", rel, ["xr_wall_shear"], "H", 3)
        jsrc(f"step{lk}RelDiff", rel, ["relative_difference_vs_cfl3d"], "percent", 2)
        jsrc(f"step{lk}Time", rel, ["time"], "text")
        jsrc(f"step{lk}Cells", rel, ["n_cells"], "count", 0)
        jsrc(f"step{lk}ReH", rel, ["inflow", "Re_H"], "", 0)
    # The grid gate rests on the difference between the two grids' own
    # reattachment points, which is not either row's difference from the
    # published value, so it is its own key rather than a number in a sentence.
    derived("stepGridRelDiff", "|xr(coarse) - xr(fine)| / xr(coarse)",
            ["stepLThreeXr", "stepLTwoXr"],
            lambda a, b: abs(a - b) / abs(a), "percent", 2)
    jsrc("stepCflXr", "results/verification_bfs_l3_re36k.json", ["xr_cfl3d_sa_from_shipped_cf"], "H", 3)
    jsrc("stepExpXr", "results/verification_bfs_l3_re36k.json", ["experiment", "xr"], "H", 2)
    jsrc("stepExpXrUnc", "results/verification_bfs_l3_re36k.json", ["experiment", "uncertainty"], "H", 2)

    # twin
    TW = f"{common.E02}/results.json"
    jsrc("twinRatio", TW, ["E_U_ratio_recovered_over_baseline"], "", 4)
    jsrc("twinTargetMisfit", TW, ["eki", "target_misfit"], "", 3)
    jsrc("twinIterations", TW, ["eki", "n_iter_run"], "count", 0)
    jsrc("twinStopReason", TW, ["eki", "stop_reason"], "text")
    jsrc("twinCorrelation", TW, ["correlation_logbeta_recovered_vs_true"], "", 2)
    jsrc("twinMisfitFinal", TW, ["eki", "misfit_history", -1], "", 2)
    jsrc("twinMisfitFirst", TW, ["eki", "misfit_history", 0], "", 2)
    jsrc("twinForwardSolves", TW, ["chained_restart_verification", "total_forward_solves"],
         "count", 0)
    add("twinWallClockH", "results/wall_clock.json", "runs.twin.wall_clock_s / 3600",
        "", 2, lambda: common.run_hours("twin")[0])

    # interpolated LES
    IN = "results/re10595_interpolation.json"
    jsrc("reInterpRmsU", IN, ["heldout_rms_u_over_Ub"], "percent", 2)
    jsrc("reInterpNearestCells", IN, ["nearest_fallback_cells"], "count", 0)

    # weights
    add("weightsFullHash", "results/weights/mlp_all7.txt", "sha256 (first 16 hex)", "text", 0,
        lambda: common.sha256(common.need(P("results/weights/mlp_all7.txt")))[:16])
    add("weightsReducedHash", "results/reduced_budget/sha256.txt", "mlp_all7.txt line (first 16 hex)",
        "text", 0, lambda: next(l.split()[0] for l in common.need(
            P("results/reduced_budget/sha256.txt")).read_text(encoding="utf-8").splitlines()
            if l.strip().endswith("weights/mlp_all7.txt"))[:16])


_spec()


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #

def _jsonable(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _collect_plotted(outdir, suffix):
    extra = OrderedDict()
    for f in sorted(Path(outdir).glob(f"*{suffix}_plotted.json")):
        fig = f.name.split("_")[0]
        d = json.loads(f.read_text(encoding="utf-8"))
        for k, v in sorted(d.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            key = "fig" + fig + "".join(p.capitalize() for p in re.split(r"[^A-Za-z]+", k) if p)
            key = re.sub(r"[^A-Za-z]", "", key)
            extra[key] = dict(value=v, unit="", source=f"figures/{fig}", field=k)
    return extra


def build(outdir, strict=False, collect=False):
    import style
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sfx = style.SUFFIX
    out = OrderedDict()
    pending = []
    for key, e in SPEC.items():
        rec = dict(unit=e.unit, source=e.source, field=e.field, digits=e.digits)
        try:
            v = get(key)
            rec.update(value=_jsonable(v), formatted=text(key), tex=tex(key), status="ok")
        except (MissingInput, KeyError, FileNotFoundError, IndexError) as exc:
            rec.update(value=None, status="pending", reason=str(exc))
            pending.append(key)
        out[key] = rec
    if collect:
        for k, rec in _collect_plotted(outdir, sfx).items():
            rec.update(status="ok", formatted=str(rec["value"]), tex=str(rec["value"]))
            out[k] = rec
    (outdir / f"numbers{sfx}.json").write_text(json.dumps(out, indent=1, allow_nan=False),
                                             encoding="utf-8")
    print(f"numbers: {len(out) - len(pending)} available, {len(pending)} pending")
    for k in pending:
        print(f"  pending {k}: {out[k]['reason']}")
    if strict and pending:
        return 1
    return 0


def main():
    import style
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(style.OUTDIR))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    sys.exit(build(a.out, strict=a.strict, collect=a.collect))


if __name__ == "__main__":
    main()
