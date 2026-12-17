"""make_all.py: one command that rebuilds every figure and gates them.

    python figures/make_all.py [--only F05 F06] [--allow-missing] [--out DIR]
                               [--verify-repro]

Order: the numbers layer, every figure script in its own process so one failure is
isolated, then the clipping gate and a manifest with the hash of every input and output.
Exit non-zero on any failure, including a single clipped figure.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import common as C
import style

HERE = Path(__file__).resolve().parent
FIGURES = ["F01_geometry", "F02_baseline", "F03_eki", "F04_corrections",
           "F05_profiles", "F06_topology", "F07_nonuniqueness", "F08_features",
           "F09_regression", "F10_aposteriori", "F11_reynolds", "F12_step",
           "F13_overlap", "F14_comparison", "A1_verification", "A2_twin",
           "A3_features_rest", "A4_skin_friction", "A5_kl_modes", "A6_budget",
           "A7_ensemble_cost"]
TITLES = {
    "F01_geometry": "the two geometries and where the data sit",
    "F02_baseline": "the baseline bubble against the reference",
    "F03_eki": "convergence of the seven inversions",
    "F04_corrections": "the inferred correction on the five slopes",
    "F05_profiles": "velocity profiles, training and held out",
    "F06_topology": "reversed flow along the lower wall",
    "F07_nonuniqueness": "three inversions of one slope",
    "F08_features": "correction against the four leading features",
    "F09_regression": "how well the network reproduces the correction",
    "F10_aposteriori": "what the learned closure recovers",
    "F11_reynolds": "the Reynolds-number hold-out",
    "F12_step": "the closure carried across to the step",
    "F13_overlap": "feature distance and whether it predicts anything",
    "F14_comparison": "beside a published algebraic model and a tensor network",
    "A1_verification": "the two published verification cases",
    "A2_twin": "the twin experiment",
    "A3_features_rest": "the three remaining features",
    "A4_skin_friction": "skin friction on two slopes",
    "A5_kl_modes": "the shapes the correction is built from",
    "A6_budget": "what the longer training budget changed",
    "A7_ensemble_cost": "what a larger ensemble bought",
}


def run(cmd, label):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(C.FIML_ROOT), capture_output=True, text=True)
    dt = time.time() - t0
    out = (p.stdout or "") + (p.stderr or "")
    print(out, end="" if out.endswith("\n") or not out else "\n")
    return dict(label=label, returncode=p.returncode, seconds=round(dt, 2),
                output=out)


def hashes(paths):
    out = {}
    for p in sorted(set(paths)):
        f = C.FIML_ROOT / p
        if f.exists() and f.is_file():
            out[p] = C.sha256(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", default=str(style.OUTDIR))
    ap.add_argument("--verify-repro", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-u"]
    failures, records = [], []

    r = run(py + ["figures/fignumbers.py", "--out", str(out)], "numbers")
    records.append(r)
    if r["returncode"]:
        failures.append("numbers")

    names = a.only or FIGURES
    figures = {}
    for name in names:
        script = f"{name}.py"
        cmd = py + [f"figures/{script}", "--out", str(out)]
        if a.allow_missing:
            cmd.append("--partial")
        r = run(cmd, name)
        records.append(r)
        rec = dict(script=f"figures/{script}", seconds=r["seconds"],
                   returncode=r["returncode"])
        inputs_file = out / f"{name}{style.SUFFIX}_inputs.json"
        if inputs_file.exists():
            info = json.loads(inputs_file.read_text(encoding="utf-8"))
            rec["status"] = info["status"]
            rec["partial"] = info["partial"]
            rec["missing_optional"] = info["missing_optional"]
            rec["inputs"] = hashes(info["inputs"])
        rec["outputs"] = hashes([
            str((out / f"{name}{style.SUFFIX}.{ext}").relative_to(C.FIML_ROOT))
            for ext in ("pdf", "png")])
        figures[name] = rec
        if r["returncode"]:
            failures.append(name)

    r = run(py + ["figures/check_clip.py", str(out)], "clip gate")
    records.append(r)
    clipped = None
    for line in r["output"].splitlines():
        if line.startswith("clipped figures:"):
            clipped = int(line.split(":")[1])
    if r["returncode"] or clipped is None or clipped > 0:
        failures.append("clip gate")

    manifest = dict(figures=figures, stages=records, clipped=clipped, failures=failures,
                    draft=style.DRAFT)
    (out / f"manifest{style.SUFFIX}.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")

    lines = ["# Figures", "",
             "Generated by `figures/make_all.py`. Do not edit by hand.", "",
             "| figure | what it shows | script | status | seconds |",
             "| --- | --- | --- | --- | --- |"]
    for name in FIGURES:
        rec = figures.get(name, {})
        lines.append(f"| {name.split('_')[0]} | {TITLES[name]} | "
                     f"`figures/{name}.py` | {rec.get('status', 'not built')} | "
                     f"{rec.get('seconds', '')} |")
    lines += ["", f"Clipped figures: {clipped}."]
    (HERE / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("")
    print(f"clipped figures: {clipped}")
    if failures:
        print("FAILED: " + ", ".join(failures))
        return 1
    print("all stages passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
