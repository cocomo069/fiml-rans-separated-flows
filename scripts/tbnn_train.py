#!/usr/bin/env python3
"""tbnn_train.py: train the 2-D TBNN on the DNS anisotropy of the training hills.

    python -u scripts/tbnn_train.py                      # PH-a08, PH-a10, PH-a15 SST baselines, 5 seeds
    python -u scripts/tbnn_train.py --time PH-a10=7000   # pin a baseline time
    python -u scripts/tbnn_train.py --entries-json e.json --out-weights ... --out-json ... --no-gates
                                                       # tooling smoke run on other data

Steps: assemble the pooled dataset (label-valid cells, mu, sigma, s, S-cap diagnostic); train every
seed with the reference early-stopping rule on a fixed 80/20 cell split; pick the seed with the lowest
validation RMSE; export results/weights/tbnn_2d.txt; gate V5 (float64 export check, 1e-6); gate V6
(in-sample RMSE of b_TBNN below b_SST for xx, xy, yy, zz on the training cells, and validation RMSE
within 10 percent of training RMSE). Writes results/tbnn_training.json and merges V5 and V6 into
results/tbnn_verification.json. Threads: --threads (default 2); the caller keeps simpleFoam processes
plus threads at six or fewer.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from fiml import tbnn  # noqa: E402

COMP = {"xx": 0, "xy": 1, "yy": 3, "zz": 5}


def _merge():
    spec = importlib.util.spec_from_file_location("tbnn_compare", R / "scripts" / "tbnn_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.merge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(tbnn.TRAINING_HILLS))
    ap.add_argument("--time", action="append", default=[], help="CASE=TIME")
    ap.add_argument("--entries-json", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--max-epochs", type=int, default=2000)
    ap.add_argument("--min-epochs", type=int, default=1000)
    ap.add_argument("--interval", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-weights", default=str(R / "results" / "weights" / "tbnn_2d.txt"))
    ap.add_argument("--out-json", default=str(R / "results" / "tbnn_training.json"))
    ap.add_argument("--verification-json", default=str(R / "results" / "tbnn_verification.json"))
    ap.add_argument("--no-gates", action="store_true", help="do not merge V5/V6 into the verification JSON")
    a = ap.parse_args()

    if a.entries_json:
        entries = json.loads(Path(a.entries_json).read_text())
    else:
        time_of = dict(t.split("=", 1) for t in a.time)
        entries = tbnn.training_entries(a.cases, time_of)
    for e in entries:
        if str(e["time"]) == "0":
            print(f"ABORT: {e['sst_case']} has no solution time (SST baseline not run yet)", file=sys.stderr)
            return 2
    print("dataset:", json.dumps(entries, indent=1))
    data = tbnn.assemble_dataset(entries)
    print(f"pooled cells {len(data['X'])}, mu {data['mu']}, sigma {data['sigma']}, s {data['s']}")

    best, models, records = tbnn.select_seed(data, a.seeds, max_epochs=a.max_epochs, min_epochs=a.min_epochs,
                                             interval=a.interval, batch=a.batch, n_threads=a.threads)
    model = models[best]
    sha = tbnn.export_tbnn_weights(model, a.out_weights, data["mu"], data["sigma"], data["s"])
    print(f"seed {best} selected (validation RMSE {records[best]['val_rmse']:.5f}); exported {a.out_weights} sha256 {sha}")

    # V5: export round trip on the pooled training cells
    try:
        v5_err = tbnn.check_export(model, a.out_weights, data["X"], data["T"], data["mu"], data["sigma"], data["s"])
        v5 = dict(max_abs=v5_err, n_cells=int(len(data["X"])), pass_=True)
    except AssertionError as exc:
        v5 = dict(error=str(exc), pass_=False)

    # V6: in-sample against Boussinesq, and the training-validation gap
    ev = tbnn.eval_exported_tbnn(a.out_weights, data["X"][:, 0], data["X"][:, 1], data["T"], clip_realizable=True)
    itr, iva = tbnn.split_cells(len(data["X"]), split_seed=records[best]["split_seed"])
    comp = {}
    for name, c in COMP.items():
        r_t = float(np.sqrt(np.mean((ev["b"][itr, c] - data["Y"][itr, c]) ** 2)))
        r_s = float(np.sqrt(np.mean((data["bSST"][itr, c] - data["Y"][itr, c]) ** 2)))
        comp[name] = dict(rmse_tbnn=r_t, rmse_sst=r_s, beats_sst=r_t < r_s)
    gap = records[best]["gap"]
    v6 = dict(components=comp, train_rmse=records[best]["train_rmse"], val_rmse=records[best]["val_rmse"],
              gap=gap, pass_=bool(all(v["beats_sst"] for v in comp.values()) and gap <= 0.10))

    x_raw = (data["X"] - data["mu"]) / data["sigma"]
    x_tr = np.clip(x_raw[itr], -tbnn.INV_CLIP, tbnn.INV_CLIP)
    out = dict(
        created=dt.datetime.now().isoformat(timespec="seconds"), entries=entries, per_case=data["per_case"],
        n_pooled=int(len(data["X"])), mu=data["mu"].tolist(), sigma=data["sigma"].tolist(), s=data["s"].tolist(),
        s_cap_diagnostic=data["cap"], seeds=a.seeds, best_seed=best,
        records={str(k): v for k, v in records.items()},
        settings=dict(max_epochs=a.max_epochs, min_epochs=a.min_epochs, interval=a.interval, batch=a.batch,
                      lr=1e-2, lr_min=1e-4, split="80/20 random cells, split seed 0, independent of the init seed",
                      network="2-20-20-3 leaky ReLU 0.1, He-uniform", loss="nine-component mean squared error"),
        weights=a.out_weights, weights_sha256=sha,
        training_input_range=dict(x_min=x_tr.min(axis=0).tolist(), x_max=x_tr.max(axis=0).tolist()),
        clip_diagnostics=dict(invariant_clipped_cells=ev["n_inv_clipped"], realizability_clipped_cells=ev["n_real_clipped"],
                              n_cells=int(len(data["X"]))),
        V5=v5, V6=v6,
    )
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(dict(V5=v5, V6=v6), indent=1, default=float))
    if not a.no_gates:
        merge = _merge()
        for gate, res in (("V5", v5), ("V6", v6)):
            for k, v in res.items():
                merge(a.verification_json, gate, "pass" if k == "pass_" else k, v)
    return 0 if (v5["pass_"] and v6["pass_"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
