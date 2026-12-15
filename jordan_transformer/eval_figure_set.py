"""
Evaluate the two classical baselines and the network seeds on the set of
the accuracy-vs-m figure (Fig. 3 of the paper, Sec. 5.2), ``fig_d{d}.npz`` of ``make_data.py --kind fig``
(plan ``plans/2026-12-09_figure_set_d50.md``). Nothing is re-tuned:

- baselines (``baselines.predict``) at the tolerances tau* tuned on the
  validation set (``--baselines``/tau_d{d}.csv);
- network: every run directory of ``--runs`` (one per training seed) with
  its checkpoint ``checkpoints/model_jordan_modified.pth`` and its tuned
  quantile level alpha* (``results/alpha_d{d}.csv``).

The set is stored in independent parts ``fig_s{p}_d{d}.npz`` (``--parts``).
Writes ``--out``/results_fig_{d}.csv (baselines, columns as in
``baselines.test_frame``) and ``--out``/seed{i}/results_fig_{d}.csv (network,
columns as in ``jordan.evaluate``), rows in the order of the parts; per-part
files in ``--out``/parts make the run resumable.

``--check-test N`` instead evaluates the first run on N random rows of the
test set ``test_d{d}.npz`` and compares with its stored ``results_{d}.csv``
(plan, Verification 1).

Run from the repository root, with JORDAN_POWERS=double as in the final run:
    JORDAN_DATA_DIR=runs/figure_set/data JORDAN_POWERS=double \\
    python -m jordan_transformer.eval_figure_set --d 50 \\
        --baselines runs/final/final_baselines \\
        --runs runs/final2/final_548965/seed{0..4} --out runs/figure_set
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from jordanutils import get_device
from jordan_transformer.baselines import load_raw, predict, test_frame
from jordan_transformer.jordan import (
    POWERS_PRECISION,
    WORKERS,
    data_path,
    evaluate,
    load_model,
    prepare_dataset,
    save_results,
)

CHUNK = 10_000  # matrices whose network inputs are prepared at once (memory)


def run_alpha(run, d):
    """alpha* of the run (seed) for dimension d, as stored by tuned_alpha."""
    return float(
        pd.read_csv(os.path.join(run, "results", f"alpha_d{d}.csv"))["alpha"][0]
    )


def evaluate_runs(runs, raw, d, device):
    """
    Network predictions of every run (seed) on the raw set ``raw``
    (``baselines.load_raw``). The network inputs (``prepare_dataset``: Schur
    forms, targets) are prepared in chunks of ``CHUNK`` rows, once per chunk
    for all runs, to bound memory; ``evaluate`` is applied per chunk.

    Returns:
        list (one per run) of dicts as returned by ``evaluate``, rows in the
        order of ``raw``.
    """
    models = [
        load_model(
            os.path.join(run, "checkpoints", "model_jordan_modified.pth"),
            device=device,
        )
        for run in runs
    ]
    alphas = [run_alpha(run, d) for run in runs]
    out = [None] * len(runs)
    n = len(raw["m_gen"])
    for start in range(0, n, CHUNK):
        data = prepare_dataset({k: v[start : start + CHUNK] for k, v in raw.items()})
        for i, (model, alpha) in enumerate(zip(models, alphas)):
            res = evaluate(model, data, device, alpha)
            if out[i] is None:
                out[i] = res
            else:
                for key in res:
                    out[i][key].extend(res[key])
        print(f"  {min(start + CHUNK, n)} / {n}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--d", type=int, default=50)
    parser.add_argument("--baselines", required=True, help="dir with tau_d{d}.csv")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=os.path.join("runs", "figure_set"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--check-test", type=int, default=0)
    parser.add_argument("--parts", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    # The final run computed the powers in float64; single precision would
    # change the network input (results 2026-10-24, §2).
    assert POWERS_PRECISION == "double", "set JORDAN_POWERS=double"

    d = args.d
    device = get_device()

    if args.check_test:
        run = args.runs[0]
        raw = load_raw(data_path("test", d))
        rows = np.sort(
            np.random.default_rng(0).choice(
                len(raw["m_gen"]), args.check_test, replace=False
            )
        )
        raw = {k: v[rows] for k, v in raw.items()}
        res = evaluate_runs([run], raw, d, device)[0]
        stored = pd.read_csv(os.path.join(run, "results", f"results_{d}.csv"))
        stored = stored.iloc[rows]
        assert (np.array(res["lower_class"]) == stored["lower_class"].values).all()
        for col in ["pred_class", "pred_alpha"]:
            diff = int(np.sum(np.array(res[col]) != stored[col].values))
            print(f"{col}: {diff} of {len(rows)} predictions differ from stored")
        return

    # The set is stored in independent parts fig_s{p}_d{d}.npz (memory);
    # each part is evaluated and saved on its own, then all are concatenated.
    tau = pd.read_csv(os.path.join(args.baselines, f"tau_d{d}.csv")).iloc[0]
    base_parts, net_parts = [], [[] for _ in args.runs]
    for part in args.parts:
        t0 = time.time()
        raw = load_raw(data_path("fig", d, part))
        # Baselines at the tuned tolerances.
        path = os.path.join(args.out, "parts", f"baselines_s{part}_{d}.csv")
        if not os.path.exists(path):
            rank, stair = predict(
                raw["A"],
                np.array([tau["tau_rank"]]),
                np.array([tau["tau_staircase"]]),
                args.workers,
            )
            os.makedirs(os.path.dirname(path), exist_ok=True)
            test_frame(raw, rank[:, 0], stair[:, 0]).to_csv(path, index=False)
        base_parts.append(pd.read_csv(path))
        # Network seeds, each with its own alpha*.
        paths = [
            os.path.join(args.out, "parts", f"seed{i}_s{part}_{d}.csv")
            for i in range(len(args.runs))
        ]
        if not all(os.path.exists(q) for q in paths):
            for res, q in zip(evaluate_runs(args.runs, raw, d, device), paths):
                save_results(res, q)
        for i, q in enumerate(paths):
            net_parts[i].append(pd.read_csv(q))
        print(f"part {part}: {len(raw['m_gen'])} matrices, {time.time() - t0:.0f} s")
        del raw

    path = os.path.join(args.out, f"results_fig_{d}.csv")
    pd.concat(base_parts, ignore_index=True).to_csv(path, index=False)
    print(
        f"{path}: baselines at tau_rank={tau['tau_rank']}, "
        f"tau_staircase={tau['tau_staircase']}"
    )
    for i, frames in enumerate(net_parts):
        path = os.path.join(args.out, f"seed{i}", f"results_fig_{d}.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print(f"{path}: alpha*={run_alpha(args.runs[i], d)}")


if __name__ == "__main__":
    main()
