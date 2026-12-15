"""
In-distribution test (Sec. 5.1) of the Phase 1 model on the dimensions
``--dims`` (default ``PHASE1_DIMENSIONS``).

Loads ``BASE_CHECKPOINT`` (or ``EXTENDED_CHECKPOINT`` with ``--checkpoint
extended``, e.g. to re-evaluate a finished run on all its dimensions; the
Phase 1 parameters are frozen in Phase 2, so both give the same Phase 1
outputs). For every dimension it tunes the quantile level alpha* on the
validation set (``jordan.tuned_alpha``, plan 2026-10-24 §8.2), reads the test
set ``test_d{d}.npz`` of ``make_data.py`` and writes
``RESULTS_DIR/results_{d}.csv`` (columns: see ``jordan.RESULT_COLUMNS``).

Run from the repository root:
    python -m jordan_transformer.test
"""

import argparse
import os

from jordanutils import get_device
from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    EXTENDED_CHECKPOINT,
    PHASE1_DIMENSIONS,
    RESULTS_DIR,
    data_path,
    evaluate,
    load_dataset,
    load_model,
    save_results,
    tuned_alpha,
)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 tests.")
    parser.add_argument("--dims", type=int, nargs="+", default=PHASE1_DIMENSIONS)
    parser.add_argument("--checkpoint", choices=["base", "extended"], default="base")
    args = parser.parse_args()

    device = get_device()
    path = BASE_CHECKPOINT if args.checkpoint == "base" else EXTENDED_CHECKPOINT
    model = load_model(path, device=device)
    for d in args.dims:
        print(f"Testing d={d}")
        alpha = tuned_alpha(model, d, device)
        data = load_dataset(data_path("test", d))
        results = evaluate(model, data, device, alpha)
        save_results(results, os.path.join(RESULTS_DIR, f"results_{d}.csv"))


if __name__ == "__main__":
    main()
