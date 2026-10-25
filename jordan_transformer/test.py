"""
In-distribution test (Sec. 4.1) of the Phase 1 model on the dimensions
``--dims`` (default ``PHASE1_DIMENSIONS``).

Loads ``BASE_CHECKPOINT``, reads the test sets ``test_d{d}.npz`` of
``make_data.py`` and writes ``RESULTS_DIR/results_{d}.csv`` for every
dimension (columns: see ``jordan.RESULT_COLUMNS``).

Run from the repository root:
    python -m jordan_transformer.test
"""

import argparse
import os

from jordanutils import get_device
from jordan_transformer.jordan import (
    BASE_CHECKPOINT,
    PHASE1_DIMENSIONS,
    RESULTS_DIR,
    data_path,
    evaluate,
    load_dataset,
    load_model,
    save_results,
)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 tests.")
    parser.add_argument("--dims", type=int, nargs="+", default=PHASE1_DIMENSIONS)
    args = parser.parse_args()

    device = get_device()
    model = load_model(BASE_CHECKPOINT, device=device)
    for d in args.dims:
        print(f"Testing d={d}")
        results = evaluate(model, load_dataset(data_path("test", d)), device)
        save_results(results, os.path.join(RESULTS_DIR, f"results_{d}.csv"))


if __name__ == "__main__":
    main()
