"""Print saved results or reproduce the fixed five-model comparison."""
import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardio_project import pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Reproduce and check raw-data preparation")
    parser.add_argument("--reproduce", action="store_true", help="Run the five-fold and held-out comparisons")
    parser.add_argument("--retrain-selected", action="store_true", help="Refit CatBoost instead of loading its saved fit")
    args = parser.parse_args()

    if args.prepare or args.reproduce:
        _, audit = pipeline.prepare_dataset()
        print(
            f"Prepared {audit['prepared_rows']:,} rows; changed predictors "
            f"in {audit['predictor_changed_rows']:,} rows."
        )
    if args.reproduce:
        pipeline.run_comparison(retrain_selected=args.retrain_selected)
        return

    results_table = pipeline.RESULTS / "comparison_test.csv"
    if results_table.is_file():
        print(pd.read_csv(results_table).to_string(index=False))
    else:
        print("Saved comparison is not present. Run with --reproduce.")


if __name__ == "__main__":
    main()
