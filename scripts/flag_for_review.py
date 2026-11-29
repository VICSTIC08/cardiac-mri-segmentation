"""Flag for review: if the most uncertain scans go to a human, how good are the rest?

Run after scripts/evaluate_ensemble.py, from the repo root:
    uv run python scripts/flag_for_review.py --metrics checkpoints/ensemble/val_metrics.csv

One scan = one patient at one time point (ED or ES). A scan's quality is its mean Dice
over the three structures. Scans are ranked by an uncertainty score that uses no expert
labels, and the most uncertain ones are set aside. Compared with setting aside the truly
worst scans (the best any score could do). Writes <metrics>_flag.json next to the CSV.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cardioseg.evaluation.uncertainty import kept_mean, rank_correlation

KEEP = (1.0, 0.9, 0.8, 0.7)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "--metrics", type=Path, required=True, help="CSV from evaluate_ensemble.py"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.metrics) as f:
        rows = list(csv.DictReader(f))

    scans = []
    for row in rows:
        for phase in ("ED", "ES"):
            dice = np.mean(
                [float(row[f"{phase}_{s}_dice"]) for s in ("RV", "Myo", "LV")]
            )
            scans.append(
                {
                    "scan": f"{row['patient']} {phase}",
                    "dice": float(dice),
                    "entropy": float(row[f"{phase}_entropy"]),
                    "disagreement": float(row[f"{phase}_disagreement"]),
                }
            )
    dice = [s["dice"] for s in scans]
    error = [1 - d for d in dice]
    result = {"scans": len(scans), "mean_dice": float(np.mean(dice)), "scores": {}}

    print(f"{len(scans)} scans, mean Dice {np.mean(dice):.3f}")
    print(
        f"\nMean Dice of the scans kept:\n{'':24}" + "".join(f"{k:>9.0%}" for k in KEEP)
    )
    orderings = {
        "By entropy": [s["entropy"] for s in scans],
        "By disagreement": [s["disagreement"] for s in scans],
        "Best possible": error,
    }
    for label, scores in orderings.items():
        kept = [kept_mean(scores, dice, k) for k in KEEP]
        print(f"{label:24}" + "".join(f"{v:>9.3f}" for v in kept))
        result["scores"][label] = {
            "kept_mean_dice": dict(zip([str(k) for k in KEEP], kept)),
            "rank_correlation_with_error": rank_correlation(scores, error),
        }

    print("\nDoes the score rank scans like their true error? (1 = perfectly)")
    for label in ("By entropy", "By disagreement"):
        print(
            f"{label:24}{result['scores'][label]['rank_correlation_with_error']:>9.2f}"
        )

    worst = sorted(scans, key=lambda s: s["dice"])[: max(1, len(scans) // 10)]
    flagged = sorted(scans, key=lambda s: -s["entropy"])[: max(1, len(scans) // 5)]
    caught = [s["scan"] for s in worst if s in flagged]
    result["worst_tenth"] = [s["scan"] for s in worst]
    result["worst_tenth_caught_in_top_fifth"] = caught
    print(
        f"\nOf the {len(worst)} worst scans, {len(caught)} are among the "
        f"{len(flagged)} most uncertain by entropy."
    )

    out_file = args.metrics.with_name(args.metrics.stem + "_flag.json")
    out_file.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
