"""Draw the v2 README figures from the saved test results (no GPU, runs in seconds).

Run from the repo root:
    uv run python scripts/make_v2_figures.py

Reads results/v2_test_calibration.json and results/v2_test_metrics_ensemble_postprocessed.csv.
Writes into figures/:
    v2_calibration.png       reliability diagram: the v1 model vs the calibrated ensemble
    v2_flag_for_review.png   mean Dice of the scans kept as the most uncertain are set aside
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cardioseg.evaluation.uncertainty import kept_mean

REPO = Path(__file__).resolve().parent.parent
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BEFORE, AFTER = "#f47230", "#257de0"  # orange, blue
MIN_SHARE = 0.001  # bins holding under 0.1% of the pixels are too noisy to plot


def tidy(ax: plt.Axes) -> None:
    """Quiet axes: no box, light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def calibration(out_file: Path) -> None:
    saved = json.loads((REPO / "results" / "v2_test_calibration.json").read_text())
    total = saved["pixels"]
    series = [
        ("Single model (v1)", saved["results"]["Single model"], BEFORE, "o"),
        (
            "Ensemble + temperature (v2)",
            saved["results"]["Ensemble + temperature"],
            AFTER,
            "s",
        ),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4))

    left.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    left.text(0.52, 0.60, "honest", color=MUTED, fontsize=9, rotation=45)
    for label, result, color, marker in series:
        kept = [b for b in result["bins"] if b["count"] / total >= MIN_SHARE]
        left.plot(
            [b["confidence"] for b in kept],
            [b["accuracy"] for b in kept],
            color=color,
            linewidth=2,
            marker=marker,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=f"{label}: ECE {result['ece']:.1%}",
        )
    left.set_xlim(0.25, 1.02)
    left.set_ylim(0.25, 1.02)
    left.set_aspect("equal")
    left.set_xlabel("Confidence (what the model says)", color=INK)
    left.set_ylabel("Accuracy (how often it is right)", color=INK)
    left.set_title("Below the line = too sure", color=INK, loc="left")
    left.legend(frameon=False, loc="lower right", labelcolor=INK)
    tidy(left)

    width = 0.04
    for offset, (label, result, color, _) in zip((-0.5, 0.5), series):
        bins = result["bins"]
        centres = [
            (i + 0.5) / len(bins) + offset * (width + 0.004) for i in range(len(bins))
        ]
        shares = [b["count"] / total for b in bins]
        right.bar(centres, shares, width=width, color=color, label=label)
        right.text(
            centres[-1],
            shares[-1] + 0.015,
            f"{shares[-1]:.0%}",
            ha="center",
            color=INK,
            fontsize=9,
        )
    right.set_xlim(0.25, 1.02)
    right.set_ylim(0, 1.0)
    right.set_xlabel("Confidence", color=INK)
    right.set_ylabel("Share of pixels", color=INK)
    right.set_title("Where the pixels sit", color=INK, loc="left")
    right.legend(frameon=False, loc="upper left", labelcolor=INK)
    tidy(right)
    right.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)
    print(f"Saved {out_file}")


def flag_for_review(out_file: Path) -> None:
    with open(REPO / "results" / "v2_test_metrics_ensemble_postprocessed.csv") as f:
        rows = list(csv.DictReader(f))
    dice, entropy = [], []
    for row in rows:
        for phase in ("ED", "ES"):
            dice.append(
                np.mean([float(row[f"{phase}_{s}_dice"]) for s in ("RV", "Myo", "LV")])
            )
            entropy.append(float(row[f"{phase}_entropy"]))
    error = [1 - d for d in dice]
    kept = np.arange(1.0, 0.49, -0.05)
    lines = [
        ("Best possible (ranked by true error)", error, MUTED, "--"),
        ("Ranked by the model's uncertainty", entropy, AFTER, "-"),
    ]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, scores, color, style in lines:
        values = [kept_mean(scores, dice, k) for k in kept]
        ax.plot(
            kept * 100, values, color=color, linewidth=2, linestyle=style, label=label
        )
    ax.axhline(np.mean(dice), color=BEFORE, linewidth=2, label="Set aside at random")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_xlim(100, 50)
    ax.set_xlabel(
        "Scans kept (%): the most uncertain are sent to a human first", color=INK
    )
    ax.set_ylabel("Mean Dice of the scans kept", color=INK)
    ax.set_title(f"Flag for review, {len(dice)} test scans", color=INK, loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)
    print(f"Saved {out_file}")


def main() -> None:
    out_dir = REPO / "figures"
    calibration(out_dir / "v2_calibration.png")
    flag_for_review(out_dir / "v2_flag_for_review.png")


if __name__ == "__main__":
    main()
