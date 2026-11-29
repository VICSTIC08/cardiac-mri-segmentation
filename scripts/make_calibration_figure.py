"""Draw one model's calibration before and after temperature scaling (runs in seconds).

Run scripts/calibrate.py for the run first, then from the repo root:
    uv run python scripts/make_calibration_figure.py --name row4_dice

Left: reliability diagram. Each dot is one confidence bin: where the model's average
confidence (x) meets how often it was right (y). On the diagonal = honest; below = too sure.
Right: how the pixels spread across the bins.
Writes checkpoints/<name>/calibration.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BEFORE, AFTER = "#f47230", "#257de0"  # orange, blue
MIN_SHARE = 0.001  # bins holding under 0.1% of the pixels are too noisy to plot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--name", required=True, help="run name (folder in checkpoints/)")
    return p.parse_args()


def tidy(ax: plt.Axes) -> None:
    """Quiet axes: no box, light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    args = parse_args()
    run_dir = REPO / "checkpoints" / args.name
    result = json.loads((run_dir / "temperature.json").read_text())
    series = [
        ("Before", result["bins_before"], result["ece_before"], BEFORE, "o"),
        (
            f"After (T = {result['temperature']:.2f})",
            result["bins_after"],
            result["ece_after"],
            AFTER,
            "s",
        ),
    ]
    total = result["pixels"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4))

    left.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    left.text(0.52, 0.60, "honest", color=MUTED, fontsize=9, rotation=45)
    for label, bins, ece, color, marker in series:
        kept = [b for b in bins if b["count"] / total >= MIN_SHARE]
        left.plot(
            [b["confidence"] for b in kept],
            [b["accuracy"] for b in kept],
            color=color,
            linewidth=2,
            marker=marker,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=f"{label}: ECE {ece:.1%}",
        )
    left.set_xlim(0.25, 1.02)
    left.set_ylim(0.25, 1.02)
    left.set_aspect("equal")
    left.set_xlabel("Confidence (what the model says)", color=INK)
    left.set_ylabel("Accuracy (how often it is right)", color=INK)
    left.set_title("Reliability: below the line = too sure", color=INK, loc="left")
    left.legend(frameon=False, loc="upper left", labelcolor=INK)
    tidy(left)

    width = 0.04
    for offset, (label, bins, _, color, _) in zip((-0.5, 0.5), series):
        centres = [
            (i + 0.5) / len(bins) + offset * (width + 0.004) for i in range(len(bins))
        ]
        shares = [b["count"] / total for b in bins]
        right.bar(centres, shares, width=width, color=color, label=label)
        top = shares[-1]
        right.text(
            centres[-1], top + 0.015, f"{top:.0%}", ha="center", color=INK, fontsize=9
        )
    right.set_xlim(0.25, 1.02)
    right.set_ylim(0, 1.0)
    right.set_xlabel("Confidence", color=INK)
    right.set_ylabel("Share of pixels", color=INK)
    right.set_title("Where the pixels sit", color=INK, loc="left")
    right.legend(frameon=False, loc="upper left", labelcolor=INK)
    tidy(right)
    right.grid(axis="x", visible=False)

    fig.suptitle(
        f"{args.name}: validation pixels within 10 mm of the heart",
        color=MUTED,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    out_file = run_dir / "calibration.png"
    fig.savefig(out_file, dpi=160)
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
