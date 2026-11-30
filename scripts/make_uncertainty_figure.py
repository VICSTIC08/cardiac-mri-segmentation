"""Draw where the ensemble is unsure, on two test scans chosen by a fixed rule.

Run from the repo root, after the v2 test evaluation:
    uv run python scripts/make_uncertainty_figure.py

The two scans are not picked by eye. They are the test scan with the highest uncertainty
score and the one at the median, read from results/v2_test_metrics_ensemble_postprocessed.csv.
For each, the slice with the largest predicted heart is shown.
Writes figures/v2_uncertainty_maps.png.
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from cardioseg.data.acdc import load_patient
from cardioseg.data.preprocessing import preprocess_scan
from cardioseg.evaluation.ensemble import Ensemble, load_member
from cardioseg.evaluation.uncertainty import uncertainty_maps
from cardioseg.training.loop import pick_device

REPO = Path(__file__).resolve().parent.parent
NAMES = ("row4_dice", "row4_dice_seed1", "row4_dice_seed2")
COLORS = {
    1: "#e8574a",
    2: "#4cc38a",
    3: "#4a9be8",
}  # RV, myocardium, LV (as in the gallery)
GROUP_NAMES = {
    "NOR": "normal heart",
    "MINF": "previous heart attack",
    "DCM": "dilated cardiomyopathy",
    "HCM": "hypertrophic cardiomyopathy",
    "RV": "abnormal right ventricle",
}
PHASES = {"ED": "end-diastole", "ES": "end-systole"}
UNSURE = LinearSegmentedColormap.from_list("unsure", ["#f2a60000", "#f2a600ff"])
WRONG = "#ee7fac"
MARGIN = 24  # pixels shown around the heart


def choose_scans() -> list[dict]:
    """The most uncertain test scan and the median one, by the ensemble's own score."""
    with open(REPO / "results" / "v2_test_metrics_ensemble_postprocessed.csv") as f:
        rows = list(csv.DictReader(f))
    scans = []
    for row in rows:
        for phase in ("ED", "ES"):
            dice = np.mean(
                [float(row[f"{phase}_{s}_dice"]) for s in ("RV", "Myo", "LV")]
            )
            scans.append(
                {
                    "patient": row["patient"],
                    "group": row["group"],
                    "phase": phase,
                    "score": float(row[f"{phase}_entropy"]),
                    "dice": float(dice),
                }
            )
    scans.sort(key=lambda s: s["score"])
    return [
        {**scans[-1], "title": "Most uncertain test scan"},
        {**scans[len(scans) // 2], "title": "Median test scan"},
    ]


def show(ax, image, labels=None, wrong=None, heat=None):
    """One grey slice with an optional overlay. Arrays are (row, column)."""
    lo, hi = np.percentile(image, (1, 99.5))
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
    if labels is not None:
        for value, color in COLORS.items():
            region = (labels == value).astype(float)
            if region.any():
                ax.contour(region, levels=[0.5], colors=[color], linewidths=1.6)
    if wrong is not None:
        rgba = np.zeros((*wrong.shape, 4))
        rgba[..., :3] = plt.matplotlib.colors.to_rgb(WRONG)
        rgba[..., 3] = wrong * 0.9
        ax.imshow(rgba, interpolation="nearest")
    if heat is not None:
        ax.imshow(heat, cmap=UNSURE, vmin=0, vmax=1, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    device = pick_device()
    members = [load_member(REPO / "checkpoints" / name, device) for name in NAMES]
    ensemble = Ensemble(members).to(device)
    fitted = json.loads(
        (REPO / "checkpoints" / "ensemble_calibration.json").read_text()
    )
    temperature = fitted["results"]["Ensemble + temperature"]["temperature"]

    chosen = choose_scans()
    headers = ["Scan", "Experts", "Ensemble", "Where it is wrong", "Where it is unsure"]
    fig, axes = plt.subplots(len(chosen), 5, figsize=(13, 2.95 * len(chosen)))
    for r, pick in enumerate(chosen):
        patient = load_patient(REPO / "data" / "acdc" / "testing" / pick["patient"])
        scan = patient.ed if pick["phase"] == "ED" else patient.es
        maps = uncertainty_maps(ensemble, scan, device, temperature)
        _, mask = preprocess_scan(scan)
        truth = mask.transpose(2, 0, 1)  # (slices, 224, 224), like the maps

        z = int(
            (maps["labels"] > 0).sum(axis=(1, 2)).argmax()
        )  # largest predicted heart
        heart = (maps["labels"][z] > 0) | (truth[z] > 0)
        rows_, cols_ = np.where(heart)
        box = (
            slice(max(rows_.min() - MARGIN, 0), rows_.max() + MARGIN),
            slice(max(cols_.min() - MARGIN, 0), cols_.max() + MARGIN),
        )
        # Scans are stored (width, height); transpose so they display upright.
        image = maps["image"][z][box].T
        pred, real = maps["labels"][z][box].T, truth[z][box].T
        show(axes[r, 0], image)
        show(axes[r, 1], image, labels=real)
        show(axes[r, 2], image, labels=pred)
        show(axes[r, 3], image, wrong=(pred != real).astype(float))
        show(axes[r, 4], image, heat=maps["entropy"][z][box].T)
        axes[r, 0].set_ylabel(
            f"{pick['title']}\n{GROUP_NAMES[pick['group']]}, {PHASES[pick['phase']]}\n"
            f"mean Dice {pick['dice']:.3f}",
            fontsize=9,
            color="#191919",
        )
    for ax, header in zip(axes[0], headers):
        ax.set_title(header, fontsize=11, color="#191919")
    handles = [
        plt.Line2D([], [], color=COLORS[1], linewidth=2, label="right ventricle"),
        plt.Line2D([], [], color=COLORS[2], linewidth=2, label="myocardium"),
        plt.Line2D([], [], color=COLORS[3], linewidth=2, label="left ventricle"),
        plt.matplotlib.patches.Patch(
            color=WRONG, label="ensemble disagrees with experts"
        ),
        plt.matplotlib.patches.Patch(
            color="#f2a600", label="unsure (brighter = less sure)"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_file = REPO / "figures" / "v2_uncertainty_maps.png"
    fig.savefig(out_file, dpi=160)
    print(f"Saved {out_file}")
    for pick in chosen:
        print(
            f"  {pick['title']}: {pick['patient']} {pick['phase']}, score {pick['score']:.3f}"
        )


if __name__ == "__main__":
    main()
