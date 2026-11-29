"""Compare one model with the ensemble, before and after temperature scaling (validation only).

Run from the repo root:
    uv run python scripts/calibrate_ensemble.py --names row4_dice row4_dice_seed1 row4_dice_seed2

The first name is the single model. Prints accuracy, average confidence, calibration
error (ECE) and cross-entropy for four set-ups, on pixels near the heart.

On validation (the default) the two temperatures are fitted and saved to
checkpoints/ensemble_calibration.json. On any other split nothing is fitted: the
validation temperatures are read from that file and only measured, e.g.
    ... --split test --data-dir data/acdc/testing        (v2 protocol only)
which writes checkpoints/ensemble/test_calibration.json.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cardioseg.data.dataset import ACDCSliceDataset
from cardioseg.data.splits import load_splits
from cardioseg.evaluation.calibration import (
    collect_heart_pixels,
    expected_calibration_error,
    fit_temperature,
    loss_at_temperature,
    reliability_bins,
)
from cardioseg.evaluation.ensemble import ensemble_logits, load_member
from cardioseg.training.loop import pick_device

REPO = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "--names", nargs="+", required=True, help="run names; first = single model"
    )
    p.add_argument("--split", default="val", help="val fits; other splits only measure")
    p.add_argument("--data-dir", type=Path, default=REPO / "data" / "acdc" / "training")
    p.add_argument("--splits", type=Path, default=REPO / "splits" / "acdc.json")
    return p.parse_args()


def describe(logits: torch.Tensor, labels: torch.Tensor, temperature: float) -> dict:
    """Everything we report about one set-up."""
    confidence = torch.softmax(logits / temperature, dim=1).max(dim=1).values
    return {
        "temperature": temperature,
        "accuracy": (logits.argmax(dim=1) == labels).float().mean().item(),
        "confidence": confidence.mean().item(),
        "ece": expected_calibration_error(logits, labels, temperature),
        "loss": loss_at_temperature(logits, labels, temperature),
        "bins": reliability_bins(logits, labels, temperature),
    }


def main() -> None:
    args = parse_args()
    device = pick_device()
    fitted_file = REPO / "checkpoints" / "ensemble_calibration.json"
    patient_ids = load_splits(args.splits)[args.split]
    print(f"Loading {len(patient_ids)} {args.split} patients...")
    loader = DataLoader(ACDCSliceDataset(args.data_dir, patient_ids), batch_size=8)

    members = []
    for name in args.names:
        model = load_member(REPO / "checkpoints" / name, device)
        logits, labels = collect_heart_pixels(model, loader, device)
        members.append(logits)
        print(f"  {name}: {len(labels):,} pixels")

    single = members[0]
    together = ensemble_logits(members)
    if args.split == "val":
        print("Fitting temperatures...")
        t_single = fit_temperature(single, labels)
        t_ensemble = fit_temperature(together, labels)
        out_file = fitted_file
    else:
        fitted = json.loads(fitted_file.read_text())["results"]
        t_single = fitted["Single + temperature"]["temperature"]
        t_ensemble = fitted["Ensemble + temperature"]["temperature"]
        print(f"Using the validation temperatures: {t_single:.2f} and {t_ensemble:.2f}")
        out_file = REPO / "checkpoints" / "ensemble" / f"{args.split}_calibration.json"
        out_file.parent.mkdir(exist_ok=True)
    results = {
        "Single model": describe(single, labels, 1.0),
        "Single + temperature": describe(single, labels, t_single),
        "Ensemble": describe(together, labels, 1.0),
        "Ensemble + temperature": describe(together, labels, t_ensemble),
    }

    print(
        f"\n{'':24}{'T':>6}{'accuracy':>10}{'confidence':>12}{'ECE':>7}{'cross-entropy':>15}"
    )
    for label, r in results.items():
        print(
            f"{label:24}{r['temperature']:>6.2f}{r['accuracy']:>10.1%}"
            f"{r['confidence']:>12.1%}{r['ece']:>7.1%}{r['loss']:>15.4f}"
        )

    summary = {
        "members": args.names,
        "split": args.split,
        "pixels": len(labels),
        "results": results,
    }
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
