"""Compare one model with the ensemble, before and after temperature scaling (validation only).

Run from the repo root:
    uv run python scripts/calibrate_ensemble.py --names row4_dice row4_dice_seed1 row4_dice_seed2

The first name is the single model. Prints accuracy, average confidence, calibration
error (ECE) and cross-entropy for four set-ups, on pixels near the heart, and writes
checkpoints/ensemble_calibration.json. The test set is not touched.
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
    val_ids = load_splits(args.splits)["val"]
    print(f"Loading {len(val_ids)} validation patients...")
    loader = DataLoader(ACDCSliceDataset(args.data_dir, val_ids), batch_size=8)

    members = []
    for name in args.names:
        model = load_member(REPO / "checkpoints" / name, device)
        logits, labels = collect_heart_pixels(model, loader, device)
        members.append(logits)
        print(f"  {name}: {len(labels):,} pixels")

    single = members[0]
    together = ensemble_logits(members)
    print("Fitting temperatures...")
    results = {
        "Single model": describe(single, labels, 1.0),
        "Single + temperature": describe(
            single, labels, fit_temperature(single, labels)
        ),
        "Ensemble": describe(together, labels, 1.0),
        "Ensemble + temperature": describe(
            together, labels, fit_temperature(together, labels)
        ),
    }

    print(
        f"\n{'':24}{'T':>6}{'accuracy':>10}{'confidence':>12}{'ECE':>7}{'cross-entropy':>15}"
    )
    for label, r in results.items():
        print(
            f"{label:24}{r['temperature']:>6.2f}{r['accuracy']:>10.1%}"
            f"{r['confidence']:>12.1%}{r['ece']:>7.1%}{r['loss']:>15.4f}"
        )

    out_file = REPO / "checkpoints" / "ensemble_calibration.json"
    out_file.write_text(
        json.dumps(
            {"members": args.names, "pixels": len(labels), "results": results}, indent=2
        )
        + "\n"
    )
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
