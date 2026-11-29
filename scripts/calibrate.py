"""Fit one model's temperature on the validation set and show what it changes.

Run from the repo root, e.g.:
    uv run python scripts/calibrate.py --name row4_dice

Only pixels near the heart are used (see cardioseg.evaluation.calibration). Prints the
average confidence, the calibration error (ECE) and the cross-entropy before and after,
and writes checkpoints/<name>/temperature.json. Validation only: the test set is not touched.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cardioseg.data.dataset import ACDCSliceDataset
from cardioseg.data.splits import load_splits
from cardioseg.evaluation.calibration import (
    TEMPERATURES,
    collect_heart_pixels,
    expected_calibration_error,
    fit_temperature,
    loss_at_temperature,
    reliability_bins,
)
from cardioseg.models.unet import UNet
from cardioseg.training.loop import pick_device

REPO = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--name", required=True, help="run name (folder in checkpoints/)")
    p.add_argument("--data-dir", type=Path, default=REPO / "data" / "acdc" / "training")
    p.add_argument("--splits", type=Path, default=REPO / "splits" / "acdc.json")
    return p.parse_args()


def load_model(run_dir: Path, device: torch.device) -> UNet:
    """Rebuild the exact model the run trained (from config.json), then load its best weights."""
    config = json.loads((run_dir / "config.json").read_text())
    model = UNet(residual=config["residual"], attention=config["attention"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device)


def mean_confidence(logits: torch.Tensor, temperature: float) -> float:
    """Average of the model's biggest probability per pixel: how sure it says it is."""
    return torch.softmax(logits / temperature, dim=1).max(dim=1).values.mean().item()


def main() -> None:
    args = parse_args()
    device = pick_device()
    run_dir = REPO / "checkpoints" / args.name
    model = load_model(run_dir, device)

    val_ids = load_splits(args.splits)["val"]
    print(f"Loading {len(val_ids)} validation patients...")
    loader = DataLoader(ACDCSliceDataset(args.data_dir, val_ids), batch_size=8)
    logits, labels = collect_heart_pixels(model, loader, device)
    print(
        f"{len(labels):,} pixels near the heart. Trying {len(TEMPERATURES)} temperatures..."
    )

    temperature = fit_temperature(logits, labels)
    if temperature in (TEMPERATURES[0], TEMPERATURES[-1]):
        print("WARNING: the best temperature is at the edge of the search range.")

    accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
    result = {
        "temperature": temperature,
        "pixels": len(labels),
        "accuracy": accuracy,
        "loss_before": loss_at_temperature(logits, labels, 1.0),
        "loss_after": loss_at_temperature(logits, labels, temperature),
        "confidence_before": mean_confidence(logits, 1.0),
        "confidence_after": mean_confidence(logits, temperature),
        "ece_before": expected_calibration_error(logits, labels, 1.0),
        "ece_after": expected_calibration_error(logits, labels, temperature),
        "bins_before": reliability_bins(logits, labels, 1.0),
        "bins_after": reliability_bins(logits, labels, temperature),
    }

    print(f"\nBest temperature: {temperature:.2f}")
    print(f"Pixels the model gets right:  {accuracy:.1%}")
    print(f"{'':16}{'before':>10}{'after':>10}")
    print(
        f"{'Confidence':16}{result['confidence_before']:>10.1%}{result['confidence_after']:>10.1%}"
    )
    print(f"{'ECE':16}{result['ece_before']:>10.1%}{result['ece_after']:>10.1%}")
    print(
        f"{'Cross-entropy':16}{result['loss_before']:>10.4f}{result['loss_after']:>10.4f}"
    )

    out_file = run_dir / "temperature.json"
    out_file.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
