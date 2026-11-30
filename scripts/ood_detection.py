"""Can the ensemble tell a damaged scan from a clean one, using no expert labels?

Run after scripts/calibrate_ensemble.py, from the repo root (validation by default):
    uv run python scripts/ood_detection.py --names row4_dice row4_dice_seed1 row4_dice_seed2

Every scan is scored clean, then damaged in four ways at two strengths (see
cardioseg.evaluation.ood). For each kind of damage the table shows the mean Dice (how much
the damage hurts), the number of scans where no heart was found at all, and, for four
uncertainty scores, the AUROC: how often the damaged scan scores higher than a clean one
(1.0 = always, 0.5 = a coin flip). A scan with no heart found gets the top score for
entropy, disagreement and doubt by rule, so read their AUROC together with that count.
Writes checkpoints/ensemble/<split>_ood.json.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cardioseg.data.acdc import load_patient
from cardioseg.data.splits import load_splits
from cardioseg.evaluation.ensemble import Ensemble, load_member
from cardioseg.evaluation.metrics import dice
from cardioseg.evaluation.ood import LEVELS, auroc, corrupt
from cardioseg.evaluation.uncertainty import (
    labels_on_original_grid,
    scan_scores,
    uncertainty_maps,
)
from cardioseg.training.loop import pick_device

REPO = Path(__file__).resolve().parent.parent
SCORES = ("entropy", "disagreement", "doubt", "energy")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--names", nargs="+", required=True, help="the runs to average")
    p.add_argument(
        "--split", default="val", help="val; test only under the v2 protocol"
    )
    p.add_argument("--data-dir", type=Path, default=REPO / "data" / "acdc" / "training")
    p.add_argument("--splits", type=Path, default=REPO / "splits" / "acdc.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = pick_device()
    members = [load_member(REPO / "checkpoints" / name, device) for name in args.names]
    ensemble = Ensemble(members).to(device)
    fitted = json.loads(
        (REPO / "checkpoints" / "ensemble_calibration.json").read_text()
    )
    temperature = fitted["results"]["Ensemble + temperature"]["temperature"]

    conditions = ["clean"] + [
        f"{kind} {level}" for kind in LEVELS for level in LEVELS[kind]
    ]
    records = {name: [] for name in conditions}  # one dict per scan, per condition

    patient_ids = load_splits(args.splits)[args.split]
    for i, patient_id in enumerate(patient_ids, 1):
        patient = load_patient(args.data_dir / patient_id)
        for number, scan in enumerate((patient.ed, patient.es)):
            for name in conditions:
                image = scan.image
                if name != "clean":
                    kind, level = name.split()
                    image = corrupt(image, kind, float(level), seed=1000 * i + number)
                damaged = replace(scan, image=image)
                maps = uncertainty_maps(ensemble, damaged, device, temperature)
                labels = labels_on_original_grid(maps, scan)
                record = scan_scores(maps)
                record["no_heart"] = not maps["labels"].any()
                record["dice"] = float(
                    np.mean([dice(labels == c, scan.mask == c) for c in (1, 2, 3)])
                )
                records[name].append(record)
                if device.type == "mps":
                    # Hand unused GPU memory back after every scan. Without this the
                    # Mac's GPU cache keeps growing and an 8 GB machine runs out.
                    torch.mps.empty_cache()
        print(f"[{i:2d}/{len(patient_ids)}] {patient_id}")

    result = {"scans": len(records["clean"]), "conditions": {}}
    print(f"\n{len(records['clean'])} scans per row")
    print(
        f"{'':16}{'mean Dice':>10}{'no heart':>10}"
        + "".join(f"{s:>14}" for s in SCORES)
    )
    for name in conditions:
        row = {
            "mean_dice": float(np.mean([r["dice"] for r in records[name]])),
            "scans_with_no_heart_found": sum(r["no_heart"] for r in records[name]),
        }
        line = (
            f"{name:16}{row['mean_dice']:>10.3f}{row['scans_with_no_heart_found']:>10d}"
        )
        if name != "clean":
            for score in SCORES:
                row[f"auroc_{score}"] = auroc(
                    [r[score] for r in records["clean"]],
                    [r[score] for r in records[name]],
                )
                line += f"{row[f'auroc_{score}']:>14.2f}"
        result["conditions"][name] = row
        print(line)

    out_dir = REPO / "checkpoints" / "ensemble"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.split}_ood.json"
    out_file.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
