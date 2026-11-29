"""Score the ensemble like a single model, and record how unsure it is about each scan.

Run from the repo root (validation by default):
    uv run python scripts/evaluate_ensemble.py --names row4_dice row4_dice_seed1 row4_dice_seed2

Dice, HD95 and the heart measurements come from the same code as scripts/evaluate.py.
Two columns are added per scan (ED and ES): entropy and disagreement near the predicted
heart. The temperature comes from checkpoints/ensemble_calibration.json (fit on validation).
Writes checkpoints/ensemble/<split>_metrics[_postprocessed].csv.
"""

import argparse
import csv
import json
from pathlib import Path

from evaluate import score_patient, summarize

from cardioseg.data.acdc import load_patient
from cardioseg.data.splits import load_splits
from cardioseg.evaluation.ensemble import Ensemble, load_member
from cardioseg.evaluation.uncertainty import scan_scores, uncertainty_maps
from cardioseg.training.loop import pick_device

REPO = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--names", nargs="+", required=True, help="the runs to average")
    p.add_argument(
        "--split", default="val", help="val; test only under the v2 protocol"
    )
    p.add_argument("--postprocess", action="store_true", help="keep the largest blob")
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
    print(f"Ensemble of {len(members)} models, temperature {temperature:.2f}")

    patient_ids = load_splits(args.splits)[args.split]
    rows = []
    for i, patient_id in enumerate(patient_ids, 1):
        patient_dir = args.data_dir / patient_id
        row = score_patient(ensemble, patient_dir, device, args.postprocess)
        patient = load_patient(patient_dir)
        for phase, scan in (("ED", patient.ed), ("ES", patient.es)):
            scores = scan_scores(uncertainty_maps(ensemble, scan, device, temperature))
            row[f"{phase}_entropy"] = scores["entropy"]
            row[f"{phase}_disagreement"] = scores["disagreement"]
        rows.append(row)
        print(
            f"[{i:2d}/{len(patient_ids)}] {patient_id} ({row['group']})  "
            f"LV Dice {row['ED_LV_dice']:.3f}/{row['ES_LV_dice']:.3f}  "
            f"entropy {row['ED_entropy']:.3f}/{row['ES_entropy']:.3f}"
        )

    out_dir = REPO / "checkpoints" / "ensemble"
    out_dir.mkdir(exist_ok=True)
    suffix = "_postprocessed" if args.postprocess else ""
    out_file = out_dir / f"{args.split}_metrics{suffix}.csv"
    with open(out_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    print(f"\nPer-patient results saved to {out_file}")


if __name__ == "__main__":
    main()
