# Cardiac MRI Segmentation

A tested, reproducible PyTorch pipeline that outlines the heart in cardiac MRI (right ventricle, myocardium and left ventricle) and turns the outlines into the measurements cardiologists use: ventricular volumes, ejection fraction and myocardial mass. Trained and evaluated on the public [ACDC dataset](https://www.creatis.insa-lyon.fr/Challenge/acdc/) (150 patients).

![CI](https://github.com/VICSTIC08/cardiac-mri-segmentation/actions/workflows/ci.yml/badge.svg)

## Results

On the 50 held-out ACDC test patients. Every choice was made on validation first; the test set was evaluated once for v1 and once more for v2.

- **Dice:** 0.943 left ventricle, 0.909 right ventricle, 0.903 myocardium.
- **Ejection fraction:** left-ventricular EF within 2.5 percentage points, on average, of the EF computed from the experts' manual segmentations (correlation r = 0.988).
- **Benchmark:** 0.002 to 0.016 Dice below the winner of the 2017 ACDC challenge on the same 50 patients, using a single 2D model trained on a laptop.
- **Uncertainty (v2):** a 3-model ensemble with temperature scaling cuts the calibration error (ECE) from 4.4% to 0.6%, and its uncertainty score ranks scans by their true error (rank correlation 0.70).
- **Engineering:** 50+ tests and GitHub Actions CI, a leakage-free patient-level split, a controlled ablation study, and evaluation in real units (mm, mL, g) on each patient's original scan grid.

![LV ejection fraction: model vs experts on the 50 test patients](figures/ef_agreement.png)

*Left: left-ventricular EF from the model vs from the experts' masks, one dot per test patient. Right: Bland-Altman plot of the differences. The model reads 1.5 points high on average, with 95% limits of agreement of -5.2 to +8.2 points.*

<p align="center"><img src="figures/test_gallery.png" width="62%" alt="The model's outlines next to the experts' on one test patient from each diagnosis group"></p>

*One test patient from each of the five diagnosis groups, at end-diastole, mid-ventricle. Each row is the patient with the median mean Dice in its group, not a hand-picked one.*

The full record is in [EXPERIMENTS.md](EXPERIMENTS.md). Individual patient results are in [results/](results/).

## What it does

```
ACDC scan (NIfTI) + Info.cfg
  -> load the end-diastole (ED) and end-systole (ES) frames + voxel spacing from the file header
  -> resample in-plane to 1.25 mm -> z-score -> centre crop/pad to 224 x 224
  |
  |-- training:    2D slices -> paired augmentation -> U-Net -> cross-entropy + Dice loss
  |                -> save the epoch with the lowest validation loss
  |
  '-- evaluation:  every slice of the 3D scan -> U-Net -> argmax
                   -> keep the largest 3D connected component per structure
                   -> undo the crop and resampling (back to the original grid)
                   -> Dice, HD95 (mm), volumes (mL), ejection fraction (%), myocardial mass (g)
```

- **ED / ES:** end-diastole (fullest) and end-systole (emptiest), reported by the ACDC dataset.
- **Ejection fraction (EF):** the share of blood pumped out per beat, (EDV - ESV) / EDV.
- **Dice:** overlap between the predicted and the reference region, from 0 (none) to 1 (perfect).
- **HD95:** the 95th-percentile distance between the predicted and reference boundaries, in mm.

## Test set results

The final model is a U-Net with residual blocks and attention gates, trained with cross-entropy + Dice loss, with largest-component post-processing. It is scored on ACDC patients 101-150 in 3D, at each scan's original resolution.

| | RV | Myocardium | LV |
|---|---|---|---|
| Dice (mean of ED and ES) | 0.909 | 0.903 | 0.943 |
| HD95 mean (mm) | 5.8 | 3.1 | 3.5 |
| HD95 median (mm) | 3.8 | 1.7 | 1.7 |

### Comparison with the 2017 challenge winner

Same 50 test patients. The winner's numbers are from Bernard et al. 2018 (Tables III and IV).

| | This model | Challenge winner (Isensee et al.) |
|---|---|---|
| Dice LV, ED / ES | 0.966 / 0.921 | 0.968 / 0.931 |
| Dice RV, ED / ES | 0.935 / 0.883 | 0.946 / 0.899 |
| Dice myocardium, ED / ES | 0.895 / 0.910 | 0.902 / 0.919 |
| LV EF correlation | 0.988 | 0.991 |

Note: the challenge reported the full Hausdorff distance, not HD95, so distances are not compared.

### Clinical measurements

Model vs the same measurement computed from the experts' masks (positive bias = model reads higher):

| | Bias | Mean absolute error | Correlation r | 95% limits of agreement |
|---|---|---|---|---|
| LV ejection fraction | +1.5 points | 2.5 points | 0.988 | -5.2 to +8.2 points |
| RV ejection fraction | +1.3 points | 5.2 points | 0.842 | -13.9 to +16.5 points |
| LV end-diastolic volume | -3.3 mL | 4.7 mL | 0.997 | -13.2 to +6.6 mL |
| Myocardial mass | +6.7 g | 8.4 g | 0.989 | -8.7 to +22.0 g |

Myocardial mass = ED myocardium volume x 1.05 g/mL.

- The model places 49 of the 50 test patients on the correct side of 40% LV EF, a common threshold for heart failure with reduced ejection fraction.
- The right ventricle is the weakest structure, especially at end-systole.
- Post-processing made little difference on the test set (LV Dice 0.945 without it, 0.943 with it).

Details are in [EXPERIMENTS.md](EXPERIMENTS.md#test-results).

![One test patient from base to apex, at end-diastole and end-systole](figures/heartbeat_stack.png)

*One test patient with a normal heart, from the base of the heart to the apex, at ED (top) and ES (bottom).*

## Uncertainty (v2)

v1 gives one answer per scan. v2 adds how far to trust it, using three copies of the v1 model trained from different seeds. Details are in [EXPERIMENTS.md](EXPERIMENTS.md#v2-does-the-model-know-when-it-might-be-wrong).

**Calibration.** Near the heart, the v1 model is right 93.9% of the time but says 98.2%. Averaging the three models and dividing their scores by one fitted number (temperature scaling) brings the two together. Test set:

| | Accuracy | Mean confidence | ECE |
|---|---|---|---|
| Single model (v1) | 93.9% | 98.2% | 4.4% |
| Single + temperature | 93.9% | 94.4% | 1.0% |
| Ensemble | 94.2% | 97.2% | 3.0% |
| Ensemble + temperature | 94.2% | 94.3% | 0.6% |

![Reliability diagram on the test set: the v1 model and the calibrated ensemble](figures/v2_calibration.png)

**Accuracy.** The ensemble is a small step up on the test set (v1 in brackets): Dice 0.914 RV (0.909), 0.905 myocardium (0.903), 0.947 LV (0.943), and LV EF error 2.3 points (2.5). RV EF error is slightly worse, 5.5 points (5.2).

**Flag for review.** Each scan gets one uncertainty score that uses no expert labels. Setting aside the 20% of test scans the ensemble is least sure about raises the mean Dice of the rest from 0.922 to 0.929; a perfect ranking would reach 0.934. Of the 10 worst scans, 6 are among the 20 most uncertain.

![Where the ensemble is wrong and where it is unsure, on two test scans](figures/v2_uncertainty_maps.png)

*The test scan with the highest uncertainty score (top) and the one at the median (bottom), chosen by that rule.*

**Damaged scans.** Scans were damaged on purpose to see whether the score notices. Noise and strong blur lower Dice and are detected (AUROC 0.93 to 0.97). Contrast and brightness changes barely change Dice and are not detected.

## Ablation study (validation set)

Each row adds one change to the row above. All runs use the same seed, data and 50-epoch schedule. Validation set: 20 patients, 4 from each diagnosis group. Values are means over ED and ES; EF error is the mean absolute error in percentage points.

| Change | Dice RV | Dice Myo | Dice LV | HD95 RV (mm) | HD95 Myo | HD95 LV | LV EF error | RV EF error |
|---|---|---|---|---|---|---|---|---|
| Plain U-Net, cross-entropy | 0.879 | 0.895 | 0.947 | 10.7 | 3.7 | 2.7 | 2.1 | 6.0 |
| + residual blocks | 0.878 | 0.894 | 0.942 | 7.1 | 3.4 | 4.1 | 2.7 | 6.5 |
| + attention gates | 0.877 | 0.899 | 0.945 | 10.2 | 3.1 | 4.0 | 2.8 | 6.4 |
| + Dice loss term | 0.887 | 0.902 | 0.949 | 6.9 | 4.2 | 3.3 | 2.2 | 5.9 |
| + largest-component post-processing | 0.888 | 0.902 | 0.950 | 6.8 | 4.2 | 3.0 | 2.0 | 5.9 |

- Residual blocks and attention gates did not measurably improve Dice (changes under 0.01).
- Adding the Dice loss gave the only clear gain, about +0.01 Dice on the right ventricle. Myocardium HD95 rose from 3.1 to 4.2 mm.
- Each row was trained once, so small differences may be noise. v2 measured this: across three seeds of the final model, RV Dice moved by 0.009, as much as the gain credited to the Dice loss.

The final model is the row with the best validation numbers overall. A plain U-Net with Dice loss is within noise of it. More in [EXPERIMENTS.md](EXPERIMENTS.md#ablation-validation).

## Design decisions

- **Split by patient, not by slice.** Slices from one patient are near-duplicates, so splitting by slice would leak. Validation has 4 patients from each of the 5 diagnosis groups ([splits/acdc.json](splits/acdc.json)).
- **Test set evaluated once per version,** after every choice was made on validation and the rules were written down.
- **Paired augmentation.** The same random transform is applied to the image and its mask, and a [test](#testing) checks they stay aligned.
- **2D, slice by slice.** Slices are about 10 mm apart while pixels are about 1.5 mm.
- **Nearest-neighbour resampling for masks,** so labels stay whole numbers.
- **Cross-entropy + Dice loss.** Cross-entropy is stable, and Dice keeps the small structures from being outweighed by the background (about 90% of pixels).
- **Metrics in real units.** Predictions are mapped back to each scan's original resolution before computing Dice, HD95 (mm) and volumes (mL). Dice and HD95 are implemented from scratch and tested against known answers.

The full list is in [EXPERIMENTS.md](EXPERIMENTS.md#design-decisions).

## Testing

Tests run in CI on every pull request and every push to `main`, with `ruff` format and lint checks. They use small synthetic data, so no dataset download is needed.

**The augmentation test.** During a research internship, I diagnosed a rotation-induced coordinate distortion in an augmentation pipeline, which produced artifacts at structure boundaries. Here, `test_image_and_mask_stay_aligned` applies 20 random augmentations to a synthetic slice and checks that the image and the mask stay within 1 pixel of each other. Rotating the image by +15° and the mask by -15° misaligns them by 2.67 pixels, and the test catches it.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/). The lockfile resolves for Apple Silicon macOS (training on the MPS GPU) and x86-64 Linux (CPU-only PyTorch, as used in CI).

```bash
git clone https://github.com/VICSTIC08/cardiac-mri-segmentation.git
cd cardiac-mri-segmentation
uv sync                                       # exact locked environment
uv run pytest -q                              # no data needed
uv run python scripts/download_acdc.py        # ACDC into data/acdc/{training,testing}
```

The split is already committed in `splits/acdc.json`; `uv run python scripts/make_splits.py` regenerates it.

Train the four ablation rows and the extra run (50 epochs each; about 1.3 to 3.5 hours per run on an Apple Silicon laptop):

```bash
uv run python scripts/train.py --name row1_plain --no-dice
uv run python scripts/train.py --name row2_residual --residual --no-dice
uv run python scripts/train.py --name row3_attention --residual --attention --no-dice
uv run python scripts/train.py --name row4_dice --residual --attention
uv run python scripts/train.py --name extra_plain_dice
```

Score on validation and build the ablation table:

```bash
uv run python scripts/evaluate.py --name row1_plain     # repeat for each run
uv run python scripts/evaluate.py --name row4_dice --postprocess
uv run python scripts/ablation_table.py
```

Score the final model on the test set (once), then draw the figures:

```bash
uv run python scripts/evaluate.py --name row4_dice --split test --data-dir data/acdc/testing --postprocess
uv run python scripts/make_figures.py --metrics checkpoints/row4_dice/test_metrics_postprocessed.csv
```

Each run writes `best.pt`, `history.csv` and `config.json` to `checkpoints/<name>/` (git-ignored). The CSVs behind the reported numbers are in [results/](results/). Seeds are fixed, but GPU runs are not bit-for-bit deterministic, so a re-run can differ slightly.

v2: train two more seeds, fit the temperatures on validation, then run the test evaluation and draw the figures:

```bash
uv run python scripts/train.py --name row4_dice_seed1 --residual --attention --seed 1
uv run python scripts/train.py --name row4_dice_seed2 --residual --attention --seed 2
uv run python scripts/calibrate_ensemble.py --names row4_dice row4_dice_seed1 row4_dice_seed2
sh scripts/run_v2_test.sh
uv run python scripts/make_v2_figures.py
uv run python scripts/make_uncertainty_figure.py
```

```
src/cardioseg/   data/ (loading, preprocessing, split, dataset, augmentation), models/ (U-Net),
                 training/ (losses, loop), evaluation/ (metrics, prediction, volumes and EF,
                 calibration, ensemble, uncertainty, out-of-distribution detection)
scripts/         download, split, train, evaluate, ablation table, figures, v2 calibration and uncertainty
tests/           run in CI
notebooks/       dataset exploration and a first EF by hand; convolution by hand and a first model
results/         ablation table, test summary, per-patient metrics
figures/         the plots in this README
```

## Limitations

- Every ablation row was trained with one seed, so differences of a few thousandths of Dice are within noise.
- The model is 2D and segments each slice independently.
- The validation set is small (20 patients) and also chose each run's checkpoint, so validation numbers are slightly optimistic.
- HD95 is coarse along the slice axis (about 10 mm between slices).
- The right ventricle at end-systole is the weakest structure, and RV EF errors can be large for individual patients.
- Trained and tested on one public dataset from a single hospital, with no external validation.
- The temperatures were fitted on 20 patients, and the damaged scans in v2 are simulated, not scans from another scanner.
- The ensemble runs three models, so it costs three times the compute.
- This is a research and learning project, not a medical device.

## Roadmap

- A live demo: upload a scan, see the segmentation, its uncertainty and the EF.
- Scans from a second hospital or scanner, to test the uncertainty score on real out-of-distribution data.

## Data, citation and licence

**Data.** This repository contains no ACDC scans, masks or trained weights. Download the data with `scripts/download_acdc.py` from the official [ACDC challenge](https://www.creatis.insa-lyon.fr/Challenge/acdc/) source. ACDC is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use). The two notebooks and some of the figures in `figures/` show example ACDC slices and masks for illustration; those images are derived from ACDC and remain under CC BY-NC-SA 4.0. The files in `results/` contain only derived statistics.

**Citation.** Any use of ACDC must cite:

> O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE Transactions on Medical Imaging*, vol. 37, no. 11, pp. 2514-2525, 2018. doi: [10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502)

**Code licence.** The code is released under the [MIT License](LICENSE).
