# Experiments

The full record behind the numbers in the [README](README.md): how the data was split, how every run was trained, how the final model was chosen, and every result on validation and test. All numbers come from the per-patient CSVs written by `scripts/evaluate.py`. The ones behind the final results are in [results/](results/).

## Protocol

| Split | Patients | Used for |
|---|---|---|
| Train | 80 (ACDC 001-100 minus validation) | fitting the weights |
| Validation | 20 (4 per diagnosis group) | choosing each run's checkpoint, comparing runs, choosing the final model |
| Test | 50 (ACDC 101-150, 10 per group) | one final evaluation in v1, and one more in v2 under [its own protocol](#protocol-for-the-v2-test-set-evaluation) |

- Validation patients (seed 42, [splits/acdc.json](splits/acdc.json)): 001, 004, 008, 009, 023, 024, 025, 028, 041, 042, 054, 059, 063, 067, 068, 077, 081, 087, 098, 100.
- Diagnosis groups: DCM (dilated cardiomyopathy), HCM (hypertrophic cardiomyopathy), MINF (previous myocardial infarction), RV (abnormal right ventricle), NOR (normal).
- Rules fixed in advance: compare runs on validation Dice and HD95, never on loss; choose the final configuration before looking at the test set; run the test set once and report it whatever it shows.
- Validation numbers are slightly optimistic, because the same 20 patients also picked each run's best epoch.

## Design decisions

**Data and environment**
- Python 3.12 with [uv](https://docs.astral.sh/uv/) and a committed lockfile, so the environment is exactly reproducible. CI installs CPU-only PyTorch on Linux.
- Voxel spacing is read from every file header, because it varies between patients. The loader fails loudly if an image and its mask have different shapes.
- Data and model weights are never committed (see [Data, citation and licence](README.md#data-citation-and-licence)).

**Preprocessing**
- Resample in-plane to 1.25 mm so a heart is the same size in pixels in every scan. The slice spacing (about 10 mm) is left alone. Masks use nearest-neighbour interpolation; bilinear interpolation created non-label values such as 0.01.
- Z-score each volume, because MRI intensities have no fixed units.
- Centre crop/pad to 224 x 224 pixels (280 mm). Across all 200 training masks, the farthest heart edge is 134 mm from the image centre (patient046), inside the 140 mm half-width.

**Split**
- Split by patient, never by slice. Slices from one patient are near-duplicates, so a slice-level split would leak.
- Stratified: 4 validation patients from each of the 5 diagnosis groups (dilated cardiomyopathy, hypertrophic cardiomyopathy, previous heart attack, abnormal right ventricle, normal), seed 42, committed as [splits/acdc.json](splits/acdc.json). That leaves 80 patients for training. The 50 official test patients were used exactly once.

**Augmentation**
- One random geometric transform (rotation ±15°, scale 0.9-1.1, shift ±10 px) is drawn once and applied identically to the image and its mask (bilinear vs nearest-neighbour), followed by brightness, contrast and noise changes on the image only. No flips: a mirrored heart puts the right ventricle on the wrong side, which never happens in real scans.
- [Why this has its own test](README.md#testing).

**Model**
- 2D, slice by slice, rather than 3D. Slices are about 10 mm apart while pixels are about 1.5 mm, and patients have between 6 and 21 slices.
- U-Net (channels 32 to 512, five resolution levels): the encoder learns *what* is in the image, the decoder recovers *where*, and skip connections keep boundaries sharp. 7,762,564 parameters plain; 8,201,464 with residual blocks and attention gates.

**Loss and training**
- Cross-entropy + soft Dice (Dice averaged over the three heart structures, background excluded). Cross-entropy is stable; Dice stops the small structures from being drowned out by the background. Tested as its own ablation row.
- Adam, learning rate 1e-3, batch size 8, 50 epochs, seed 0, on an Apple Silicon laptop GPU (PyTorch MPS). The checkpoint with the lowest validation loss is kept.

**Evaluation**
- Dice and HD95 are implemented from scratch in NumPy/SciPy and checked by known-answer tests and a brute-force HD95 comparison over all boundary-point pairs.
- Metrics are computed per patient in 3D, in the original scan grid and in real units. No pixel accuracy: with about 90% background, it is meaningless.
- HD95 is coarse along the slice axis. Many values are exactly 10.0 mm, which is one slice gap (an extra or missing slice at the base or apex of the heart). That is expected, not a bug.

**Post-processing**
- Keep the largest 3D connected component of each structure. On validation this removed stray predictions far from the heart (patient009's RV HD95 went from 93.7/87.1 mm to 11.4/15.7 mm at ED/ES with the first model). It can also delete real tissue, because the myocardium and RV can legitimately appear in separate pieces at the base of the heart or across slice gaps, so both raw and post-processed numbers are reported.

**Model selection**
- Every choice was made on the validation set. The final configuration was fixed before the test set was touched, and the test set was evaluated once (raw and post-processed in the same run, both reported).

## Training runs

Shared settings: Adam, learning rate 1e-3, batch size 8, 50 epochs, seed 0, Apple Silicon laptop GPU (PyTorch MPS). Augmentation: one paired random affine per slice (rotation ±15°, scale 0.9-1.1, shift ±10 px), then contrast (×0.9-1.1) and brightness (±0.1) and, half of the time, Gaussian noise (sd 0.05) on the image only. The checkpoint with the lowest validation loss is kept.

| Run | Blocks | Attention gates | Loss | Parameters | Best epoch | Best val loss | Wall-clock |
|---|---|---|---|---|---|---|---|
| `row1_plain` | plain | no | cross-entropy | 7,762,564 | 33 | 0.0182 | 96 min |
| `row2_residual` | residual | no | cross-entropy | 8,113,700 | 24 | 0.0177 | 150 min |
| `row3_attention` | residual | yes | cross-entropy | 8,201,464 | 42 | 0.0184 | 153 min |
| `row4_dice` | residual | yes | cross-entropy + Dice | 8,201,464 | 45 | 0.1210 | 213 min |
| `extra_plain_dice` | plain | no | cross-entropy + Dice | 7,762,564 | 46 | 0.1201 | 76 min |

- Validation losses are only comparable between runs with the same loss: adding the Dice term changes the scale (about 0.02 vs about 0.12).
- Wall-clock times are rough. The laptop was sometimes in use during training, which slowed some epochs considerably, so they are not a speed benchmark.
- Residual blocks add a 1x1 convolution shortcut wherever a block changes its number of channels (every block here does): +351,136 parameters. Attention gates add +87,764.
- Each run's exact settings are saved in `checkpoints/<run>/config.json`; per-epoch losses in `history.csv` ([loss curves](figures/loss_curves.png)).

![Training and validation loss per run](figures/loss_curves.png)

*Training and validation loss for each ablation run (log scale); the dot marks the saved checkpoint (lowest validation loss). Losses are comparable within a run, not across runs: the last run adds a Dice term, which changes the scale.*

## Ablation (validation)

Means over the 20 validation patients and over ED and ES. EF error = mean absolute error in percentage points vs EF from the experts' masks.

| Change | Dice RV | Dice Myo | Dice LV | HD95 RV (mm) | HD95 Myo | HD95 LV | LV EF error | RV EF error |
|---|---|---|---|---|---|---|---|---|
| Plain U-Net, cross-entropy | 0.879 | 0.895 | 0.947 | 10.7 | 3.7 | 2.7 | 2.1 | 6.0 |
| + residual blocks | 0.878 | 0.894 | 0.942 | 7.1 | 3.4 | 4.1 | 2.7 | 6.5 |
| + attention gates | 0.877 | 0.899 | 0.945 | 10.2 | 3.1 | 4.0 | 2.8 | 6.4 |
| + Dice loss term | 0.887 | 0.902 | 0.949 | 6.9 | 4.2 | 3.3 | 2.2 | 5.9 |
| + largest-component post-processing | 0.888 | 0.902 | 0.950 | 6.8 | 4.2 | 3.0 | 2.0 | 5.9 |

### Extra run: plain U-Net with Dice loss

To check whether the gain in row 4 came from the loss or from the architecture, a plain U-Net (no residual blocks, no attention) was trained with cross-entropy + Dice:

| Run | Dice RV | Dice Myo | Dice LV | HD95 RV (mm) | HD95 Myo | HD95 LV | LV EF error | RV EF error |
|---|---|---|---|---|---|---|---|---|
| Plain U-Net, cross-entropy (row 1) | 0.879 | 0.895 | 0.947 | 10.7 | 3.7 | 2.7 | 2.1 | 6.0 |
| Plain U-Net, cross-entropy + Dice | 0.883 | 0.902 | 0.946 | 9.0 | 3.4 | 3.5 | 2.7 | 6.4 |
| Residual + attention, cross-entropy + Dice (row 4) | 0.887 | 0.902 | 0.949 | 6.9 | 4.2 | 3.3 | 2.2 | 5.9 |

The Dice term raised RV and myocardium Dice on the plain U-Net too, while LV Dice was unchanged and LV EF error got worse (2.1 to 2.7). Row 4 is ahead of the plain + Dice run by at most 0.004 Dice, which is within single-seed noise.

### Findings

1. **Residual blocks and attention gates gave no measurable improvement.** Dice changed by less than 0.01 between rows 1, 2 and 3. A U-Net of this depth has little vanishing-gradient problem for residual connections to solve, and its skip connections already give gradients a short path; the 224 x 224 crop already removes most of the background that attention gates would filter.
2. **The Dice loss term was the only change with a clear Dice gain,** largest on the right ventricle (row 3 to row 4: about +0.01). Cross-entropy averages over all pixels, about 90% of which are background; soft Dice weights each structure equally, so the smaller RV and myocardium count for more.
3. **Trade-off:** myocardium HD95 rose from 3.1 to 4.2 mm with the Dice term.
4. **Single seed.** None of these runs were repeated with other seeds, so differences of a few thousandths should not be over-interpreted.

## Reading the validation results (row 1)

These patterns, seen with the first model, explain most of what follows:

- **Dice depends on object size.** From ED to ES the ventricles shrink and get harder (LV 0.964 to 0.931, RV 0.916 to 0.842), while the myocardium thickens and gets easier (0.886 to 0.904). The same boundary error costs more Dice on a small object.
- **The hardest group at end-systole is HCM.** LV Dice at ES by group: DCM 0.962, MINF 0.946, RV 0.945, NOR 0.939, HCM 0.861. In HCM the genetically thickened muscle squeezes the cavity to a slit at end-systole. MINF patients had the hardest right ventricles at ES (RV Dice 0.778).
- **Correlation is not agreement.** LV EF correlation was 0.991, but the Bland-Altman analysis showed a bias of -1.3 points with 95% limits of -6.7 to +4.1 points: a high correlation can hide a consistent offset.
- **Errors matter most near a clinical cut-off.** patient087's LV EF read 38.3% vs 46.4%, crossing the 40% threshold for reduced EF, while patient009's 11.0% vs 15.0% was a larger relative error that changes nothing clinically.

## Post-processing

`keep_largest_blob` keeps the largest 3D connected component of each structure. On the first model (row 1, validation) it:

- fixed a stray-prediction outlier: patient009's RV HD95 went from 93.7/87.1 mm to 11.4/15.7 mm (ED/ES), bringing the mean RV HD95 from 10.7 to 6.8 mm. The median stayed at 5.2 mm, so the gain is from a few outliers, not from typical cases;
- slightly hurt cases where a structure is legitimately in separate pieces: myocardium HD95 3.7 to 3.9 mm, myocardium Dice down 0.007-0.011 on patients 004 and 042, and patient001's ED RV HD95 up from 2.2 to 10.0 mm.

The myocardium and RV can appear as separate pieces at the base of the heart and across the 10 mm slice gaps, so "largest component only" can delete real tissue. Both raw and post-processed numbers are therefore reported throughout. Applying it to the left ventricle only is a possible refinement that was not tried.

## Choosing the final model

Final configuration: `row4_dice` (residual blocks + attention gates, cross-entropy + Dice, 8,201,464 parameters) with largest-component post-processing, the last row of the ablation table. It had the best validation numbers overall, and was fixed before the test set was evaluated.

It keeps residual blocks and attention gates even though the ablation shows they did not measurably help. They did not hurt either, and the simpler plain U-Net + Dice is within noise of it; with a single seed there was no evidence-based reason to prefer one over the other, so the configuration with the best validation numbers was kept as planned.

Final model on validation, by phase (post-processed): Dice LV 0.968 / 0.932, RV 0.921 / 0.855, myocardium 0.897 / 0.907 (ED / ES).

## Test results

One evaluation of the final model on ACDC patients 101-150, run on 16 November 2026. The raw and post-processed versions came from the same run.

### Final (post-processed)

| | RV | Myocardium | LV |
|---|---|---|---|
| Dice (mean of ED and ES) | 0.909 | 0.903 | 0.943 |
| Dice ED | 0.935 | 0.895 | 0.966 |
| Dice ES | 0.883 | 0.910 | 0.921 |
| HD95 mean (mm) | 5.8 | 3.1 | 3.5 |
| HD95 median (mm) | 3.8 | 1.7 | 1.7 |
| HD95 mean ED (mm) | 5.1 | 2.4 | 2.4 |
| HD95 mean ES (mm) | 6.5 | 3.8 | 4.6 |

| Measurement | Bias | Mean absolute error | Correlation r | 95% limits of agreement |
|---|---|---|---|---|
| LV ejection fraction | +1.5 points | 2.5 points | 0.988 | -5.2 to +8.2 points |
| RV ejection fraction | +1.3 points | 5.2 points | 0.842 | -13.9 to +16.5 points |
| LV end-diastolic volume | -3.3 mL | 4.7 mL | 0.997 | -13.2 to +6.6 mL |
| Myocardial mass | +6.7 g | 8.4 g | 0.989 | -8.7 to +22.0 g |

LV EF mean absolute error by group (10 patients each): DCM 2.0, NOR 2.5, MINF 2.8, HCM 3.4, RV 1.8 points.

### Raw vs post-processed test results

| | Raw | Post-processed |
|---|---|---|
| Dice RV / Myo / LV | 0.909 / 0.902 / 0.945 | 0.909 / 0.903 / 0.943 |
| Dice ED, LV / RV / Myo | 0.965 / 0.935 / 0.895 | 0.966 / 0.935 / 0.895 |
| Dice ES, LV / RV / Myo | 0.925 / 0.883 / 0.909 | 0.921 / 0.883 / 0.910 |
| HD95 mean RV / Myo / LV (mm) | 5.7 / 3.1 / 3.3 | 5.8 / 3.1 / 3.5 |
| LV EF: bias, MAE, r | +1.3, 2.3, 0.989 | +1.5, 2.5, 0.988 |
| LV EF 95% limits of agreement | -5.1 to +7.7 | -5.2 to +8.2 |
| RV EF: MAE, r | 5.2, 0.841 | 5.2, 0.842 |
| LV EDV: bias, MAE, r | -3.3, 4.7, 0.997 | -3.3, 4.7, 0.997 |
| Myocardial mass: bias, MAE, r | +6.8, 8.5, 0.989 | +6.7, 8.4, 0.989 |

On the test set, post-processing was roughly neutral on average (LV Dice 0.945 to 0.943, LV EF error 2.3 to 2.5 points). Per patient, it showed both sides of the trade-off seen on validation:

- **Fixed:** patient135 (MINF), ES RV: a stray piece removed, HD95 31.9 to 12.7 mm, Dice 0.768 to 0.782.
- **Hurt:** patient142 (HCM), ES LV: the model's prediction was in separate pieces and the filter deleted a real one. Dice 0.899 to 0.673, HD95 1.9 to 30.5 mm, LV end-systolic volume 17.5 to 10.3 mL (experts: 19.9 mL), so LV EF 83.1% to 90.1% (experts: 81.6%). This one patient accounts for the entire drop in mean LV Dice.
- **Hurt, smaller:** patient108 (HCM), ES RV: HD95 10.0 to 20.1 mm, Dice 0.832 to 0.811.

A variant that filters only some structures could avoid the patient142 failure, but choosing it now would mean tuning on the test set, so the pre-registered configuration stands. Any such change would need to be chosen on validation and confirmed on new data.

### Individual cases

- **Clinical cut-off.** 18 of 50 patients have an LV EF below 40% by the experts' masks. The model puts 49 of 50 on the correct side of 40%; the exception is patient115 (MINF), 43.5% vs 36.5%.
- **Largest LV EF error:** patient138 (HCM), 78.0% vs 69.0% (9.0 points).
- **Largest RV EF errors:** patient120 (MINF) 77.5% vs 46.5%; patient144 (NOR) 68.4% vs 48.4%; patient135 (MINF) 34.0% vs 50.2%. For patient120 the model found 11.0 mL of RV at end-systole where the experts drew 32.0 mL (ES RV Dice 0.472). EF divides by the volumes, so an error in a small end-systolic RV becomes a large EF error. Without patient120, the RV EF correlation is 0.883 instead of 0.842.
- **HD95 granularity.** For the final model, 24 of the 100 RV HD95 values (50 patients x 2 phases) are exactly 10.0 mm, one slice gap; 10 LV and 9 myocardium values are too. They come from an extra or missing slice at the base or apex, not from in-plane errors.

### Comparison with the 2017 challenge winner

Bernard et al. 2018 report the winning entry (Isensee et al.) on the same 50 test patients (Tables III and IV):

| | This model | Winner | Gap |
|---|---|---|---|
| Dice LV ED | 0.966 | 0.968 | 0.002 |
| Dice LV ES | 0.921 | 0.931 | 0.010 |
| Dice RV ED | 0.935 | 0.946 | 0.011 |
| Dice RV ES | 0.883 | 0.899 | 0.016 |
| Dice Myo ED | 0.895 | 0.902 | 0.007 |
| Dice Myo ES | 0.910 | 0.919 | 0.009 |
| LV EF correlation | 0.988 | 0.991 | 0.003 |

Caveats: the metrics here come from this project's own code, not the organisers' evaluation platform. The challenge reported the full Hausdorff distance, not HD95, so distance metrics are not compared. The gaps are small but consistent: the winner is ahead on every row.

### Validation vs test

Test RV Dice (0.909) was higher than validation (0.888) and test LV Dice slightly lower (0.943 vs 0.950). These are different patients of different difficulty; the validation set has only 20 patients, including some very hard right ventricles. The two sets agree overall, and the higher test RV Dice should not be read as evidence of anything.

## v2: does the model know when it might be wrong?

v1 reports one answer per scan. v2 adds a measure of how far to trust it. Everything in this section up to the protocol was developed on the validation set (20 patients). Test-set results are added after one run under that protocol.

### Three seeds

The v1 model (`row4_dice`, seed 0) was trained twice more, with seeds 1 and 2 and otherwise identical settings. Validation, no post-processing:

| Model | Best epoch | Dice RV | Dice Myo | Dice LV | HD95 RV (mm) | HD95 Myo | HD95 LV | LV EF error | RV EF error |
|---|---|---|---|---|---|---|---|---|---|
| Seed 0 (the v1 model) | 45 | 0.887 | 0.902 | 0.949 | 6.9 | 4.2 | 3.3 | 2.2 | 5.9 |
| Seed 1 | 43 | 0.887 | 0.902 | 0.950 | 6.7 | 3.3 | 2.9 | 2.0 | 6.0 |
| Seed 2 | 31 | 0.878 | 0.905 | 0.951 | 8.4 | 2.5 | 2.6 | 2.2 | 6.7 |

- LV and myocardium Dice are within 0.003 across seeds. RV Dice moves by 0.009.
- This is the first measurement of seed-to-seed noise in this project, and it is as large as the RV gain the v1 ablation credited to the Dice loss (row 3: 0.877, row 4: 0.887). Seed 2 with the Dice loss (0.878) sits beside row 3 without it.
- The myocardium HD95 trade-off reported in v1 (3.1 to 4.2 mm) looks like a property of seed 0: the other two seeds give 3.3 and 2.5 mm.
- The v1 numbers are unchanged. Two more seeds of row 3 will be trained so the Dice-loss comparison can be made three against three.

### Where calibration is measured

Calibration is measured only on pixels within 8 pixels (10 mm) of the experts' heart labels, on the 224 x 224 grid: 1,755,884 pixels from the 20 validation patients. Far background is easy, and the model is right and sure about it, so including it would hide overconfidence. The margin was fixed before any calibration result was seen.

- **Confidence:** the largest of the four class probabilities at a pixel.
- **ECE (expected calibration error):** pixels are sorted into 10 equal-width confidence bins; ECE is the average gap between confidence and accuracy over the bins, weighted by pixels.

### Temperature scaling and the ensemble

Temperature scaling divides the logits by one number T before softmax. T is the value from 0.50 to 5.00, in steps of 0.01, with the lowest cross-entropy on those pixels. It cannot change which class wins, so masks, Dice and EF are untouched. The ensemble averages the three models' probabilities, and its temperature is fitted the same way on the average.

| Set-up | Temperature | Accuracy | Mean confidence | ECE | Cross-entropy |
|---|---|---|---|---|---|
| Single model | 1.00 | 93.6% | 98.2% | 4.6% | 0.2644 |
| Single + temperature | 2.07 | 93.6% | 94.4% | 1.0% | 0.1818 |
| Ensemble | 1.00 | 93.8% | 97.3% | 3.4% | 0.2066 |
| Ensemble + temperature | 1.79 | 93.8% | 94.4% | 0.6% | 0.1632 |

- All three single models are overconfident by a similar amount and fit similar temperatures: 2.07, 1.96 and 1.96 (ECE 4.6%, 4.4% and 4.5% before, 1.0% each after).
- Temperature scaling removes most of the calibration error. The ensemble alone removes less, but it is the only one of the two that changes accuracy.
- One number does not fix every bin. After scaling, the single model is still overconfident where it is unsure: where it says 76%, it is right 67% of the time.
- The "after" numbers are optimistic, because T was fitted and measured on the same pixels.

### Ensemble segmentation

Scored with the same code as v1 (`scripts/evaluate.py`), on validation:

| | Dice RV | Dice Myo | Dice LV | HD95 RV (mm) | HD95 Myo | HD95 LV | LV EF error | RV EF error |
|---|---|---|---|---|---|---|---|---|
| Single model (v1), raw | 0.887 | 0.902 | 0.949 | 6.9 | 4.2 | 3.3 | 2.2 | 5.9 |
| Ensemble, raw | 0.889 | 0.908 | 0.951 | 6.6 | 3.1 | 2.5 | 2.2 | 5.5 |
| Single model (v1), post-processed | 0.888 | 0.902 | 0.950 | 6.8 | 4.2 | 3.0 | 2.0 | 5.9 |
| Ensemble, post-processed | 0.890 | 0.907 | 0.952 | 6.6 | 3.0 | 2.4 | 2.1 | 5.5 |

### Uncertainty and flag for review

- **Per pixel:** the entropy of the calibrated ensemble probabilities, scaled so 0 is certain and 1 is a four-way coin flip; and the disagreement between members (the entropy of the average minus the average of the members' entropies).
- **Per scan:** the mean entropy over pixels within 10 mm of the predicted heart. The experts' labels are not used, because a new scan would not have any.

One scan is one patient at ED or ES, and its quality is the mean Dice over the three structures. Scans are ranked by the score and the most uncertain are set aside for a human. Validation, 40 scans, post-processed, mean Dice of the scans kept:

| Scans kept | 100% | 90% | 80% | 70% |
|---|---|---|---|---|
| Ranked by entropy | 0.916 | 0.920 | 0.923 | 0.924 |
| Ranked by disagreement | 0.916 | 0.920 | 0.922 | 0.924 |
| Best possible (ranked by true error) | 0.916 | 0.924 | 0.928 | 0.931 |

The rank correlation between the score and the true error is 0.54 for both scores. Of the 4 worst scans, 3 are among the 8 most uncertain.

### Out-of-distribution detection

There is no second hospital's data here, so unusual scans are simulated by damaging real ones in four ways, each at two strengths fixed in advance: Gaussian noise (standard deviation 0.25 and 0.5 of the scan's own), in-plane blur (1 and 2 pixels), washed-out contrast (gamma 0.7 and 0.5) and brightness drifting across the image (by ±30% and ±60%). Four scan-level scores are compared: entropy, disagreement, doubt (1 minus the largest probability) and energy (minus the log-sum-exp of the raw scores, averaged over the members). AUROC is the share of clean-damaged pairs in which the damaged scan scores higher: 1.0 is always, 0.5 is a coin flip.

Validation, 40 scans per row:

| Damage | Mean Dice | No heart found | Entropy | Disagreement | Doubt | Energy |
|---|---|---|---|---|---|---|
| None | 0.916 | 0 | | | | |
| Noise 0.25 | 0.776 | 0 | 0.98 | 0.98 | 0.98 | 0.96 |
| Noise 0.5 | 0.012 | 32 | 1.00 | 1.00 | 1.00 | 0.19 |
| Blur 1 px | 0.897 | 0 | 0.68 | 0.66 | 0.69 | 0.61 |
| Blur 2 px | 0.826 | 0 | 0.98 | 0.96 | 0.98 | 0.94 |
| Contrast 0.7 | 0.913 | 0 | 0.54 | 0.54 | 0.54 | 0.56 |
| Contrast 0.5 | 0.906 | 0 | 0.63 | 0.59 | 0.62 | 0.66 |
| Brightness drift 30% | 0.916 | 0 | 0.52 | 0.51 | 0.51 | 0.51 |
| Brightness drift 60% | 0.915 | 0 | 0.54 | 0.53 | 0.53 | 0.54 |

- Damage that hurts the segmentation is detected: noise and strong blur reach an AUROC of 0.96 to 1.00 with entropy, disagreement or doubt.
- Contrast and brightness changes barely move Dice (0.906 to 0.916) and are barely detected (0.51 to 0.66). Z-score normalisation and augmentation make the model robust to them, so there is little to detect.
- Energy was no better than the simpler scores and failed on heavy noise (0.19).
- Heavy noise destroys the segmentation (Dice 0.012). When no heart is found at all, the scan is given the top score for entropy, disagreement and doubt by rule, so the 1.00 in that row mostly reflects the rule: it applies to 32 of the 40 scans. (The count was added to the table after the protocol below was fixed; the other numbers did not change.)
- This is simulated damage, not scans from another scanner or hospital.

### Protocol for the v2 test-set evaluation

Fixed on 29 November 2026, before the test set was used for v2.

The v1 evaluation of the test set (16 November) stands as reported. v2 evaluates the same 50 patients once more, to measure things v1 did not. Between the two, the final v1 model was run on test patients to draw the README figures (PR #24); no choice was made from them.

Fixed in advance:

- **Ensemble members:** `row4_dice`, `row4_dice_seed1`, `row4_dice_seed2`.
- **Temperatures:** 2.07 for the single model and 1.79 for the ensemble, as fitted on validation. Nothing is fitted on the test set.
- **Calibration region and bins:** pixels within 10 mm of the experts' heart labels; 10 bins.
- **Post-processing:** largest connected component per structure, as in v1. Raw results are reported too.
- **Flag for review:** scans ranked by mean entropy near the predicted heart; 100%, 90%, 80% and 70% kept.
- **Out-of-distribution detection:** the four kinds of damage, two strengths and four scores above.
- **Figures:** uncertainty maps are drawn for the test scan with the highest uncertainty score and the scan at the median, chosen by that rule and not by eye.

The run is `scripts/run_v2_test.sh`, executed once. Its results are reported whatever they show, and no setting is changed afterwards because of them.

Known limits: the temperatures were fitted on 20 patients, the same 20 that chose each run's checkpoint; the out-of-distribution scans are simulated; everything is ACDC.

### Test results (v2)

One run of `scripts/run_v2_test.sh` on 29 November 2026, on ACDC patients 101-150. Its fifth step (out-of-distribution detection) ran out of memory on an 8 GB laptop at patient 27 of 50 without printing any result. That step was restarted with `scripts/run_v2_test_ood.sh`: same settings, and the only code change releases GPU memory after every scan (PR #34).

#### Calibration

5,282,364 pixels within 10 mm of the experts' heart labels. Temperatures are the validation ones.

| Set-up | Temperature | Accuracy | Mean confidence | ECE | Cross-entropy |
|---|---|---|---|---|---|
| Single model (v1) | 1.00 | 93.9% | 98.2% | 4.4% | 0.2525 |
| Single + temperature | 2.07 | 93.9% | 94.4% | 1.0% | 0.1764 |
| Ensemble | 1.00 | 94.2% | 97.2% | 3.0% | 0.1873 |
| Ensemble + temperature | 1.79 | 94.2% | 94.3% | 0.6% | 0.1535 |

The temperatures fitted on validation carried over to the test set: ECE is 1.0% and 0.6%, the same as on validation. Where the single model says 86%, it is right 62% of the time; the calibrated ensemble is right 82% of the time there.

![Reliability diagram on the test set: the v1 model and the calibrated ensemble](figures/v2_calibration.png)

#### Segmentation and clinical measurements

Ensemble of three, scored by the v1 code. The v1 rows are the v1 test results, repeated for comparison.

| | Dice RV | Dice Myo | Dice LV | HD95 RV (mm) | HD95 Myo | HD95 LV |
|---|---|---|---|---|---|---|
| Single model (v1), post-processed | 0.909 | 0.903 | 0.943 | 5.8 | 3.1 | 3.5 |
| Ensemble, post-processed | 0.914 | 0.905 | 0.947 | 5.0 | 3.2 | 3.1 |
| Single model (v1), raw | 0.909 | 0.902 | 0.945 | 5.7 | 3.1 | 3.3 |
| Ensemble, raw | 0.914 | 0.906 | 0.949 | 4.9 | 3.2 | 2.8 |

Ensemble by phase (post-processed), ED / ES: Dice LV 0.967 / 0.928, RV 0.941 / 0.887, myocardium 0.897 / 0.914. HD95 median: RV 2.6, myocardium 1.7, LV 1.7 mm.

Ensemble, post-processed, vs the experts' masks (v1 in brackets):

| Measurement | Bias | Mean absolute error | Correlation r | 95% limits of agreement |
|---|---|---|---|---|
| LV ejection fraction | +1.0 points (+1.5) | 2.3 points (2.5) | 0.989 (0.988) | -5.4 to +7.4 points |
| RV ejection fraction | +1.4 points (+1.3) | 5.5 points (5.2) | 0.825 (0.842) | -15.1 to +18.0 points |
| LV end-diastolic volume | -2.2 mL (-3.3) | 4.5 mL (4.7) | 0.997 (0.997) | -12.8 to +8.5 mL |
| Myocardial mass | +2.4 g (+6.7) | 7.0 g (8.4) | 0.986 (0.989) | -14.4 to +19.2 g |

- The ensemble is a small step up on Dice for every structure and on most clinical measurements. RV ejection fraction is the exception: its error and correlation are slightly worse than v1's.
- Clinical cut-off: 49 of 50 patients are on the correct side of 40% LV EF, as in v1, but the exception changed. It is now patient122 (DCM), 40.7% vs 29.9%, which is also the largest LV EF error (10.8 points; v1's largest was 9.0). patient115, the v1 exception, is now on the correct side.
- patient120's RV is still the largest RV EF error: 82.4% vs 46.5% (ES RV Dice 0.404).
- The post-processing failure seen in v1 repeated: for patient142 the filter again deleted a real piece of the end-systolic LV (Dice 0.909 raw, 0.677 post-processed).

#### Flag for review

100 scans (50 patients at ED and ES), post-processed, mean Dice of the scans kept:

| Scans kept | 100% | 90% | 80% | 70% |
|---|---|---|---|---|
| Ranked by entropy | 0.922 | 0.925 | 0.929 | 0.931 |
| Ranked by disagreement | 0.922 | 0.925 | 0.928 | 0.933 |
| Best possible (ranked by true error) | 0.922 | 0.930 | 0.934 | 0.937 |

The rank correlation between the score and the true error is 0.70 for both scores. Of the 10 worst scans, 6 are among the 20 most uncertain; the 4 missed are the end-systolic scans of patients 102, 123, 126 and 144.

![Mean Dice of the scans kept as the most uncertain are set aside](figures/v2_flag_for_review.png)

![Where the ensemble is wrong and where it is unsure, on two test scans](figures/v2_uncertainty_maps.png)

*The test scan with the highest uncertainty score (top) and the one at the median (bottom), chosen by that rule. Derived from ACDC (CC BY-NC-SA 4.0).*

#### Out-of-distribution detection

100 scans per row.

| Damage | Mean Dice | No heart found | Entropy | Disagreement | Doubt | Energy |
|---|---|---|---|---|---|---|
| None | 0.923 | 0 | | | | |
| Noise 0.25 | 0.799 | 0 | 0.95 | 0.93 | 0.94 | 0.94 |
| Noise 0.5 | 0.010 | 85 | 1.00 | 1.00 | 1.00 | 0.14 |
| Blur 1 px | 0.905 | 0 | 0.68 | 0.64 | 0.68 | 0.64 |
| Blur 2 px | 0.837 | 0 | 0.97 | 0.93 | 0.97 | 0.94 |
| Contrast 0.7 | 0.922 | 0 | 0.56 | 0.54 | 0.56 | 0.58 |
| Contrast 0.5 | 0.916 | 0 | 0.63 | 0.60 | 0.62 | 0.67 |
| Brightness drift 30% | 0.923 | 0 | 0.51 | 0.50 | 0.50 | 0.51 |
| Brightness drift 60% | 0.922 | 0 | 0.52 | 0.50 | 0.51 | 0.53 |

The pattern matches validation. Mild noise and strong blur lower Dice and are detected (AUROC 0.93 to 0.97). Contrast and brightness changes leave Dice within 0.007 of clean and are barely detected. With heavy noise no heart is found in 85 of 100 scans, so the 1.00 in that row mostly reflects the rule that such scans get the top score. Energy again failed on heavy noise (0.14).

## Results files

| File | Contents |
|---|---|
| [results/ablation_table.md](results/ablation_table.md) | the ablation table, as written by `scripts/ablation_table.py` |
| [results/test_summary.md](results/test_summary.md) | final test tables |
| [results/test_metrics_row4_postprocessed.csv](results/test_metrics_row4_postprocessed.csv) | per-patient test metrics, final model |
| [results/test_metrics_row4.csv](results/test_metrics_row4.csv) | per-patient test metrics, final model without post-processing |
| [results/val_metrics_row4_postprocessed.csv](results/val_metrics_row4_postprocessed.csv) | per-patient validation metrics, final model |
| [results/v2_test_metrics_ensemble_postprocessed.csv](results/v2_test_metrics_ensemble_postprocessed.csv) | v2: per-patient test metrics and uncertainty scores, ensemble |
| [results/v2_test_metrics_ensemble.csv](results/v2_test_metrics_ensemble.csv) | v2: the same without post-processing |
| [results/v2_val_metrics_ensemble_postprocessed.csv](results/v2_val_metrics_ensemble_postprocessed.csv) | v2: per-patient validation metrics, ensemble |
| `results/v2_val_calibration.json`, `results/v2_test_calibration.json` | v2: calibration of the four set-ups, with the reliability bins |
| `results/v2_val_flag.json`, `results/v2_test_flag.json` | v2: flag-for-review numbers |
| `results/v2_val_ood.json`, `results/v2_test_ood.json` | v2: out-of-distribution detection |

Columns: patient, diagnosis group, Dice and HD95 (mm) per structure and phase, LV and RV EDV/ESV (mL) and EF (%), and myocardial mass (g), each as `_pred` (model) and `_true` (experts' masks). They contain derived numbers only, no images.

## Reproduce

After `uv sync` and `uv run python scripts/download_acdc.py`:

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
