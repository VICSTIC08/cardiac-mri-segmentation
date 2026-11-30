# Cardiac MRI Segmentation

A PyTorch pipeline that outlines the heart in cardiac MRI and turns the outlines into the numbers cardiologists use: ventricular volumes, ejection fraction and myocardial mass. Trained and tested on the public [ACDC dataset](https://www.creatis.insa-lyon.fr/Challenge/acdc/) (150 patients).

![CI](https://github.com/VICSTIC08/cardiac-mri-segmentation/actions/workflows/ci.yml/badge.svg)

## Results

On 50 held-out test patients. Every choice was made on validation first, and the test set was run once per version.

- Dice 0.943 left ventricle, 0.909 right ventricle, 0.903 myocardium.
- Left ventricle ejection fraction within 2.5 points of the experts on average (r = 0.988).
- 0.002 to 0.016 Dice below the 2017 ACDC challenge winner, with a single 2D model trained on a laptop.
- v2 adds uncertainty. A 3-model ensemble with temperature scaling cuts calibration error from 4.4% to 0.6%, and its uncertainty score ranks scans by how wrong they are (rank correlation 0.70).

![LV ejection fraction: model vs experts on the 50 test patients](figures/ef_agreement.png)

Note: Each dot is one test patient. The model reads 1.5 points high on average.

<p align="center"><img src="figures/test_gallery.png" width="42%" alt="The model's outlines next to the experts' on one test patient from each diagnosis group"></p>

Note: One test patient from each diagnosis group, picked by median Dice, not by hand.

## How it works

```
ACDC scan (NIfTI)
  -> end-diastole and end-systole frames + voxel spacing
  -> resample to 1.25 mm -> normalize -> crop to 224 x 224
  |
  |-- train:     2D slices -> augmentation -> U-Net -> cross-entropy + Dice loss
  '-- evaluate:  every slice -> U-Net -> keep the largest 3D component
                 -> back to the original grid
                 -> Dice, HD95 (mm), volumes (mL), ejection fraction (%), mass (g)
```

## Test set

| | RV | Myocardium | LV |
|---|---|---|---|
| Dice | 0.909 | 0.903 | 0.943 |
| HD95 median (mm) | 3.8 | 1.7 | 1.7 |

Against the 2017 challenge winner (Isensee et al.) on the same 50 patients:

| Dice | This model | Winner |
|---|---|---|
| LV, ED / ES | 0.966 / 0.921 | 0.968 / 0.931 |
| RV, ED / ES | 0.935 / 0.883 | 0.946 / 0.899 |
| Myocardium, ED / ES | 0.895 / 0.910 | 0.902 / 0.919 |

Clinical measurements against the experts:

| | Mean error | r |
|---|---|---|
| LV ejection fraction | 2.5 points | 0.988 |
| RV ejection fraction | 5.2 points | 0.842 |
| LV end-diastolic volume | 4.7 mL | 0.997 |
| Myocardial mass | 8.4 g | 0.989 |

49 of 50 patients land on the right side of the 40% ejection fraction cutoff for heart failure. The right ventricle is the weakest part.

## Uncertainty (v2)

v2 trains two more copies of the model with different seeds and averages all three. Then one fitted number (the temperature) rescales their scores so the confidence matches how often they are right.

| Test set | Accuracy | Confidence | ECE |
|---|---|---|---|
| Single model | 93.9% | 98.2% | 4.4% |
| Ensemble + temperature | 94.2% | 94.3% | 0.6% |

![Where the ensemble is wrong and where it is unsure, on two test scans](figures/v2_uncertainty_maps.png)

Note: The unsure areas line up with the wrong ones, and the model never saw the experts' outlines.

- Setting aside the 20% of scans the model is least sure about raises the mean Dice of the rest from 0.922 to 0.929. 6 of the 10 worst scans are in that 20%.
- Scans damaged with noise or strong blur are caught (AUROC 0.93 to 0.97). Contrast and brightness changes are not, but they barely hurt the model either.
- The ensemble is a little better overall (LV Dice 0.947, LV ejection fraction error 2.3) but slightly worse on the right ventricle ejection fraction (5.5).

Full v2 results are in [EXPERIMENTS.md](EXPERIMENTS.md#v2-does-the-model-know-when-it-might-be-wrong).

## Ablation (validation)

Each row adds one change to the row above.

| Change | Dice RV | Dice Myo | Dice LV | LV EF error |
|---|---|---|---|---|
| Plain U-Net | 0.879 | 0.895 | 0.947 | 2.1 |
| + residual blocks | 0.878 | 0.894 | 0.942 | 2.7 |
| + attention gates | 0.877 | 0.899 | 0.945 | 2.8 |
| + Dice loss | 0.887 | 0.902 | 0.949 | 2.2 |
| + post-processing | 0.888 | 0.902 | 0.950 | 2.0 |

Residual blocks and attention gates didn't help. The Dice loss looked like the one real gain, but v2 found that changing only the seed moves RV Dice by about the same amount, so it may be noise.

## Design choices

- Patients are split by patient, not by slice, so no patient leaks into validation.
- The image and its mask get the same random augmentation, and a test checks they stay aligned. I added that test after finding a rotation bug like this during a research internship.
- The model is 2D because slices are about 10 mm apart.
- Metrics are computed in real units on each scan's original grid.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/VICSTIC08/cardiac-mri-segmentation.git
cd cardiac-mri-segmentation
uv sync
uv run pytest -q
uv run python scripts/download_acdc.py
uv run python scripts/train.py --name row4_dice --residual --attention
```

Every training, evaluation and v2 command is in [EXPERIMENTS.md](EXPERIMENTS.md#reproduce). The numbers behind this page are in [results/](results/).

## Limitations

- Each ablation row was trained once.
- One public dataset from one hospital, no outside validation.
- The damaged scans in v2 are simulated.
- The ensemble costs three times the compute.
- This is a learning project, not a medical device.

## Data and licence

No ACDC scans, masks or weights are in this repo. ACDC is under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and the example slices in `figures/` stay under that licence. Any use of ACDC must cite:

> O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE TMI*, 37(11), 2018. doi: [10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502)

Code is under the [MIT License](LICENSE).
