# Build notebooks

Three snapshots from the notebooks in this folder, kept as they were made.

![First look at the data: one ACDC slice and the experts' labels](../figures/build/01_first_look.png)

*Day 2, [01_explore_acdc.ipynb](01_explore_acdc.ipynb): the first patient loaded from the raw NIfTI files, with the experts' labels overlaid. The same notebook computes a first ejection fraction by hand from the masks.*

![A hand-written 3x3 vertical-edge filter applied to an MRI slice](../figures/build/02_edge_filter.png)

*[02_how_a_network_sees.ipynb](02_how_a_network_sees.ipynb): one hand-written 3x3 edge filter run with `conv2d`. Every convolution layer in the U-Net does this same operation, with filters it learns instead of filters written by hand. Red and blue are opposite edge directions.*

![First plain U-Net: MRI, experts' mask and prediction on a validation patient](../figures/build/03_first_baseline.png)

*The first trained model (plain U-Net, cross-entropy only, row 1 of the ablation) on three slices of a validation patient it never trained on. Already close to the experts; the final model's results are in the gallery above.*
