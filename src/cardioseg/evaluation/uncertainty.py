"""Where is the ensemble unsure? Per-pixel uncertainty maps and one score per scan.

Four ways to measure "unsure". The first three run from 0 (certain) to 1:
    entropy       how spread out the final probabilities are at a pixel
    disagreement  how much of that spread comes from the members contradicting each other
    doubt         1 - the biggest probability (the simplest score there is)
    energy        -log(sum(exp(scores))): high when all four raw scores are low, meaning
                  the pixel looks like nothing the model was trained on (no fixed range)
"""

import math

import numpy as np
import torch

from cardioseg.data.acdc import Scan
from cardioseg.data.preprocessing import (
    CROP_SIZE,
    center_crop_or_pad,
    normalize,
    resample_in_plane,
)
from cardioseg.evaluation.calibration import near_heart
from cardioseg.evaluation.ensemble import Ensemble
from cardioseg.evaluation.predict import resize_nearest, uncrop


def entropy(probs: torch.Tensor) -> torch.Tensor:
    """Entropy over the class axis (dim 1), divided by ln(4) so it runs from 0 to 1."""
    return -(probs * probs.clamp_min(1e-12).log()).sum(dim=1) / math.log(probs.shape[1])


@torch.no_grad()
def uncertainty_maps(
    ensemble: Ensemble, scan: Scan, device: torch.device, temperature: float = 1.0
) -> dict[str, np.ndarray]:
    """Run the ensemble on every slice of one scan, on the 224 x 224 grid.

    Returns image, labels, entropy, disagreement, doubt and energy, each
    (slices, 224, 224), plus the scan's size before cropping (needed to map labels back).
    """
    ensemble.eval()
    resampled = normalize(resample_in_plane(scan.image, scan.spacing, is_mask=False))
    image = center_crop_or_pad(resampled, CROP_SIZE, fill=float(resampled.min()))
    batch = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(
        1
    )

    logits = ensemble.member_logits(batch.to(device)).cpu()  # (M, S, 4, H, W)
    members = torch.softmax(logits, dim=2)
    average = members.mean(dim=0)
    final = torch.softmax(average.clamp_min(1e-12).log() / temperature, dim=1)
    # Disagreement = entropy of the average minus the average of the members' entropies.
    disagreement = entropy(average) - torch.stack([entropy(m) for m in members]).mean(
        dim=0
    )
    return {
        "image": batch.squeeze(1).numpy(),
        "labels": final.argmax(dim=1).numpy(),
        "entropy": entropy(final).numpy(),
        "disagreement": disagreement.clamp_min(0).numpy(),
        "doubt": (1 - final.max(dim=1).values).numpy(),
        "energy": (-torch.logsumexp(logits, dim=2)).mean(dim=0).numpy(),
        "resampled_shape": resampled.shape[:2],
    }


def scan_scores(maps: dict[str, np.ndarray]) -> dict[str, float]:
    """One number per scan: the average uncertainty near the PREDICTED heart.

    The experts' labels are not used, because a real new scan would not have any.
    If no heart was predicted at all, the 0-to-1 scores are 1.0 (as unsure as it gets)
    and energy is averaged over the whole image.
    """
    near = near_heart(torch.from_numpy(maps["labels"])).numpy()
    if not near.any():
        return {
            "entropy": 1.0,
            "disagreement": 1.0,
            "doubt": 1.0,
            "energy": float(maps["energy"].mean()),
        }
    return {
        name: float(maps[name][near].mean())
        for name in ("entropy", "disagreement", "doubt", "energy")
    }


def labels_on_original_grid(maps: dict[str, np.ndarray], scan: Scan) -> np.ndarray:
    """Send the 224 x 224 labels back to the scan's own grid, the same way predict_scan does."""
    labels = maps["labels"].transpose(1, 2, 0).astype(np.uint8)  # (H, W, slices)
    labels = uncrop(labels, maps["resampled_shape"])
    return resize_nearest(labels, scan.image.shape[:2])


def rank_correlation(a: list[float], b: list[float]) -> float:
    """Spearman correlation: do the two lists put the scans in the same order? -1 to 1."""
    rank_a = np.argsort(np.argsort(a))
    rank_b = np.argsort(np.argsort(b))
    return float(np.corrcoef(rank_a, rank_b)[0, 1])


def kept_mean(scores: list[float], values: list[float], keep: float) -> float:
    """Send the most uncertain scans to a human; return the mean `value` of the ones kept.

    keep = 0.8 means the 80% of scans with the LOWEST uncertainty score are kept.
    """
    order = np.argsort(scores)  # most certain first
    count = max(1, round(len(scores) * keep))
    return float(np.mean(np.asarray(values)[order[:count]]))
