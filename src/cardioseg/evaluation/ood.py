"""Out-of-distribution (OOD) detection: can the model tell when a scan is unlike its training data?

There is no second hospital's data here, so "unusual" scans are made by damaging real ones
in four ways a scanner or a bad acquisition could: noise, blur, washed-out contrast and
uneven brightness. A good uncertainty score should be higher on the damaged scan.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

# name -> (mild, strong). Fixed before any result was looked at.
LEVELS = {
    "noise": (0.25, 0.5),  # noise standard deviation, as a share of the scan's own
    "blur": (1.0, 2.0),  # Gaussian blur width in pixels, within each slice
    "contrast": (0.7, 0.5),  # gamma: below 1 washes out the dark-to-bright range
    "bias": (
        0.3,
        0.6,
    ),  # brightness drifts by +/- this share from one corner to the other
}


def corrupt(image: np.ndarray, kind: str, level: float, seed: int = 0) -> np.ndarray:
    """A damaged copy of one scan (width, height, slices). The original is not changed."""
    image = image.astype(np.float32)
    if kind == "noise":
        rng = np.random.default_rng(seed)
        return image + rng.normal(0, level * image.std(), image.shape).astype(
            np.float32
        )
    if kind == "blur":
        return gaussian_filter(image, sigma=(level, level, 0))  # never across slices
    if kind == "contrast":
        low, high = image.min(), image.max()
        scaled = (image - low) / (high - low + 1e-8)  # 0 to 1
        return (scaled**level * (high - low) + low).astype(np.float32)
    if kind == "bias":
        rows = np.linspace(-1, 1, image.shape[0])[:, None, None]
        cols = np.linspace(-1, 1, image.shape[1])[None, :, None]
        return (image * (1 + level * (rows + cols) / 2)).astype(np.float32)
    raise ValueError(f"unknown corruption: {kind}")


def auroc(clean: list[float], damaged: list[float]) -> float:
    """How well does a score separate damaged scans from clean ones?

    The share of (clean, damaged) pairs in which the damaged scan has the higher score.
    1.0 = always, 0.5 = no better than a coin flip. Ties count as half.
    """
    clean_scores = np.asarray(clean)[:, None]
    damaged_scores = np.asarray(damaged)[None, :]
    wins = (damaged_scores > clean_scores).mean()
    ties = (damaged_scores == clean_scores).mean()
    return float(wins + ties / 2)
