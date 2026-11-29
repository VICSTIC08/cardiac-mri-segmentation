"""Tests for damaging scans on purpose and for the AUROC score."""

import numpy as np
import pytest

from cardioseg.evaluation.ood import LEVELS, auroc, corrupt


def scan_image() -> np.ndarray:
    return np.random.default_rng(0).random((40, 50, 3)).astype(np.float32)


@pytest.mark.parametrize("kind", list(LEVELS))
def test_every_corruption_keeps_the_shape_and_changes_the_image(kind):
    image = scan_image()
    before = image.copy()
    damaged = corrupt(image, kind, LEVELS[kind][1])
    assert damaged.shape == image.shape
    assert damaged.dtype == np.float32
    assert not np.allclose(damaged, image)
    assert np.array_equal(image, before)  # the original is untouched


def test_noise_is_the_same_for_the_same_seed():
    image = scan_image()
    assert np.array_equal(
        corrupt(image, "noise", 0.5, seed=3), corrupt(image, "noise", 0.5, seed=3)
    )
    assert not np.array_equal(
        corrupt(image, "noise", 0.5, seed=3), corrupt(image, "noise", 0.5, seed=4)
    )


def test_blur_smooths_within_slices_only():
    image = np.zeros((21, 21, 3), dtype=np.float32)
    image[10, 10, 1] = 1.0  # one bright pixel on the middle slice
    blurred = corrupt(image, "blur", 2.0)
    assert blurred[10, 10, 1] < 1.0  # spread out within its slice
    assert blurred[:, :, 0].max() == 0.0  # nothing leaked into the next slice


def test_auroc_known_answers():
    assert auroc([0.1, 0.2], [0.8, 0.9]) == 1.0  # damaged always higher
    assert auroc([0.8, 0.9], [0.1, 0.2]) == 0.0  # always lower
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5  # cannot tell them apart
    assert auroc([0.1, 0.3], [0.2, 0.4]) == pytest.approx(0.75)
