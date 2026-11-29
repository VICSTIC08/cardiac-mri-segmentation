"""Tests for the uncertainty maps and the flag-for-review maths."""

import numpy as np
import pytest
import torch

from cardioseg.data.acdc import Scan
from cardioseg.evaluation.ensemble import Ensemble
from cardioseg.evaluation.uncertainty import (
    entropy,
    kept_mean,
    labels_on_original_grid,
    rank_correlation,
    scan_scores,
    uncertainty_maps,
)


class Fixed(torch.nn.Module):
    """A fake model that always answers with the same probabilities at every pixel."""

    def __init__(self, *probs: float):
        super().__init__()
        self.scores = torch.tensor(probs).log()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, _, h, w = images.shape
        return self.scores.view(1, 4, 1, 1).expand(b, 4, h, w)


def fake_scan() -> Scan:
    image = np.random.default_rng(0).random((100, 120, 3)).astype(np.float32)
    mask = np.zeros((100, 120, 3), dtype=np.uint8)
    return Scan(image=image, mask=mask, spacing=(1.25, 1.25, 10.0))


def test_entropy_known_answers():
    certain = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    coin_flip = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
    assert entropy(certain).item() == pytest.approx(0.0, abs=1e-6)
    assert entropy(coin_flip).item() == pytest.approx(1.0, abs=1e-6)


def test_members_that_agree_have_zero_disagreement():
    ensemble = Ensemble([Fixed(0.1, 0.1, 0.1, 0.7)] * 3)
    maps = uncertainty_maps(ensemble, fake_scan(), torch.device("cpu"))
    assert maps["labels"].shape == (3, 224, 224)
    assert (maps["labels"] == 3).all()
    assert maps["disagreement"].max() == pytest.approx(0.0, abs=1e-5)
    assert maps["entropy"].min() > 0.5  # 70% sure is still quite unsure


def test_members_that_contradict_each_other_disagree():
    ensemble = Ensemble([Fixed(0.97, 0.01, 0.01, 0.01), Fixed(0.01, 0.01, 0.01, 0.97)])
    maps = uncertainty_maps(ensemble, fake_scan(), torch.device("cpu"))
    assert maps["disagreement"].min() > 0.3


def test_scan_with_no_predicted_heart_scores_as_unsure_as_possible():
    ensemble = Ensemble([Fixed(0.97, 0.01, 0.01, 0.01)])  # background everywhere
    maps = uncertainty_maps(ensemble, fake_scan(), torch.device("cpu"))
    scores = scan_scores(maps)
    assert scores["entropy"] == scores["disagreement"] == scores["doubt"] == 1.0


def test_kept_mean_drops_the_most_uncertain_scans():
    scores = [0.1, 0.2, 0.3, 0.9]  # the last scan is the one the model doubts
    dice = [0.95, 0.94, 0.93, 0.60]
    assert kept_mean(scores, dice, keep=1.0) == pytest.approx(0.855)
    assert kept_mean(scores, dice, keep=0.75) == pytest.approx(0.94)


def test_rank_correlation_known_answers():
    assert rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_labels_go_back_to_the_scan_grid():
    ensemble = Ensemble([Fixed(0.1, 0.1, 0.1, 0.7)])
    scan = fake_scan()
    maps = uncertainty_maps(ensemble, scan, torch.device("cpu"))
    labels = labels_on_original_grid(maps, scan)
    assert labels.shape == scan.image.shape
    assert (labels == 3).all()


def test_confident_scores_give_low_doubt_and_low_energy():
    sure = uncertainty_maps(
        Ensemble([Fixed(0.97, 0.01, 0.01, 0.01)]), fake_scan(), torch.device("cpu")
    )
    unsure = uncertainty_maps(
        Ensemble([Fixed(0.4, 0.2, 0.2, 0.2)]), fake_scan(), torch.device("cpu")
    )
    assert sure["doubt"].max() == pytest.approx(0.03, abs=1e-5)
    assert unsure["doubt"].min() == pytest.approx(0.6, abs=1e-5)
