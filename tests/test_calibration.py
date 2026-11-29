"""Tests for calibration: collecting the pixels it is measured on, and temperature scaling."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cardioseg.evaluation.calibration import (
    collect_heart_pixels,
    fit_temperature,
    loss_at_temperature,
    near_heart,
)


class EchoModel(nn.Module):
    """A fake model whose score for class k is k x the pixel's brightness. No training needed."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.cat([images * k for k in range(4)], dim=1)


def tiny_loader() -> DataLoader:
    """Three 32x32 slices: two with a small 'heart', one empty. Image brightness = the label."""
    masks = torch.zeros(3, 32, 32, dtype=torch.long)
    # 10 rows x 14 columns: not square, so a swapped axis would show up.
    masks[0, 10:20, 8:22] = 2
    masks[0, 13:17, 10:14] = 3
    masks[1, 10:20, 10:20] = 1
    images = masks.unsqueeze(1).float()
    return DataLoader(TensorDataset(images, masks), batch_size=2)


def test_near_heart_grows_the_heart_by_the_margin():
    masks = torch.zeros(2, 32, 32, dtype=torch.long)
    masks[0, 10:20, 10:20] = 1
    near = near_heart(masks, margin=2)
    assert near[0].sum() == 14 * 14  # a 10x10 square grown by 2 on every side
    assert near[0, 8, 8] and not near[0, 7, 7]
    assert near[1].sum() == 0  # a slice with no heart contributes nothing


def test_collect_returns_one_row_of_scores_per_kept_pixel():
    logits, labels = collect_heart_pixels(
        EchoModel(), tiny_loader(), torch.device("cpu"), margin=2
    )
    assert logits.shape == (14 * 18 + 14 * 14, 4)
    assert labels.shape == (14 * 18 + 14 * 14,)
    assert labels.dtype == torch.long
    assert (labels == 3).sum() == 4 * 4  # every LV pixel of the mask was kept


def test_scores_and_labels_come_from_the_same_pixels():
    logits, labels = collect_heart_pixels(
        EchoModel(), tiny_loader(), torch.device("cpu"), margin=2
    )
    # EchoModel's class-1 score is the pixel's brightness, and brightness = label here.
    assert torch.equal(logits[:, 1], labels.float())


def honest_pixels(count: int = 20000) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake pixels from a perfectly honest model: each label is drawn from its own probabilities."""
    torch.manual_seed(0)
    logits = 2 * torch.randn(count, 4)
    labels = torch.multinomial(torch.softmax(logits, dim=1), 1).squeeze(1)
    return logits, labels


def test_temperature_one_changes_nothing():
    logits, labels = honest_pixels()
    plain = F.cross_entropy(logits, labels).item()
    assert loss_at_temperature(logits, labels, 1.0) == pytest.approx(plain)


def test_an_honest_model_needs_no_temperature():
    logits, labels = honest_pixels()
    assert fit_temperature(logits, labels) == pytest.approx(1.0, abs=0.05)


def test_fit_finds_the_temperature_of_an_overconfident_model():
    logits, labels = honest_pixels()
    too_sure = logits * 2  # doubling every score makes the model overconfident
    assert fit_temperature(too_sure, labels) == pytest.approx(2.0, abs=0.1)
