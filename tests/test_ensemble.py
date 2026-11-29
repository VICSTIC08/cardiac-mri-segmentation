"""Tests for averaging several models' predictions."""

import torch

from cardioseg.evaluation.ensemble import Ensemble, ensemble_logits


def scores(*probs: float) -> torch.Tensor:
    """One pixel's scores that softmax turns into exactly these probabilities."""
    return torch.tensor([probs]).log()


def test_disagreeing_members_make_the_ensemble_less_sure():
    one = scores(0.7, 0.1, 0.1, 0.1)  # this member says class 0
    two = scores(0.1, 0.7, 0.1, 0.1)  # this one says class 1
    probs = torch.softmax(ensemble_logits([one, two]), dim=1)
    assert torch.allclose(probs, torch.tensor([[0.4, 0.4, 0.1, 0.1]]), atol=1e-6)


def test_agreeing_members_stay_as_sure():
    one = scores(0.7, 0.1, 0.1, 0.1)
    probs = torch.softmax(ensemble_logits([one, one, one]), dim=1)
    assert torch.allclose(probs, torch.tensor([[0.7, 0.1, 0.1, 0.1]]), atol=1e-6)


def test_ensemble_keeps_one_row_per_pixel():
    torch.manual_seed(0)
    members = [torch.randn(50, 4) for _ in range(3)]
    combined = ensemble_logits(members)
    assert combined.shape == (50, 4)
    assert torch.allclose(torch.softmax(combined, dim=1).sum(dim=1), torch.ones(50))


class Fixed(torch.nn.Module):
    """A fake model that always answers with the same probabilities at every pixel."""

    def __init__(self, *probs: float):
        super().__init__()
        self.scores = torch.tensor(probs).log()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, _, h, w = images.shape
        return self.scores.view(1, 4, 1, 1).expand(b, 4, h, w)


def test_ensemble_model_averages_its_members():
    ensemble = Ensemble([Fixed(0.7, 0.1, 0.1, 0.1), Fixed(0.1, 0.7, 0.1, 0.1)])
    probs = torch.softmax(ensemble(torch.zeros(2, 1, 8, 8)), dim=1)
    assert probs.shape == (2, 4, 8, 8)
    assert torch.allclose(
        probs[0, :, 0, 0], torch.tensor([0.4, 0.4, 0.1, 0.1]), atol=1e-6
    )
