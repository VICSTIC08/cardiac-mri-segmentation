"""An ensemble: several models trained the same way from different random seeds, asked together.

Where the members agree, the average stays confident. Where they disagree, the average
is spread across classes, so the ensemble is less sure exactly where it should be.
"""

import json
from pathlib import Path

import torch

from cardioseg.models.unet import UNet


def load_member(run_dir: Path, device: torch.device) -> UNet:
    """Rebuild one trained model from its run folder (config.json + best.pt)."""
    config = json.loads((run_dir / "config.json").read_text())
    model = UNet(residual=config["residual"], attention=config["attention"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device)


def ensemble_logits(member_logits: list[torch.Tensor]) -> torch.Tensor:
    """Average the members' probabilities, then take the log.

    member_logits: one (N, 4) tensor per model, all for the same N pixels.
    Softmax undoes the log (softmax(log p) = p), so the result can be used anywhere a
    single model's scores are used: temperature scaling, ECE and the rest work unchanged.
    """
    probs = torch.stack([torch.softmax(logits, dim=1) for logits in member_logits])
    return probs.mean(dim=0).clamp_min(1e-12).log()


class Ensemble(torch.nn.Module):
    """Several models that answer as one.

    forward() returns the log of the members' average probabilities, so an Ensemble can be
    passed to any code written for a single model (predict_scan, collect_heart_pixels).
    """

    def __init__(self, members: list[torch.nn.Module]):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def member_logits(self, images: torch.Tensor) -> torch.Tensor:
        """Each member's raw scores, stacked: (members, B, 4, H, W)."""
        return torch.stack([m(images) for m in self.members])

    def member_probabilities(self, images: torch.Tensor) -> torch.Tensor:
        """Each member's probabilities, stacked: (members, B, 4, H, W)."""
        return torch.softmax(self.member_logits(images), dim=2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.member_probabilities(images).mean(dim=0).clamp_min(1e-12).log()
