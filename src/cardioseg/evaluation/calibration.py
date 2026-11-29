"""Calibration: does the model's confidence match how often it is right?

Everything here works on FLAT lists of pixels:
    logits  (N, 4)  the model's 4 raw scores for each of N pixels
    labels  (N,)    the experts' class (0-3) for the same N pixels

Only pixels near the heart are used. Far-away background is easy and the model is
almost always right and sure about it, so including it would hide any overconfidence.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

HEART_MARGIN_PX = 8  # 8 pixels x 1.25 mm = 10 mm around the experts' heart labels


def near_heart(masks: torch.Tensor, margin: int = HEART_MARGIN_PX) -> torch.Tensor:
    """True for every pixel within `margin` pixels of a heart label (1, 2 or 3).

    masks: (B, H, W) labels. Returns (B, H, W) True/False. A slice with no heart is all False.
    """
    heart = (masks > 0).float().unsqueeze(1)  # (B, 1, H, W) of 0s and 1s
    # Max-pooling a 0/1 picture grows every 1 outwards by `margin` pixels in each direction.
    grown = F.max_pool2d(heart, kernel_size=2 * margin + 1, stride=1, padding=margin)
    return grown.squeeze(1) > 0


@torch.no_grad()  # just looking at the model's scores, not learning
def collect_heart_pixels(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    margin: int = HEART_MARGIN_PX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model on every slice and keep the scores and true labels of pixels near the heart.

    Returns logits (N, 4) and labels (N,), both on the CPU.
    """
    model.eval()
    all_logits, all_labels = [], []
    for images, masks in loader:
        logits = model(images.to(device)).cpu()  # (B, 4, H, W)
        keep = near_heart(masks, margin)  # (B, H, W) True/False
        # Move the class axis last, so each pixel's 4 scores sit together: (B, H, W, 4).
        all_logits.append(logits.permute(0, 2, 3, 1)[keep])  # (n, 4)
        all_labels.append(masks[keep])  # (n,)
    return torch.cat(all_logits), torch.cat(all_labels)


# Temperature scaling: divide every score by one number T before softmax.
# T > 1 makes the model less sure, T < 1 more sure. The winning class never changes.
TEMPERATURES = [t / 100 for t in range(50, 501)]  # 0.50, 0.51, ..., 5.00


def loss_at_temperature(
    logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0
) -> float:
    """Average cross-entropy, -ln(p of the true class), after dividing the scores by `temperature`.

    Lower is better: the model is being more honest about how sure it should be.
    """
    return F.cross_entropy(logits / temperature, labels).item()


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Try every temperature from 0.50 to 5.00 and return the one with the lowest cross-entropy."""
    return min(TEMPERATURES, key=lambda t: loss_at_temperature(logits, labels, t))


BINS = 10  # confidence bins: 0-10%, 10-20%, ..., 90-100%


def reliability_bins(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    bins: int = BINS,
) -> list[dict]:
    """Sort pixels into bins by how sure the model is, then check each bin against reality.

    For each bin: `count` pixels, their average `confidence` (what the model said) and
    their `accuracy` (how often it was right). An honest model has confidence = accuracy.
    """
    probs = torch.softmax(logits / temperature, dim=1)
    confidence, guess = probs.max(
        dim=1
    )  # the biggest probability and which class it is
    correct = (guess == labels).float()
    index = (confidence * bins).long().clamp(max=bins - 1)  # 0.93 -> bin 9
    rows = []
    for b in range(bins):
        inside = index == b
        count = int(inside.sum())
        rows.append(
            {
                "count": count,
                "confidence": confidence[inside].mean().item() if count else None,
                "accuracy": correct[inside].mean().item() if count else None,
            }
        )
    return rows


def expected_calibration_error(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    bins: int = BINS,
) -> float:
    """ECE: the average gap between confidence and accuracy, weighted by pixels per bin.

    0 means perfectly honest. 0.05 means the model's confidence is off by 5 points on average.
    """
    rows = reliability_bins(logits, labels, temperature, bins)
    total = sum(row["count"] for row in rows)
    return sum(
        row["count"] / total * abs(row["accuracy"] - row["confidence"])
        for row in rows
        if row["count"]
    )
