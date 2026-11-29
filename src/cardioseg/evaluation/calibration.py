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
