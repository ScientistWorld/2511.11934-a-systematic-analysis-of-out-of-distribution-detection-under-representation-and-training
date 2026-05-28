import torch
from torch import nn
import torch.nn.functional as F


class SmallVGG(nn.Module):
    """VGG-style CNN with a penultimate feature vector for CSF evaluation."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(128, num_classes)

    def encode(self, x):
        return self.projector(self.features(x))

    def forward(self, x, return_features=False):
        h = self.encode(x)
        logits = self.classifier(h)
        if return_features:
            return logits, h
        return logits


def deep_gambler_loss(logits, labels, reward: float):
    if reward <= 1.0:
        raise ValueError("Deep Gamblers reward must be greater than 1 so abstention is not free.")
    probs = F.softmax(logits, dim=1)
    class_probs = probs[:, :-1]
    reservation = probs[:, -1]
    true_probs = class_probs.gather(1, labels[:, None]).squeeze(1)
    # The reservation probability is paid out at 1 / reward, matching the
    # gambler's portfolio objective and preventing all-reservation collapse.
    gain = true_probs + reservation / reward
    return -torch.log(gain.clamp_min(1e-12)).mean()
