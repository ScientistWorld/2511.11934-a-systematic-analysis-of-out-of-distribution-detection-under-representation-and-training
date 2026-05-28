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


class CIFARVGG13(nn.Module):
    """VGG-13-style CIFAR classifier used by the paper's CNN experiments."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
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
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(512, num_classes)

    def encode(self, x):
        return self.projector(self.features(x))

    def forward(self, x, return_features=False):
        h = self.encode(x)
        logits = self.classifier(h)
        if return_features:
            return logits, h
        return logits


def build_model(name: str, num_classes: int):
    if name == "small_vgg":
        return SmallVGG(num_classes=num_classes)
    if name == "vgg13":
        return CIFARVGG13(num_classes=num_classes)
    raise ValueError(f"unknown model: {name}")


def deep_gambler_loss(logits, labels, reward: float):
    if reward <= 1.0:
        raise ValueError("Deep Gamblers reward must be greater than 1.")
    probs = F.softmax(logits, dim=1)
    class_probs = probs[:, :-1]
    reservation = probs[:, -1]
    true_probs = class_probs.gather(1, labels[:, None]).squeeze(1)
    # Appendix A.2.3 defines the Deep Gamblers wealth as o * p_y + p_abstain.
    wealth = reward * true_probs + reservation
    return -torch.log(wealth.clamp_min(1e-12)).mean()
