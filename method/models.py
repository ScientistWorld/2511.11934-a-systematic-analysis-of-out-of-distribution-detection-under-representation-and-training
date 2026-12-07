import torch
from torch import nn
import torch.nn.functional as F


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def normalize_uint8(images: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 32, 32, 3) on any device -> normalized float (B, 3, 32, 32)."""
    x = images.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CIFAR10_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment_batch(x: torch.Tensor, generator: torch.Generator, cutout: int = 0) -> torch.Tensor:
    """Standard CIFAR augmentation on a normalized NCHW batch, done on the batch's device.

    Reflect-pad by 4, random 32x32 crop, random horizontal flip (the same
    augmentation the earlier CPU data loader used). ``cutout > 0`` additionally
    zeroes one random cutout x cutout square per image (DeVries & Taylor, 2017).
    """
    b = x.shape[0]
    dev = x.device
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (b,), device=dev, generator=generator)
    ox = torch.randint(0, 9, (b,), device=dev, generator=generator)
    ar = torch.arange(32, device=dev)
    # Row crop: index[b, c, i, j] = oy[b] + i over the 40 padded columns.
    rows = (oy[:, None] + ar[None, :])[:, None, :, None].expand(b, 3, 32, 40)
    cropped = padded.gather(2, rows)
    # Column crop: index[b, c, i, j] = ox[b] + j.
    cols = (ox[:, None] + ar[None, :])[:, None, None, :].expand(b, 3, 32, 32)
    cropped = cropped.gather(3, cols)
    flip = torch.rand(b, device=dev, generator=generator) < 0.5
    out = torch.where(flip[:, None, None, None], cropped.flip(3), cropped)
    if cutout > 0:
        cy = torch.randint(0, 32, (b,), device=dev, generator=generator)
        cx = torch.randint(0, 32, (b,), device=dev, generator=generator)
        half = cutout // 2
        my = (ar[None, :] >= (cy[:, None] - half)) & (ar[None, :] < (cy[:, None] - half + cutout))
        mx = (ar[None, :] >= (cx[:, None] - half)) & (ar[None, :] < (cx[:, None] - half + cutout))
        hole = my[:, :, None] & mx[:, None, :]
        out = out.masked_fill(hole[:, None, :, :], 0.0)
    return out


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
