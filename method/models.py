import torch
from torch import nn
import torch.nn.functional as F


# FD-Shifts CIFAR-10 normalisation (Jaeger et al., 2022), which the paper adopts.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def normalize_uint8(images: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 32, 32, 3) on any device -> normalized float (B, 3, 32, 32)."""
    x = images.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CIFAR10_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment_batch(x: torch.Tensor, generator: torch.Generator, cutout: int = 0) -> torch.Tensor:
    """FD-Shifts CIFAR-10 training augmentation on a normalized NCHW batch, on the batch's device.

    Same order as the FD-Shifts transform list (to_tensor, normalize, random_crop,
    hflip, cutout): zero-pad by 4 *after* normalisation, random 32x32 crop,
    random horizontal flip, then (``cutout > 0``) one random cutout x cutout
    square set to zero (DeVries & Taylor, 2017), clipped at the image border.
    """
    b = x.shape[0]
    dev = x.device
    padded = F.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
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


VGG13_CFG = [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]


class CIFARVGG13(nn.Module):
    """VGG-13 of the paper's CNN experiments (FD-Shifts ``vgg13`` network, dropout variant).

    Layout of the FD-Shifts encoder with ``dropout_rate=1``: 3x3 conv + BN +
    ReLU blocks [64, 64, M, 128, 128, M, 256, 256, M, 512, 512, M, 512, 512, M];
    dropout (0.3 after the first conv, 0.4 after every other conv that is not
    followed by max-pooling); then dropout 0.5, a 512->512 fully connected layer
    with ReLU and dropout 0.5. Its output is the penultimate feature h; the
    classifier is one linear layer on h (K outputs, K+1 for Deep Gamblers).
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 1.0, fc_dim: int = 512):
        super().__init__()
        layers, in_ch = [], 3
        for ix, x in enumerate(VGG13_CFG):
            if x == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                continue
            layers += [nn.Conv2d(in_ch, x, kernel_size=3, padding=1), nn.BatchNorm2d(x), nn.ReLU(inplace=True)]
            if dropout_rate > 0 and VGG13_CFG[ix + 1] != "M":
                layers.append(nn.Dropout(dropout_rate * (0.3 if ix == 0 else 0.4)))
            in_ch = x
        self.features = nn.Sequential(*layers)
        self.projector = nn.Sequential(
            nn.Dropout(dropout_rate * 0.5),
            nn.Flatten(),
            nn.Linear(512, fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
        )
        self.classifier = nn.Linear(fc_dim, num_classes)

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
