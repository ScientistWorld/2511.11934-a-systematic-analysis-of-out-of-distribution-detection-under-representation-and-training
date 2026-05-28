import os
import pickle
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parents[1] / "data" / "downloads"))


@dataclass
class ImageSplit:
    images: np.ndarray
    labels: np.ndarray


def _unpickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _ensure_extracted(archive: Path, member_dir: str) -> Path:
    target = DATA_ROOT / member_dir
    if not target.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(DATA_ROOT)
    return target


def _reshape_cifar(flat: np.ndarray) -> np.ndarray:
    images = flat.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images.astype(np.uint8)


def load_cifar10(train: bool) -> ImageSplit:
    root = _ensure_extracted(DATA_ROOT / "cifar-10-python.tar.gz", "cifar-10-batches-py")
    if train:
        arrays, labels = [], []
        for idx in range(1, 6):
            batch = _unpickle(root / f"data_batch_{idx}")
            arrays.append(batch["data"])
            labels.extend(batch["labels"])
        return ImageSplit(_reshape_cifar(np.concatenate(arrays)), np.asarray(labels, dtype=np.int64))
    batch = _unpickle(root / "test_batch")
    return ImageSplit(_reshape_cifar(batch["data"]), np.asarray(batch["labels"], dtype=np.int64))


def load_cifar100(train: bool) -> ImageSplit:
    root = _ensure_extracted(DATA_ROOT / "cifar-100-python.tar.gz", "cifar-100-python")
    batch = _unpickle(root / ("train" if train else "test"))
    return ImageSplit(_reshape_cifar(batch["data"]), np.asarray(batch["fine_labels"], dtype=np.int64))


def load_svhn_test() -> ImageSplit:
    mat_path = DATA_ROOT / "svhn-test_32x32.mat"
    data = loadmat(mat_path)
    images = data["X"].transpose(3, 0, 1, 2).astype(np.uint8)
    labels = data["y"].reshape(-1).astype(np.int64)
    labels[labels == 10] = 0
    return ImageSplit(images, labels)


class ArrayImageDataset:
    def __init__(self, images, labels, mean=None, std=None, max_items=None, seed=0, augment=False):
        if max_items is not None and len(images) > max_items:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(images), size=max_items, replace=False)
            images = images[idx]
            labels = labels[idx]
        self.images = images
        self.labels = labels
        self.mean = np.asarray(mean if mean is not None else [0.4914, 0.4822, 0.4465], dtype=np.float32)
        self.std = np.asarray(std if std is not None else [0.2470, 0.2435, 0.2616], dtype=np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        import torch

        image = self.images[index]
        if self.augment:
            padded = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            top = np.random.randint(0, 9)
            left = np.random.randint(0, 9)
            image = padded[top : top + 32, left : left + 32]
            if np.random.random() < 0.5:
                image = image[:, ::-1]
        image = np.ascontiguousarray(image).astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        return tensor, int(self.labels[index])


def check_downloads() -> None:
    required = [
        DATA_ROOT / "cifar-10-python.tar.gz",
        DATA_ROOT / "cifar-100-python.tar.gz",
        DATA_ROOT / "svhn-test_32x32.mat",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(f"Missing downloaded data files:\n{joined}\nRun scripts/download.sh first.")


def dataset_sizes() -> dict:
    check_downloads()
    return {
        "cifar10_train": os.path.getsize(DATA_ROOT / "cifar-10-python.tar.gz"),
        "cifar100": os.path.getsize(DATA_ROOT / "cifar-100-python.tar.gz"),
        "svhn_test": os.path.getsize(DATA_ROOT / "svhn-test_32x32.mat"),
    }


if __name__ == "__main__":
    check_downloads()
    for name, size in dataset_sizes().items():
        print(f"{name}: {size} bytes")
