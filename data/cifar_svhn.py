"""Raw dataset loaders for the CIFAR-10 failure/OOD benchmark.

Every loader returns uint8 images in HWC layout (N, 32, 32, 3), C-contiguous,
plus integer labels. Only training splits are exposed with labels: the test
splits (CIFAR-10 / CIFAR-100 / SVHN test) are the hidden test's inputs, whose
labels and dataset membership are rebuilt inside eval/test/ only. Methods get
the test images through data.pools.load_pool('test'). Nothing here depends on
method/.
"""

import os
import pickle
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data" / "downloads"))
SPLITS_DIR = REPO_ROOT / "data" / "splits"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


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
    return np.ascontiguousarray(images.astype(np.uint8))


_TEST_OWNED = (
    "test splits are scored by the hidden test, which owns their labels and dataset membership; "
    "use data.pools.load_pool('test') for the test images (in pool order, without labels)"
)


def load_cifar10(train: bool = True) -> ImageSplit:
    """CIFAR-10 training set (50000 images; see cifar10_train_val_split for the benchmark split)."""
    if not train:
        raise ValueError(f"CIFAR-10 {_TEST_OWNED}")
    root = _ensure_extracted(DATA_ROOT / "cifar-10-python.tar.gz", "cifar-10-batches-py")
    arrays, labels = [], []
    for idx in range(1, 6):
        batch = _unpickle(root / f"data_batch_{idx}")
        arrays.append(batch["data"])
        labels.extend(batch["labels"])
    return ImageSplit(_reshape_cifar(np.concatenate(arrays)), np.asarray(labels, dtype=np.int64))


def load_cifar100(train: bool = True) -> ImageSplit:
    """CIFAR-100 training set (used only as near-OOD rows of the public train pool)."""
    if not train:
        raise ValueError(f"CIFAR-100 {_TEST_OWNED}")
    root = _ensure_extracted(DATA_ROOT / "cifar-100-python.tar.gz", "cifar-100-python")
    batch = _unpickle(root / "train")
    return ImageSplit(_reshape_cifar(batch["data"]), np.asarray(batch["fine_labels"], dtype=np.int64))


def load_svhn(split: str = "train") -> ImageSplit:
    """SVHN training set (used only as mid-OOD rows of the public train pool)."""
    if split != "train":
        raise ValueError(f"SVHN {_TEST_OWNED}")
    from scipy.io import loadmat

    data = loadmat(DATA_ROOT / "svhn-train_32x32.mat")
    images = np.ascontiguousarray(data["X"].transpose(3, 0, 1, 2).astype(np.uint8))
    labels = data["y"].reshape(-1).astype(np.int64)
    labels[labels == 10] = 0
    return ImageSplit(images, labels)


def _test_images_unlabelled():
    """Images of the three test splits, concatenated (no labels, no split boundaries).

    Only data.pools uses this, and only to build the test pool, which it
    reorders by image digest before anything leaves data/.
    """
    from scipy.io import loadmat

    c10 = _unpickle(_ensure_extracted(DATA_ROOT / "cifar-10-python.tar.gz", "cifar-10-batches-py") / "test_batch")["data"]
    c100 = _unpickle(_ensure_extracted(DATA_ROOT / "cifar-100-python.tar.gz", "cifar-100-python") / "test")["data"]
    svhn = loadmat(DATA_ROOT / "svhn-test_32x32.mat")["X"].transpose(3, 0, 1, 2).astype(np.uint8)
    return np.ascontiguousarray(np.concatenate([_reshape_cifar(c10), _reshape_cifar(c100), svhn]))


def cifar10_val_indices() -> np.ndarray:
    """Benchmark-owned validation split of the CIFAR-10 training set (5000 images).

    Methods must not train on these images (they may tune on them). The public
    train-side evaluation uses them as its in-distribution set.
    """
    path = SPLITS_DIR / "cifar10_val_indices.txt"
    values = [int(line) for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return np.asarray(values, dtype=np.int64)


def cifar10_train_val_split():
    """Return (train_indices, val_indices) into load_cifar10(train=True)."""
    val = cifar10_val_indices()
    mask = np.ones(50000, dtype=bool)
    mask[val] = False
    return np.flatnonzero(mask), val


def check_downloads() -> None:
    required = [
        DATA_ROOT / "cifar-10-python.tar.gz",
        DATA_ROOT / "cifar-100-python.tar.gz",
        DATA_ROOT / "svhn-test_32x32.mat",
        DATA_ROOT / "svhn-train_32x32.mat",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(f"Missing downloaded data files:\n{joined}\nRun scripts/download.sh first.")


if __name__ == "__main__":
    check_downloads()
    for name in ["cifar-10-python.tar.gz", "cifar-100-python.tar.gz", "svhn-test_32x32.mat", "svhn-train_32x32.mat"]:
        print(f"{name}: {os.path.getsize(DATA_ROOT / name)} bytes")
