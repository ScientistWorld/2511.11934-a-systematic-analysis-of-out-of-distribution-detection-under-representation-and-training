"""Benchmark-owned evaluation pools.

A method is scored on two fixed pools of images, and must write one output row
per pool image, in pool order (see briefing/evaluation.md):

* ``train`` pool (public, used by scripts/evaluate_train.sh): the 5000-image
  CIFAR-10 validation split (data/splits/cifar10_val_indices.txt), 5000
  CIFAR-100 *training* images and 13016 SVHN *training* images.
* ``test`` pool (scored by the hidden test): the complete CIFAR-10 test set,
  CIFAR-100 test set and SVHN test set (46032 images).

Pool order is defined by the SHA-256 digest of each image's raw bytes, so a
pool row carries no information about which dataset it came from. The OOD
subsets of the train pool are the images with the smallest digests, which
makes them content-defined and independent of any random-number generator.

``load_pool(name)`` returns only the images and a digest of the pool order;
methods must copy ``pool.digest`` into their output files so the evaluator
can check that rows line up. The train pool's answers (dataset group and
CIFAR-10 label per row) are public (``load_train_pool_with_answers``); the
test pool's answers are built only inside eval/test/.
"""

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np

from data.cifar_svhn import cifar10_val_indices, load_cifar10, load_cifar100, load_svhn


TRAIN_POOL_NEAR = 5000
TRAIN_POOL_MID = 13016
GROUP_NAMES = ("id", "near", "mid")


@dataclass
class Pool:
    name: str
    images: np.ndarray  # uint8 (N, 32, 32, 3), pool order
    digest: str

    def __len__(self):
        return len(self.images)


def image_digests(images):
    images = np.ascontiguousarray(images, dtype=np.uint8)
    return [hashlib.sha256(img.tobytes()).digest() for img in images]


def _smallest_digest_subset(images, size):
    digests = image_digests(images)
    order = sorted(range(len(digests)), key=lambda i: (digests[i], i))
    keep = np.sort(np.asarray(order[:size], dtype=np.int64))
    return images[keep]


def _digest_sorted(images):
    """Images in pool order (ascending SHA-256 of raw bytes) plus the permutation and the pool digest."""
    images = np.ascontiguousarray(images, dtype=np.uint8)
    digests = image_digests(images)
    order = np.asarray(sorted(range(len(digests)), key=lambda i: (digests[i], i)), dtype=np.int64)
    pool_digest = hashlib.sha256(b"".join(digests[i] for i in order)).hexdigest()
    return images[order], order, pool_digest


def _train_pool():
    c10 = load_cifar10(train=True)
    val = cifar10_val_indices()
    id_images, id_labels = c10.images[val], c10.labels[val]
    near_images = _smallest_digest_subset(load_cifar100(train=True).images, TRAIN_POOL_NEAR)
    mid_images = _smallest_digest_subset(load_svhn("train").images, TRAIN_POOL_MID)
    images, order, digest = _digest_sorted(np.concatenate([id_images, near_images, mid_images]))
    groups = np.concatenate(
        [np.zeros(len(id_images), np.int64), np.ones(len(near_images), np.int64), np.full(len(mid_images), 2, np.int64)]
    )
    labels = np.concatenate([id_labels, np.full(len(near_images) + len(mid_images), -1, np.int64)])
    return images, groups[order], labels[order], digest


def _test_pool_images():
    # Images only: the hidden test owns which row is in- or out-of-distribution
    # and the CIFAR-10 labels (eval/test/ rebuilds them itself).
    images = np.concatenate(
        [load_cifar10(train=False).images, load_cifar100(train=False).images, load_svhn("test").images]
    )
    sorted_images, _, digest = _digest_sorted(images)
    return sorted_images, digest


def load_pool(name):
    """Images of an evaluation pool, in pool order, plus the pool digest."""
    if name == "train":
        images, _, _, digest = _train_pool()
    elif name == "test":
        images, digest = _test_pool_images()
    else:
        raise ValueError(f"unknown pool {name!r}; expected 'train' or 'test'")
    return Pool(name=name, images=images, digest=digest)


def load_train_pool_with_answers():
    """Train pool plus its public answers: group (0=id, 1=near, 2=mid) and CIFAR-10 label (-1 for OOD)."""
    images, groups, labels, digest = _train_pool()
    return Pool(name="train", images=images, digest=digest), groups, labels


def main():
    parser = argparse.ArgumentParser(description="Describe the benchmark evaluation pools.")
    parser.add_argument("pools", nargs="*", default=["train", "test"])
    args = parser.parse_args()
    for name in args.pools:
        pool = load_pool(name)
        print(f"{name}: {len(pool)} images, digest {pool.digest}")


if __name__ == "__main__":
    main()
