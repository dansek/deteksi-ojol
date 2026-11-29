"""Dataset splits and checkpoint metadata shared by the CLI and Web Studio."""

import hashlib
import io
import json
import math
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
DEFAULT_ARCH = "convnext_base.fb_in22k_ft_in1k_384"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

IMAGE_SIZE = (384, 384)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_processing_steps(training=False):
    variation = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
    ]) if training else transforms.Compose([])
    return (
        transforms.Resize(IMAGE_SIZE),
        variation,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    )


def image_transform(training=False):
    return transforms.Compose(image_processing_steps(training))


def labeled_classes(root):
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def image_files(folder):
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
    )


def image_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_dataset(root, classes):
    """Hold out about 20% per class with a fixed seed and keep exact duplicates together."""
    if len(classes) < 2:
        raise ValueError("Dibutuhkan minimal dua kelas berlabel.")
    train, test = [], []
    labels_by_digest = {}
    rng = random.Random(42)
    for label, name in enumerate(classes):
        groups = defaultdict(list)
        for path in image_files(root / name):
            digest = image_digest(path)
            if labels_by_digest.setdefault(digest, label) != label:
                raise ValueError(f"Citra identik memiliki label berbeda: {path.name}")
            groups[digest].append(path.relative_to(root).as_posix())
        if len(groups) < 2:
            raise ValueError(f"Kelas {name} membutuhkan minimal dua citra berbeda.")
        digests = sorted(groups)
        rng.shuffle(digests)
        count = min(len(digests) - 1, math.ceil(len(digests) * 0.2))
        for i, digest in enumerate(digests):
            destination = test if i < count else train
            destination.extend((path, label, digest) for path in groups[digest])
    return train, test


class ImageDataset(Dataset):
    def __init__(self, root, samples, transform):
        self.root = root
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative_path, label, digest = self.samples[index]
        path = self.root / relative_path
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Citra berubah setelah split dibuat: {relative_path}")
        with Image.open(io.BytesIO(content)) as image:
            return self.transform(image.convert("RGB")), label


def evaluation_dataset(root, metadata, transform):
    samples = metadata.get("test_samples")
    if not samples:
        raise ValueError("Checkpoint lama tidak memiliki split uji. Latih ulang model sebelum evaluasi.")
    for relative_path, _, digest in samples:
        path = root / relative_path
        if not path.is_file() or image_digest(path) != digest:
            raise ValueError(f"Citra uji hilang atau berubah: {relative_path}. Latih ulang model.")
    return ImageDataset(root, samples, transform)


def save_checkpoint(path, model, arch, classes, test_samples, *, overwrite=True):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open("wb") as file:
            torch.save({
                "state_dict": model.state_dict(),
                "arch": arch,
                "classes": classes,
                "test_samples": test_samples,
            }, file)
        if overwrite:
            temp_path.replace(path)
        else:
            path.hardlink_to(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        return checkpoint
    classes = json.loads((path.parent / "classes.json").read_text())
    return {"state_dict": checkpoint, "arch": DEFAULT_ARCH, "classes": classes}


def classification_metrics(matrix, classes):
    metrics = {}
    for index, name in enumerate(classes):
        true_positives = int(matrix[index, index])
        predicted = int(matrix[:, index].sum())
        actual = int(matrix[index, :].sum())
        metrics[name] = {
            "precision": true_positives / predicted if predicted else 0.0,
            "recall": true_positives / actual if actual else 0.0,
            "f1": 2 * true_positives / (predicted + actual) if predicted + actual else 0.0,
        }
    return metrics
