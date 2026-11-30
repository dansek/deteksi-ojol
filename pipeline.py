"""Dataset splits and checkpoint metadata shared by the CLI and Web Studio."""

import hashlib
import io
import json
import math
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
DEFAULT_ARCH = "convnext_base.fb_in22k_ft_in1k_384"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TEST_SOURCES = {"image_labeled", "image_test"}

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


def split_dataset(root, classes, *, validation=False):
    """Hold out about 20% per class with a fixed seed and keep exact duplicates together."""
    if len(classes) < 2:
        raise ValueError("Dibutuhkan minimal dua kelas berlabel.")
    train, val, test = [], [], []
    minimum = 3 if validation else 2
    labels_by_digest = {}
    rng = random.Random(42)
    for label, name in enumerate(classes):
        groups = defaultdict(list)
        for path in image_files(root / name):
            digest = image_digest(path)
            if labels_by_digest.setdefault(digest, label) != label:
                raise ValueError(f"Citra identik memiliki label berbeda: {path.name}")
            groups[digest].append(path.relative_to(root).as_posix())
        if len(groups) < minimum:
            raise ValueError(f"Kelas {name} membutuhkan minimal {minimum} citra berbeda.")
        digests = sorted(groups)
        rng.shuffle(digests)
        count = min(len(digests) - minimum + 1, math.ceil(len(digests) * 0.2))
        val_end = count + min(len(digests) - count - 1, math.ceil(len(digests) * 0.1)) if validation else count
        for i, digest in enumerate(digests):
            if i < count:
                destination = test
            elif i < val_end:
                destination = val
            else:
                destination = train
            destination.extend((path, label, digest) for path in groups[digest])
    return (train, val, test) if validation else (train, test)


def prepare_splits(data_dir):
    """Return classes, train/validation/test samples, and the test folder name.

    Images in data/image_test are reserved for testing. Without them, the test
    split comes from data/image_labeled.
    """
    labeled, reserved = data_dir / "image_labeled", data_dir / "image_test"
    classes = labeled_classes(labeled)
    if not (reserved.is_dir() and image_files(reserved)):
        return classes, *split_dataset(labeled, classes, validation=True), "image_labeled"

    if labeled_classes(reserved) != classes:
        raise ValueError("Nama kelas di data/image_test harus sama dengan data/image_labeled.")
    test, labels_by_digest = [], {}
    for label, name in enumerate(classes):
        paths = image_files(reserved / name)
        if not paths:
            raise ValueError(f"Kelas {name} di data/image_test belum memiliki citra.")
        for path in paths:
            digest = image_digest(path)
            if labels_by_digest.setdefault(digest, label) != label:
                raise ValueError(f"Citra uji identik memiliki label berbeda: {path.name}")
            test.append((path.relative_to(reserved).as_posix(), label, digest))
    if len(test) != len(image_files(reserved)):
        raise ValueError("Semua citra di data/image_test harus berada di dalam folder kelas.")

    train, validation = split_dataset(labeled, classes)
    for path, _, digest in train + validation:
        if digest in labels_by_digest:
            raise ValueError(f"Citra latih juga ada di data/image_test: {path}")
    return classes, train, validation, test, "image_test"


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


def train_classifier(root, classes, train_samples, val_samples, arch, device,
                     epochs, batch_size, lr, on_epoch, on_start=None):
    train_data = ImageDataset(root, train_samples, image_transform(training=True))
    val_data = ImageDataset(root, val_samples, image_transform())
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)

    torch.manual_seed(42)
    try:
        model = timm.create_model(arch, pretrained=True, num_classes=len(classes))
    except Exception as exc:
        raise RuntimeError(f"Gagal memuat bobot pralatih {arch}: {exc}") from exc
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_key = None
    best_weights = None
    best_epoch = None
    warning = None

    if on_start:
        on_start()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)
        scheduler.step()

        model.eval()
        correct = [0] * len(classes)
        totals = [0] * len(classes)
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss += criterion(logits, labels).item() * len(labels)
                for label, prediction in zip(labels.tolist(), logits.argmax(1).tolist()):
                    totals[label] += 1
                    correct[label] += prediction == label
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            if best_weights is None:
                raise RuntimeError(f"Loss tidak valid pada epoch {epoch}.")
            warning = (f"Pelatihan dihentikan karena loss tidak valid pada epoch {epoch}."
                       f" Bobot terbaik dari epoch {best_epoch} dipakai.")
            break
        accuracy = sum(correct) / len(val_data)
        # Rata-rata recall per kelas, agar kelas mayoritas tidak mendominasi pemilihan epoch.
        balanced_accuracy = sum(c / n for c, n in zip(correct, totals)) / len(classes)
        key = (balanced_accuracy, -val_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_accuracy = accuracy
            best_weights = {
                name: tensor.detach().to(device="cpu", copy=True)
                for name, tensor in model.state_dict().items()
            }
        on_epoch({
            "epoch": epoch,
            "loss": round(train_loss / len(train_data), 4),
            "validation_accuracy": round(accuracy, 4),
            "validation_balanced_accuracy": round(balanced_accuracy, 4),
            "best_epoch": best_epoch,
        })

    model.load_state_dict(best_weights)
    training = {"pretrained": True, "best_epoch": best_epoch,
                "validation_accuracy": best_accuracy,
                "validation_balanced_accuracy": best_key[0]}
    if warning:
        training["warning"] = warning
    return model, training


def evaluation_dataset(data_dir, metadata, transform):
    source = metadata.get("test_source", "image_labeled")
    if source not in TEST_SOURCES:
        raise ValueError("Sumber data uji pada checkpoint tidak dikenal.")
    root = data_dir / source
    samples = metadata.get("test_samples")
    if not samples:
        raise ValueError("Checkpoint lama tidak memiliki split uji. Latih ulang model sebelum evaluasi.")
    for relative_path, _, digest in samples:
        path = root / relative_path
        if not path.is_file() or image_digest(path) != digest:
            raise ValueError(f"Citra uji hilang atau berubah: {relative_path}. Latih ulang model.")
    return ImageDataset(root, samples, transform)


def save_checkpoint(path, model, arch, classes, test_samples, *, overwrite=True, training=None,
                    test_source="image_labeled"):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open("wb") as file:
            torch.save({
                "state_dict": model.state_dict(),
                "arch": arch,
                "classes": classes,
                "test_samples": test_samples,
                "test_source": test_source,
                **({"training": training} if training is not None else {}),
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
