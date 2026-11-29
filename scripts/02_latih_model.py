#!/usr/bin/env python3
"""02_latih_model.py

Melatih model ConvNeXt-Base (atau ResNet) menggunakan dataset
yang ada di data/image_labeled/.
Menerapkan Image Processing & Augmentasi standar industri.
Hasil model disimpan ke output/<nama>.pt.
"""

import argparse
import sys
import json
import time
import re
from uuid import uuid4
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import image_transform, DEFAULT_ARCH, ImageDataset, labeled_classes, save_checkpoint, split_dataset

DIR_DATA = ROOT / "data/image_labeled"
DIR_OUTPUT = ROOT / "output"
DIR_VIS = DIR_OUTPUT / "visualisasi"

DIR_OUTPUT.mkdir(parents=True, exist_ok=True)
DIR_VIS.mkdir(parents=True, exist_ok=True)

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")



def main():
    parser = argparse.ArgumentParser(description="02: Pelatihan Model Klasifikasi Citra")
    parser.add_argument("--epochs", type=int, default=3, help="Jumlah putaran epoch (default: 3)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--arch", type=str, default=DEFAULT_ARCH, help="Arsitektur model timm")
    parser.add_argument("--model-name", help="Nama checkpoint tanpa ekstensi .pt")
    args = parser.parse_args()
    name = args.model_name if args.model_name is not None else f"model-{uuid4().hex[:10]}"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        parser.error("--model-name harus 1–64 karakter: huruf, angka, tanda hubung, atau garis bawah")
    save_path = DIR_OUTPUT / f"{name}.pt"
    if save_path.exists() or save_path.is_symlink():
        parser.error(f"Nama model sudah dipakai: {save_path.name}")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs dan --batch-size harus positif")

    print("=" * 65)
    print("TAHAP 2: PELATIHAN MODEL & FINE-TUNING")
    print(f"Perangkat Komputasi : {DEVICE}")
    print(f"Arsitektur Model    : {args.arch}")
    print(f"Jumlah Epoch        : {args.epochs}")
    print("=" * 65)

    classes = labeled_classes(DIR_DATA)
    try:
        train_samples, test_samples = split_dataset(DIR_DATA, classes)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Kelas terdeteksi ({len(classes)}): {classes}")

    # Pipeline Image Processing & Augmentation
    train_tf = image_transform(training=True)

    dataset = ImageDataset(DIR_DATA, train_samples, train_tf)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Total dataset: {len(dataset)} citra | Batch size: {args.batch_size}\n")

    # Inisialisasi Model
    try:
        # Otomatis mengunduh bobot resmi ImageNet-22k/1k jika belum ada di cache
        model = timm.create_model(args.arch, pretrained=True, num_classes=len(classes))
    except Exception:
        model = timm.create_model(args.arch, pretrained=False, num_classes=len(classes))
    
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start_time = time.time()
    loss_history = []

    print("Mulai proses pelatihan:")
    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)

        avg_loss = running_loss / len(dataset)
        loss_history.append({"epoch": ep, "loss": round(avg_loss, 4)})
        print(f"  -> Epoch [{ep}/{args.epochs}] | Cross-Entropy Loss: {avg_loss:.4f}")

    total_time = time.time() - start_time
    try:
        save_checkpoint(save_path, model, args.arch, classes, test_samples, overwrite=False)
    except FileExistsError as exc:
        raise SystemExit(f"Nama model sudah dipakai: {save_path.name}") from exc

    with open(DIR_OUTPUT / "loss_history.json", "w") as f:
        json.dump(loss_history, f, indent=2)

    print("\n" + "=" * 65)
    print(f"[INFO] Pelatihan Selesai dalam {total_time:.1f} detik!")
    print(f"Bobot model disimpan di: {save_path.resolve()} ({save_path.stat().st_size / (1024*1024):.1f} MB)")
    print("=" * 65)


if __name__ == "__main__":
    main()
