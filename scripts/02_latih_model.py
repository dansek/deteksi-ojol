#!/usr/bin/env python3
"""02_latih_model.py

Melatih model ConvNeXt-Base (atau ResNet) menggunakan dataset
yang ada di data/image_labeled/.
Menerapkan Image Processing & Augmentasi dari pipeline.py.
Hasil model disimpan ke output/<nama>.pt.
"""

import argparse
import sys
import json
import math
import time
import re
from uuid import uuid4
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import DEFAULT_ARCH, prepare_splits, save_checkpoint, train_classifier

DIR_DATA = ROOT / "data/image_labeled"
DIR_OUTPUT = ROOT / "output"
DIR_VIS = DIR_OUTPUT / "visualisasi"

DIR_OUTPUT.mkdir(parents=True, exist_ok=True)
DIR_VIS.mkdir(parents=True, exist_ok=True)

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")



def main():
    parser = argparse.ArgumentParser(description="02: Pelatihan Model Klasifikasi Citra")
    parser.add_argument("--epochs", type=int, default=5, help="Jumlah putaran epoch (default: 5)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--arch", type=str, default=DEFAULT_ARCH, help="Arsitektur model timm")
    parser.add_argument("--model-name", help="Nama checkpoint tanpa ekstensi .pt")
    args = parser.parse_args()
    name = args.model_name if args.model_name is not None else f"model-{uuid4().hex[:10]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        parser.error("--model-name harus 1–64 karakter, diawali huruf atau angka, lalu huruf, angka, tanda hubung, atau garis bawah")
    save_path = DIR_OUTPUT / f"{name}.pt"
    if save_path.exists() or save_path.is_symlink():
        parser.error(f"Nama model sudah dipakai: {save_path.name}")
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--epochs, --batch-size, dan --lr harus positif")

    print("=" * 65)
    print("TAHAP 2: PELATIHAN MODEL & FINE-TUNING")
    print(f"Perangkat Komputasi : {DEVICE}")
    print(f"Arsitektur Model    : {args.arch}")
    print(f"Jumlah Epoch        : {args.epochs}")
    print("=" * 65)

    start_time = time.time()
    loss_history = []

    def report_epoch(item):
        loss_history.append(item)
        print(f"Epoch {item['epoch']}/{args.epochs} | Loss {item['loss']:.4f}"
              f" | Akurasi validasi {item['validation_accuracy']:.2%}"
              f" | Akurasi seimbang {item['validation_balanced_accuracy']:.2%}")

    try:
        classes, train, validation, test, test_source = prepare_splits(DIR_DATA.parent)
        print(f"{len(train)} citra latih, {len(validation)} validasi, {len(test)} uji dari data/{test_source}")
        model, training = train_classifier(
            DIR_DATA, classes, train, validation, args.arch, DEVICE,
            args.epochs, args.batch_size, args.lr, report_epoch,
        )
        save_checkpoint(save_path, model, args.arch, classes, test,
                        overwrite=False, training=training, test_source=test_source)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    except FileExistsError as exc:
        raise SystemExit(f"Nama model sudah dipakai: {save_path.name}") from exc

    with open(DIR_OUTPUT / "loss_history.json", "w") as f:
        json.dump(loss_history, f, indent=2)

    total_time = time.time() - start_time
    if training.get("warning"):
        print(f"[PERINGATAN] {training['warning']}")
    print(f"Epoch terbaik: {training['best_epoch']}")
    print("\n" + "=" * 65)
    print(f"[INFO] Pelatihan Selesai dalam {total_time:.1f} detik!")
    print(f"Bobot model disimpan di: {save_path.resolve()} ({save_path.stat().st_size / (1024*1024):.1f} MB)")
    print("=" * 65)


if __name__ == "__main__":
    main()
