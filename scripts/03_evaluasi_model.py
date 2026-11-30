#!/usr/bin/env python3
"""03_evaluasi_model.py

Mengevaluasi model hasil pelatihan terhadap dataset pengujian.
Menghitung Confusion Matrix, Akurasi, Presisi, Recall, dan F1-Score.
Menyimpan ringkasan angka ke output/laporan_evaluasi.json dan CSV
sesuai kebutuhan tabel pada laporan tugas akhir.
"""

import argparse
import sys
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import timm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import image_transform, classification_metrics, evaluation_dataset, read_checkpoint

DIR_DATA = ROOT / "data"
DIR_OUTPUT = ROOT / "output"

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")



def main():
    parser = argparse.ArgumentParser(description="03: Evaluasi Model")
    parser.add_argument("--model", type=Path, default=DIR_OUTPUT / "best_model.pt", help="Path checkpoint .pt")
    args = parser.parse_args()

    print("=" * 65)
    print("TAHAP 3: EVALUASI KUANTITATIF & TEMUAN METRIK")
    print(f"Perangkat Komputasi : {DEVICE}")
    print("=" * 65)

    model_path = args.model
    if not model_path.is_file():
        raise SystemExit(f"Checkpoint tidak ditemukan: {model_path}")
    metadata = read_checkpoint(model_path)
    classes = metadata["classes"]

    print(f"Memuat model dari : {model_path.name}")
    print(f"Kategori Kelas     : {classes}")

    eval_tf = image_transform()

    try:
        dataset = evaluation_dataset(DIR_DATA, metadata, eval_tf)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = timm.create_model(metadata["arch"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(metadata["state_dict"])
    model.to(DEVICE).eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    total = len(y_true)

    # Confusion matrix manual
    num_c = len(classes)
    cm = np.zeros((num_c, num_c), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    accuracy = float(np.mean(y_true == y_pred))

    print("\n--- HASIL EVALUASI METRIK ---")
    print(f"Total Sampel Diuji : {total}")
    print(f"Akurasi Keseluruhan : {accuracy * 100:.2f}%\n")

    print("Confusion Matrix:")
    print("Aktual \\ Pred\t" + "\t".join([f"[{c}]" for c in classes]))
    for i, row in enumerate(cm):
        print(f"[{classes[i]}]\t\t" + "\t".join(str(val) for val in row))

    # Simpan hasil berangka dalam format JSON dan CSV (sesuai template dosen)
    metrics = classification_metrics(cm, classes)
    laporan = {
        "split": metadata.get("test_source", "image_labeled"),
        "decision_rule": "argmax",
        "metrics_per_class": metrics,
        "model_file": str(model_path.name),
        "total_sampel": total,
        "akurasi_persen": round(accuracy * 100, 2),
        "classes": classes,
        "confusion_matrix": cm.tolist()
    }

    json_out = DIR_OUTPUT / "laporan_evaluasi.json"
    with open(json_out, "w") as f:
        json.dump(laporan, f, indent=2)

    csv_out = DIR_OUTPUT / "laporan_evaluasi.csv"
    with open(csv_out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter / Metrik", "Nilai"])
        writer.writerow(["Model Checkpoint", model_path.name])
        writer.writerow(["Total Sampel Uji", total])
        writer.writerow(["Akurasi (%)", f"{accuracy * 100:.2f}"])
        for name, values in metrics.items():
            for metric, value in values.items():
                writer.writerow([f"{metric} {name} (%)", f"{value * 100:.2f}"])

    print(f"\n- Berkas angka laporan tersimpan di:")
    print(f"  -> {json_out}")
    print(f"  -> {csv_out}")
    print("=" * 65)


if __name__ == "__main__":
    main()
