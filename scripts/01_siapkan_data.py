#!/usr/bin/env python3
"""Validasi dataset berlabel dan, bila diminta, impor citra demo."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import image_digest, image_files, labeled_classes, prepare_splits, split_dataset

DIR_DATA = ROOT / "data"
DIR_RAW = DIR_DATA / "raw"
DIR_LABELED = DIR_DATA / "image_labeled"


def main():
    parser = argparse.ArgumentParser(description="01: Siapkan & Validasi Dataset")
    parser.add_argument("--demo-sample", type=Path, metavar="FOLDER",
                        help="Impor hingga 20 citra per kelas dari folder demo jika dataset kosong")
    args = parser.parse_args()

    print("=" * 60)
    print("TAHAP 1: VALIDASI & PREPARASI DATASET")
    print(f"Direktori Proyek: {ROOT}")
    print("=" * 60)

    DIR_RAW.mkdir(parents=True, exist_ok=True)
    DIR_LABELED.mkdir(parents=True, exist_ok=True)

    classes = labeled_classes(DIR_LABELED)
    if args.demo_sample is not None:
        if any(image_files(DIR_LABELED / name) for name in classes):
            parser.error("Impor demo hanya dapat digunakan saat dataset berlabel kosong.")
        source = args.demo_sample
        if not source.is_dir():
            parser.error(f"Folder demo tidak ditemukan: {source}")
        demo_classes = labeled_classes(source)
        try:
            split_dataset(source, demo_classes, validation=True)
            samples = {name: image_files(source / name)[:20] for name in demo_classes}
            for name, paths in samples.items():
                # Pertahankan struktur subfolder agar nama berkas yang sama tetap terpisah.
                for path in paths:
                    target = DIR_LABELED / path.relative_to(source)
                    if target.exists() or target.is_symlink():
                        raise ValueError(f"Tujuan sudah ada: {target}")
                if len({image_digest(path) for path in paths}) < 3:
                    raise ValueError(f"20 citra awal kelas {name} harus memuat minimal tiga citra berbeda.")
        except ValueError as exc:
            parser.error(str(exc))
        for paths in samples.values():
            for path in paths:
                target = DIR_LABELED / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                with path.open("rb") as original, target.open("xb") as destination:
                    shutil.copyfileobj(original, destination)
        classes = labeled_classes(DIR_LABELED)

    print("\nRingkasan Dataset Berlabel (data/image_labeled/):")
    counts = {name: len(image_files(DIR_LABELED / name)) for name in classes}
    for name, count in counts.items():
        print(f" - Kelas '{name}': {count} citra")
    print(f"\nTotal Citra Berlabel: {sum(counts.values())}")
    try:
        _, train, validation, test, test_source = prepare_splits(DIR_DATA)
    except ValueError as exc:
        raise SystemExit(f"[PERINGATAN] {exc}") from exc
    print(f"[INFO] Dataset siap: {len(train)} citra latih, {len(validation)} validasi, dan {len(test)} uji dari data/{test_source}.")


if __name__ == "__main__":
    main()
