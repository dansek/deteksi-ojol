#!/usr/bin/env python3
"""Server Web Studio Image Analytics All-in-One (deteksi-ojol).

Menyediakan API & Antarmuka Web untuk 5 Tahapan End-to-End:
1. Dataset & Pelabelan (Labeler citra mentah dari data/raw ke data/image_labeled/<kelas>)
2. Image Processing & Parameter Augmentasi
3. Pembuatan Model & Live Training (ConvNeXt-Base atau ResNet-18)
4. Evaluasi Metrik & Confusion Matrix
5. Live Testing / Inferensi Citra Baru + Heatmap Grad-CAM
"""

import argparse
import os
import signal
import sys
import base64
import io
import json
import math
import mimetypes
import re
import shutil
import threading
import time
from contextlib import nullcontext
from uuid import uuid4
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

try:
    import fcntl
except ImportError:
    fcntl = None

import numpy as np
from PIL import Image
from matplotlib import colormaps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm

# Path root deteksi-ojol
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import (
    DEFAULT_ARCH,
    IMAGE_SIZE,
    SUPPORTED_EXTS,
    classification_metrics,
    evaluation_dataset,
    image_processing_steps,
    image_transform,
    labeled_classes,
    read_checkpoint,
    prepare_splits,
    save_checkpoint,
    train_classifier,
)

DIR_DATA = ROOT / "data"
DIR_RAW = DIR_DATA / "raw"
DIR_LABELED = DIR_DATA / "image_labeled"
DIR_SKIPPED = DIR_DATA / "lewati"
DIR_OUTPUT = ROOT / "output"
DIR_VIS = DIR_OUTPUT / "visualisasi"

DIR_RAW.mkdir(parents=True, exist_ok=True)
DIR_LABELED.mkdir(parents=True, exist_ok=True)
DIR_OUTPUT.mkdir(parents=True, exist_ok=True)
DIR_VIS.mkdir(parents=True, exist_ok=True)

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# Global State Training
TRAIN_STATE = {
    "status": "idle",
    "phase": None,
    "split_counts": None,
    "epoch": 0,
    "total_epochs": 0,
    "current_loss": 0.0,
    "logs": [],
    "error_message": "",
    "warning": "",
}

TRAIN_ARCHITECTURES = {DEFAULT_ARCH, "resnet18"}
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

ACTIVE_MODEL = None
ACTIVE_MODEL_VERSION = None
ACTIVE_METADATA = None
TRAIN_LOCK = threading.Lock()
LABEL_LOCK = threading.Lock()
FORWARD_LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()


def get_labeled_classes():
    if not DIR_LABELED.exists():
        return []
    return labeled_classes(DIR_LABELED)


def raw_image(path):
    candidate = Path(path).resolve()
    if (not candidate.is_relative_to(DIR_RAW.resolve())
            or candidate.suffix.lower() not in SUPPORTED_EXTS
            or not candidate.is_file()):
        raise ValueError("Citra tidak ditemukan di data/raw/.")
    return candidate


def class_folder(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Nama kelas hanya boleh berisi huruf, angka, garis bawah, dan tanda hubung.")
    folder = DIR_LABELED / name
    if folder.is_symlink():
        raise ValueError("Folder kelas tidak boleh berupa tautan simbolis.")
    return folder


def move_raw_image(file, folder):
    with LABEL_LOCK:
        source = raw_image(file)
        folder.mkdir(exist_ok=True)
        target = folder / source.name
        counter = 1
        while target.exists() or target.is_symlink():
            target = folder / f"{source.stem}_{counter}{source.suffix}"
            counter += 1
        shutil.move(str(source), str(target))


def get_raw_files():
    return [
        str(path)
        for path in sorted(DIR_RAW.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
        and path.resolve().is_relative_to(DIR_RAW.resolve())
    ]


def processing_images():
    root = DIR_LABELED.resolve()
    return [
        path.relative_to(DIR_LABELED).as_posix()
        for name in get_labeled_classes()
        for path in sorted((DIR_LABELED / name).rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
        and path.resolve().is_relative_to(root)
    ]


def processing_preview(relative_path, training):
    root = DIR_LABELED.resolve()
    path = (root / relative_path).resolve()
    if (not path.is_relative_to(root)
            or len(path.relative_to(root).parts) < 2
            or path.suffix.lower() not in SUPPORTED_EXTS
            or not path.is_file()):
        raise FileNotFoundError("Citra berlabel tidak ditemukan.")

    with Image.open(path) as source:
        original = source.convert("RGB")
    resize, variation, to_tensor, normalize = image_processing_steps(training)
    resized = resize(original)
    varied = variation(resized)
    pixels = to_tensor(varied)
    normalized = normalize(pixels)
    width, height = original.size
    original.thumbnail((768, 768), Image.Resampling.LANCZOS)

    images = {}
    for name, image in [("original", original), ("resized", resized), ("varied", varied)]:
        if name == "varied" and not training:
            continue
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        images[name] = base64.b64encode(buffer.getvalue()).decode("ascii")

    return {
        "images": images,
        "original_size": [width, height],
        "resized_size": list(resized.size),
        "color_before": pixels.mean(dim=(1, 2)).tolist(),
        "color_after": normalized.mean(dim=(1, 2)).tolist(),
    }


def saved_models():
    names = [
        path.stem for path in DIR_OUTPUT.glob("*.pt")
        if MODEL_NAME.fullmatch(path.stem) and path.is_file() and not path.is_symlink()
    ]
    return sorted(names, key=lambda name: (name != "best_model", name.lower()))


def load_inference_model(name=None):
    global ACTIVE_MODEL, ACTIVE_MODEL_VERSION, ACTIVE_METADATA
    with MODEL_LOCK:
        names = saved_models()
        if name is None and not names:
            return None, None
        selected = names[0] if name is None else name
        if selected not in names:
            raise FileNotFoundError("Model pilihan tidak ditemukan.")
        path = DIR_OUTPUT / f"{selected}.pt"

        stat = path.stat()
        version = (path, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if ACTIVE_MODEL is not None and ACTIVE_MODEL_VERSION == version:
            return ACTIVE_MODEL, ACTIVE_METADATA

        metadata = read_checkpoint(path)
        model = timm.create_model(metadata["arch"], pretrained=False, num_classes=len(metadata["classes"]))
        model.load_state_dict(metadata.pop("state_dict"))
        model.to(DEVICE).eval()
        ACTIVE_MODEL = model
        ACTIVE_METADATA = metadata
        ACTIVE_MODEL_VERSION = version
        print(f"[INFO] Model inferensi berhasil dimuat dari: {path} (Device: {DEVICE})")
        return model, metadata


def run_training_thread(epochs, batch_size, lr, model_arch, model_path):
    try:
        TRAIN_STATE["epoch"] = 0
        TRAIN_STATE["total_epochs"] = epochs
        TRAIN_STATE["logs"] = []
        TRAIN_STATE["error_message"] = ""

        classes, train, validation, test, test_source = prepare_splits(DIR_DATA)
        TRAIN_STATE.update(phase="prepare", split_counts={
            "train": len(train), "validation": len(validation), "test": len(test),
            "test_source": test_source,
        })

        def report_start():
            TRAIN_STATE["phase"] = "train"

        def report_epoch(item):
            TRAIN_STATE.update(epoch=item["epoch"], current_loss=item["loss"])
            TRAIN_STATE["logs"].append(item)
            print(f"[Training] Epoch {item['epoch']}/{epochs} | Loss {item['loss']:.4f}"
                  f" | Akurasi validasi {item['validation_accuracy']:.2%}"
                  f" | Akurasi seimbang {item['validation_balanced_accuracy']:.2%}")

        model, training = train_classifier(
            DIR_LABELED, classes, train, validation, model_arch, DEVICE,
            epochs, batch_size, lr, report_epoch, on_start=report_start,
        )
        if training.get("warning"):
            TRAIN_STATE["warning"] = training["warning"]
            print(f"[PERINGATAN] {training['warning']}")
        TRAIN_STATE["phase"] = "save"
        save_checkpoint(model_path, model, model_arch, classes, test,
                        overwrite=False, training=training, test_source=test_source)
        print(f"[INFO] Training selesai. Model tersimpan di {model_path}")

        TRAIN_STATE["status"] = "completed"

    except Exception as e:
        TRAIN_STATE.update(status="failed", error_message=str(e))
        print(f"[ERROR] Training gagal: {e}")


class StudioHandler(BaseHTTPRequestHandler):
    def send_data(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, val):
        self.send_data(status, "application/json; charset=utf-8", json.dumps(val).encode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self.send_data(200, "text/html; charset=utf-8", (ROOT / "app/index.html").read_bytes())
            return
        if path == "/style.css":
            self.send_data(200, "text/css; charset=utf-8", (ROOT / "app/style.css").read_bytes())
            return
        if path == "/app.js":
            self.send_data(200, "text/javascript; charset=utf-8", (ROOT / "app/app.js").read_bytes())
            return
        if path == "/dashboard-hero.png":
            self.send_data(200, "image/png", (ROOT / "app/dashboard-hero.png").read_bytes())
            return

        if path == "/api/status":
            classes = get_labeled_classes()
            raw_files = get_raw_files()
            models = saved_models()
            
            labeled_counts = dict.fromkeys(classes, 0)
            for relative_path in processing_images():
                name = Path(relative_path).parts[0]
                if name in labeled_counts:
                    labeled_counts[name] += 1

            self.send_json(200, {
                "device": DEVICE,
                "classes": classes,
                "raw_count": len(raw_files),
                "labeled_counts": labeled_counts,
                "has_model": bool(models),
                "models": models,
                "training": TRAIN_STATE
            })
            return

        if path == "/api/raw/next":
            raw_files = get_raw_files()
            next_f = raw_files[0] if raw_files else None
            classes = get_labeled_classes()
            self.send_json(200, {
                "file": next_f,
                "remaining": len(raw_files),
                "classes": classes
            })
            return

        if path == "/api/processing/images":
            self.send_json(200, {"images": processing_images()})
            return

        if path == "/api/processing/preview":
            query = parse_qs(parsed.query)
            relative_path = query.get("image", [""])[0]
            training = query.get("mode", ["training"])[0] == "training"
            try:
                self.send_json(200, processing_preview(relative_path, training))
            except FileNotFoundError as exc:
                self.send_json(404, {"error": str(exc)})
            except (OSError, ValueError):
                self.send_json(422, {"error": "Citra tidak bisa dibuka untuk pratinjau."})
            return

        if path == "/api/image":
            qs = parse_qs(parsed.query)
            try:
                img_path = raw_image(qs.get("path", [""])[0])
            except ValueError as exc:
                self.send_json(404, {"error": str(exc)})
                return
            mime, _ = mimetypes.guess_type(str(img_path))
            self.send_data(200, mime or "image/jpeg", img_path.read_bytes())
            return

        self.send_json(404, {"error": "Endpoint tidak ditemukan."})

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(length) if length > 0 else b""

        if parsed.path == "/api/label":
            try:
                body = json.loads(raw_body.decode("utf-8"))
                target_cls = body.get("class")
                target_folder = class_folder(target_cls)
                move_raw_image(body.get("file", ""), target_folder)
                self.send_json(200, {"success": True, "message": f"Dipindahkan ke {target_cls}"})
            except (AttributeError, TypeError, ValueError) as exc:
                self.send_json(400, {"success": False, "error": str(exc)})
            except OSError as exc:
                self.send_json(500, {"success": False, "error": str(exc)})
            return

        if parsed.path == "/api/skip":
            try:
                body = json.loads(raw_body.decode("utf-8"))
                move_raw_image(body.get("file", ""), DIR_SKIPPED)
                self.send_json(200, {"success": True, "message": "Dipindahkan ke data/lewati/"})
            except (AttributeError, TypeError, ValueError) as exc:
                self.send_json(400, {"success": False, "error": str(exc)})
            except OSError as exc:
                self.send_json(500, {"success": False, "error": str(exc)})
            return

        if parsed.path == "/api/class/create":
            try:
                body = json.loads(raw_body.decode("utf-8"))
                name = body.get("class_name")
                if not isinstance(name, str) or not name.strip():
                    self.send_json(400, {"error": "Nama kelas tidak boleh kosong."})
                    return
                class_folder(name.strip().lower().replace(" ", "_")).mkdir(exist_ok=True)
                self.send_json(200, {"success": True, "classes": get_labeled_classes()})
            except (AttributeError, TypeError, ValueError) as exc:
                self.send_json(400, {"error": str(exc)})
            except OSError as exc:
                self.send_json(500, {"error": str(exc)})
            return

        if parsed.path == "/api/train/start":
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                epochs = int(body.get("epochs", 5))
                batch_size = int(body.get("batch_size", 8))
                lr = float(body.get("lr", 1e-4))
                if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
                    raise ValueError("Putaran, ukuran kelompok, dan laju belajar harus positif.")
                arch = body.get("model_arch", DEFAULT_ARCH)
                if not isinstance(arch, str) or arch not in TRAIN_ARCHITECTURES:
                    raise ValueError("Model dasar tersebut tidak tersedia untuk pelatihan.")
                name = body.get("model_name", f"model-{uuid4().hex[:10]}")
                if not isinstance(name, str) or not MODEL_NAME.fullmatch(name):
                    raise ValueError("Nama model harus 1–64 karakter dan diawali huruf atau angka. Gunakan huruf, angka, tanda hubung, atau garis bawah.")
                target = DIR_OUTPUT / f"{name}.pt"

                with TRAIN_LOCK:
                    if TRAIN_STATE["status"] == "running":
                        self.send_json(400, {"error": "Training sedang berjalan!"})
                        return
                    if target.exists() or target.is_symlink():
                        self.send_json(409, {"error": "Nama model sudah dipakai. Pilih nama lain."})
                        return
                    TRAIN_STATE.update(
                        status="running", phase="split", split_counts=None,
                        model=name, epoch=0, total_epochs=epochs,
                        current_loss=0, logs=[], error_message="", warning="",
                    )
                    thread = threading.Thread(
                        target=run_training_thread, args=(epochs, batch_size, lr, arch, target), daemon=True,
                    )
                    try:
                        thread.start()
                    except RuntimeError as exc:
                        TRAIN_STATE.update(status="failed", error_message=str(exc))
                        raise
                self.send_json(200, {"success": True, "model": name})
            except (AttributeError, TypeError, ValueError) as e:
                self.send_json(400, {"error": str(e)})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if parsed.path == "/api/evaluate":
            try:
                name = parse_qs(parsed.query, keep_blank_values=True).get("model", [None])[0]
                model, metadata = load_inference_model(name)
                if not model:
                    self.send_json(400, {"error": "Model belum tersedia. Lakukan training terlebih dahulu."})
                    return

                classes = metadata["classes"]
                eval_tf = image_transform()
                try:
                    ds = evaluation_dataset(DIR_DATA, metadata, eval_tf)
                except ValueError as exc:
                    self.send_json(400, {"error": str(exc)})
                    return

                loader = DataLoader(ds, batch_size=16, shuffle=False)
                y_true, y_pred = [], []
                
                with FORWARD_LOCK, torch.no_grad():
                    for imgs, labels in loader:
                        imgs = imgs.to(DEVICE)
                        logits = model(imgs)
                        preds = torch.argmax(logits, dim=1).cpu().numpy()
                        y_true.extend(labels.numpy())
                        y_pred.extend(preds)

                y_true = np.array(y_true)
                y_pred = np.array(y_pred)
                acc = float(np.mean(y_true == y_pred))

                num_c = len(classes)
                cm_matrix = np.zeros((num_c, num_c), dtype=int)
                for t, p in zip(y_true, y_pred):
                    cm_matrix[t, p] += 1

                self.send_json(200, {
                    "accuracy": round(acc * 100, 2),
                    "split": metadata.get("test_source", "image_labeled"),
                    "decision_rule": "argmax",
                    "metrics_per_class": classification_metrics(cm_matrix, classes),
                    "total_samples": len(y_true),
                    "classes": classes,
                    "confusion_matrix": cm_matrix.tolist()
                })
            except FileNotFoundError as e:
                self.send_json(404, {"error": str(e)})
            except Exception as e:
                self.send_json(500, {"error": str(e)})
            return

        if parsed.path == "/api/photo/properties":
            try:
                with Image.open(io.BytesIO(raw_body)) as photo:
                    if photo.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("Format foto tidak didukung.")
                    photo.load()
                    self.send_json(200, {"mode": photo.mode, "width": photo.width, "height": photo.height})
            except (OSError, ValueError, Image.DecompressionBombError):
                self.send_json(422, {"error": "Foto tidak bisa dibuka. Pilih file JPG, PNG, atau WebP."})
            return

        if parsed.path == "/api/predict":
            try:
                name = parse_qs(parsed.query, keep_blank_values=True).get("model", [None])[0]
                model, metadata = load_inference_model(name)
                if not model:
                    self.send_json(400, {"error": "Model belum siap."})
                    return

                image_pil = Image.open(io.BytesIO(raw_body)).convert("RGB")
                eval_tf = image_transform()
                tensor = eval_tf(image_pil).unsqueeze(0).to(DEVICE)

                classes = metadata["classes"]
                activations = []
                with FORWARD_LOCK:
                    target_layer = model.get_submodule(model.feature_info[-1]["module"])
                    hook = target_layer.register_forward_hook(lambda _m, _in, out: activations.append(out))
                    try:
                        with torch.enable_grad():
                            logits = model(tensor)
                            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
                            pred_idx = int(np.argmax(probs))
                            pred_class = classes[pred_idx] if pred_idx < len(classes) else f"Kelas {pred_idx}"

                            score = logits[0, pred_idx]
                            grads = torch.autograd.grad(score, activations[0])[0]
                            weights = grads.mean(dim=(2, 3), keepdim=True)
                            cam = (weights * activations[0]).sum(dim=1, keepdim=True).relu()
                            cam = F.interpolate(cam, size=IMAGE_SIZE, mode="bilinear", align_corners=False)
                            cam = cam.detach().cpu().squeeze().numpy()
                    finally:
                        hook.remove()

                cam -= cam.min()
                if cam.max() > 0: cam /= cam.max()

                # Buat overlay Grad-CAM (Gunakan PIL + Matplotlib Colormap agar 100% bebas dari dependensi cv2)
                cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize((480, 360), Image.Resampling.BILINEAR)
                cam_np = np.array(cam_pil) / 255.0
                
                # Gunakan jet colormap dari matplotlib
                cmap = colormaps["jet"]
                heatmap_rgba = cmap(cam_np)[:, :, :3]  # shape (480, 360, 3) in float [0, 1]
                
                raw_resized = image_pil.resize((480, 360))
                raw_np = np.array(raw_resized) / 255.0
                
                overlay_np = np.uint8(np.clip((raw_np * 0.6 + heatmap_rgba * 0.4) * 255.0, 0, 255))

                buf = io.BytesIO()
                Image.fromarray(overlay_np).save(buf, format="JPEG", quality=85)
                overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

                prob_dict = {classes[i] if i < len(classes) else f"c_{i}": round(float(probs[i]), 4) for i in range(len(probs))}

                self.send_json(200, {
                    "prediction": pred_class,
                    "confidence": round(float(probs[pred_idx]) * 100, 2),
                    "probabilities": prob_dict,
                    "overlay_base64": overlay_b64
                })
            except FileNotFoundError as e:
                self.send_json(404, {"error": str(e)})
            except Exception as e:
                self.send_json(500, {"error": f"Analisis gambar gagal: {str(e)}"})
            return

        self.send_json(404, {"error": "Endpoint tidak ditemukan."})

    def log_message(self, format, *args):
        return


def acquire_server_lock(lock_file, restart):
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if not restart:
            raise SystemExit("Server proyek sudah berjalan pada port ini. Gunakan --restart.")

        pid_text = lock_file.read().strip()
        if not pid_text.isdecimal() or int(pid_text) <= 1:
            raise SystemExit("Server sedang dimulai. Coba lagi setelah server siap.")
        try:
            os.kill(int(pid_text), signal.SIGTERM)
        except ProcessLookupError:
            pass

        deadline = time.monotonic() + 10
        while True:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise SystemExit("Server lama belum berhenti dalam 10 detik.")
                time.sleep(0.1)

    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(str(os.getpid()))
    lock_file.flush()


def main():
    parser = argparse.ArgumentParser(description="Web Studio Image Analytics")
    parser.add_argument("--port", type=int, default=8090, help="Port Web Studio (default: 8090)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host binding")
    parser.add_argument("--restart", action="store_true", help="Hentikan server proyek pada port ini dan jalankan lagi")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port harus antara 1 dan 65535")

    if args.restart and fcntl is None:
        parser.error("--restart tersedia pada macOS dan Linux")

    lock_path = DIR_OUTPUT / f".server-{args.port}.lock"
    with (lock_path.open("a+") if fcntl is not None else nullcontext()) as lock_file:
        if lock_file is not None:
            lock_file.seek(0)
            acquire_server_lock(lock_file, args.restart)
        try:
            server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
        except OSError as exc:
            raise SystemExit(f"Gagal membuka port {args.port}: {exc}") from exc

        with server:
            url = f"http://{args.host}:{args.port}"
            print("=" * 65)
            print("IMAGE ANALYTICS STUDIO AKTIF!")
            print(f"Akses di browser: {url}")
            print(f"Root Direktori  : {ROOT}")
            print(f"Komputasi       : {DEVICE}")
            print("=" * 65)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nServer dihentikan.")


if __name__ == "__main__":
    main()
