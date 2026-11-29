#!/usr/bin/env python3
"""04_visualisasi_gradcam.py

Menghasilkan peta panas atensi Grad-CAM (Explainable AI)
pada satu atau beberapa citra masukan.
Menyoroti area citra yang berkontribusi pada prediksi model.
Hasil disimpan sebagai gambar PNG di output/visualisasi/.
"""

import argparse
import sys
from pathlib import Path
from PIL import Image

import numpy as np
from matplotlib import colormaps
import torch
import torch.nn.functional as F
import timm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import IMAGE_SIZE, image_transform, read_checkpoint

DIR_DATA = ROOT / "data/image_labeled"
DIR_OUTPUT = ROOT / "output"
DIR_VIS = DIR_OUTPUT / "visualisasi"

DIR_VIS.mkdir(parents=True, exist_ok=True)

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser(description="04: Visualisasi Explainable AI (Grad-CAM)")
    parser.add_argument("--image", type=str, default="", help="Path ke berkas citra yang ingin diuji")
    parser.add_argument("--model", type=Path, default=DIR_OUTPUT / "best_model.pt", help="Path checkpoint .pt")
    args = parser.parse_args()

    print("=" * 65)
    print("TAHAP 4: VISUAL ANALYTICS & EXPLAINABLE AI (GRAD-CAM)")
    print(f"Perangkat Komputasi : {DEVICE}")
    print("=" * 65)

    model_path = args.model
    if not model_path.is_file():
        raise SystemExit(f"Checkpoint tidak ditemukan: {model_path}")
    metadata = read_checkpoint(model_path)
    classes = metadata["classes"]

    if args.image:
        target_img_path = Path(args.image)
        if not target_img_path.is_file():
            parser.error(f"Citra tidak ditemukan: {target_img_path}")
    else:
        all_imgs = list(DIR_DATA.rglob("*.jpg")) + list(DIR_DATA.rglob("*.png"))
        if not all_imgs:
            print("[ERROR] Tidak ada citra untuk diuji di data/image_labeled/.")
            return
        target_img_path = all_imgs[0]

    print(f"Menganalisis citra : {target_img_path}")
    raw_pil = Image.open(target_img_path).convert("RGB")

    eval_tf = image_transform()
    tensor = eval_tf(raw_pil).unsqueeze(0).to(DEVICE)

    model = timm.create_model(metadata["arch"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(metadata["state_dict"])
    model.to(DEVICE).eval()

    activations = []
    target_layer = model.get_submodule(model.feature_info[-1]["module"])
    hook = target_layer.register_forward_hook(lambda _m, _in, out: activations.append(out))

    with torch.enable_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_class = classes[pred_idx]

        score = logits[0, pred_idx]
        grads = torch.autograd.grad(score, activations[0])[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations[0]).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(cam, size=IMAGE_SIZE, mode="bilinear", align_corners=False)
        cam = cam.detach().cpu().squeeze().numpy()

    hook.remove()

    cam -= cam.min()
    if cam.max() > 0: cam /= cam.max()

    # Colormap jet via Matplotlib (100% bebas dari dependensi cv2)
    cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize((480, 360), Image.Resampling.BILINEAR)
    cam_np = np.array(cam_pil) / 255.0
    cmap = colormaps["jet"]
    heatmap_rgba = cmap(cam_np)[:, :, :3]

    raw_resized = raw_pil.resize((480, 360))
    raw_np = np.array(raw_resized) / 255.0

    overlay_np = np.uint8(np.clip((raw_np * 0.6 + heatmap_rgba * 0.4) * 255.0, 0, 255))
    heatmap_np = np.uint8(heatmap_rgba * 255.0)
    raw_np_uint = np.uint8(raw_np * 255.0)

    # Gabungkan berdampingan: Asli vs Grad-CAM vs Overlay
    combined = np.hstack([raw_np_uint, heatmap_np, overlay_np])

    out_file = DIR_VIS / f"gradcam_{target_img_path.stem}.png"
    Image.fromarray(combined).save(out_file)

    print("\n--- HASIL INFERENSI ---")
    print(f"Prediksi Kelas : {pred_class.upper()}")
    print(f"Confidence     : {probs[pred_idx]*100:.2f}%")
    for idx, c in enumerate(classes):
        print(f" • Probabilitas [{c}]: {probs[idx]*100:.2f}%")

    print(f"\n- Visualisasi Grad-CAM tersimpan di:\n  -> {out_file.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
