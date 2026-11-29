# Repositori Proyek Akhir: Deteksi Citra Ojek Online di Gerbang Kampus

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com)

**Nama:** Dani Hadimukti
**NPM:** 251020260014
**Mata Kuliah:** Image Analytics  
**Topik:** Deteksi dan Klasifikasi Citra Ojek Online di Gerbang (End-to-End Pipeline)  
**Tautan Video Presentasi:** [Isi tautan video YouTube / Google Drive Anda]  

---

## Pertanyaan yang Dijawab

*Berapa tingkat akurasi dan recall model klasifikasi citra ConvNeXt-Base dalam mengenali pengendara ojek online pada kamera pengawas gerbang motor, serta area citra mana yang disoroti Grad-CAM, seperti jaket, helm, atau latar belakang?*

---

## Cara Menjalankan

Repositori dimulai dengan folder dataset dan keluaran kosong. Tambahkan foto ke `data/raw/` untuk diberi label melalui dashboard, atau simpan foto yang sudah berlabel di `data/image_labeled/`. Setelah itu, latih model dari menu **Pelatihan → Model** atau lewat CLI. Dataset, checkpoint, dan laporan keluaran disimpan secara lokal.

Aplikasi ini dapat dijalankan melalui **Dua Mode**: Mode Web GUI Studio (All-in-One) atau Mode Skrip Baris Perintah (CLI).

### 1. Persiapan Lingkungan

```sh
pip install -r lingkungan.txt
```

### OPSI A: Melalui Web GUI Studio (Rekomendasi Interaktif)

Jalankan server aplikasi web lokal:

```sh
python app/server.py
```
Lalu buka browser Anda di: **http://127.0.0.1:8090**

Untuk memulai ulang server dari terminal lain pada macOS atau Linux:

```sh
python app/server.py --restart
```

Sertakan `--port` yang sama jika memakai port khusus. Restart menghentikan pelatihan yang sedang berjalan. Jika server masih dijalankan dari versi sebelum opsi ini tersedia, hentikan sekali dengan Ctrl+C di terminal asalnya.

Di Web Studio, **Aplikasi** adalah halaman pembuka untuk menguji citra dan melihat peta sorotan. Menu **Pelatihan** memuat dua halaman:

- **Dataset** untuk memberi label pada citra dan melihat jumlah citra per kelas.
- **Model** untuk mencoba pratinjau pemrosesan, melatih dan menyimpan model, lalu mengevaluasi hasil pada data uji. Status tiap tahap ditampilkan di halaman yang sama.

Menu **Model aktif** berlaku untuk **Aplikasi** dan evaluasi di **Model**. Untuk menambah pilihan, buka **Pelatihan → Model → Pelatihan model**, pilih ConvNeXt-Base atau ResNet-18, lalu beri nama baru. Checkpoint disimpan sebagai `output/<nama>.pt`. Nama yang sudah digunakan akan ditolak.

### OPSI B: Melalui Skrip Terminal (Langkah demi Langkah)

Siapkan citra di subfolder kelas dalam `data/image_labeled/`, misalnya `ojol/` dan `bukan_ojol/`. Setiap kelas membutuhkan minimal dua citra berbeda. Untuk mengisi dataset kosong dari folder contoh milik Anda, jalankan `python scripts/01_siapkan_data.py --demo-sample /path/ke/folder-demo`. Susun sumber contoh dengan subfolder per kelas.

Jalankan langkah berikut dari folder proyek dengan nama model baru.

```sh
# 1. Menyiapkan dan memvalidasi dataset
python scripts/01_siapkan_data.py

# 2. Melatih model ConvNeXt-Base (otomatis menggunakan GPU/MPS/CPU)
python scripts/02_latih_model.py --epochs 3 --batch-size 8 --model-name model_kampus

# 3. Mengevaluasi metrik pada dataset pengujian
python scripts/03_evaluasi_model.py --model output/model_kampus.pt

# 4. Menghasilkan visualisasi Explainable AI (Grad-CAM)
python scripts/04_visualisasi_gradcam.py --model output/model_kampus.pt
```

**Perkiraan waktu komputasi seluruhnya:** ~1 hingga 2 menit pada Apple Silicon (MPS) atau NVIDIA GPU (CUDA).

---

## Evaluasi dan Metrik

Pelatihan CLI dan Web Studio menyisihkan sekitar 20% citra unik per kelas dengan seed tetap. Citra yang identik secara byte berada di bagian yang sama. Checkpoint menyimpan arsitektur, urutan kelas, dan daftar citra uji beserta hash-nya. Evaluasi menggunakan daftar tersebut dan memilih kelas dengan probabilitas tertinggi.

Skrip evaluasi menghasilkan akurasi keseluruhan, confusion matrix, serta presisi, recall, dan F1 per kelas pada laporan JSON dan CSV. Checkpoint lama tanpa split uji masih dapat dipakai untuk inferensi dan Grad-CAM. Latih model baru untuk membuat checkpoint dengan split uji sebelum menjalankan evaluasi.

Eksperimen awal mencatat 80,0% akurasi pada 40 citra dan 60,0% recall untuk kelas `ojol` (12 dari 20). Asal split laporan lama tidak tercatat pada checkpoint, sehingga angka itu merupakan catatan historis. Jalankan evaluasi setelah pelatihan ulang untuk memperoleh angka dari split yang tersimpan.

---

## Susunan Folder

| Folder | Isi |
|---|---|
| `app/` | Khusus aplikasi Web GUI Studio (`server.py`, `index.html`, `style.css`, `app.js`) |
| `scripts/` | Program Python terpisah untuk tiap tahap rantai kerja (01 sampai 04) |
| `data/raw/` | Tempat citra mentah sebelum diberi label |
| `data/image_labeled/` | Subfolder citra yang sudah terkelompokkan (`ojol/`, `bukan_ojol/`, atau kelas lain) |
| `output/` | Checkpoint model (`.pt`), laporan metrik (`.json`, `.csv`), dan gambar visualisasi Grad-CAM |

---

## Keadaan yang Perlu Diketahui Pembaca

1. **Domain Gap Kamera Gerbang**: Sudut kamera dan tiang gerbang yang berbeda (misal Gerbang A vs Gerbang C) menghasilkan pencahayaan berbeda. Data augmentasi (*Color Jitter* & *Gaussian Blur*) diterapkan untuk mengatasi hal ini.
2. **Explainability**: Grad-CAM menyoroti area citra yang berkontribusi pada prediksi. Periksa beberapa citra untuk melihat apakah peta panas terkonsentrasi pada atribut pengendara atau pada latar belakang.

---

## Pemakaian Alat Bantu Kecerdasan Buatan

**Keterangan penggunaan AI generatif.** OpenAI Codex digunakan sebagai alat bantu untuk meninjau dan memperbaiki kode, mengembangkan dashboard, serta menyunting dokumentasi proyek ini. Dani Hadimukti bertanggung jawab atas keputusan akhir, pemeriksaan kode, dan interpretasi hasil evaluasi yang disajikan dalam laporan.

- Pustaka Open-Source: `timm` (PyTorch Image Models) untuk arsitektur backbone ConvNeXt-Base pra-latih ImageNet-22k.
- Pustaka Antarmuka: `http.server` untuk dashboard. Pillow dan Matplotlib digunakan untuk membuat visualisasi Grad-CAM.

---

## Lingkungan

Batas versi minimum dependensi tercatat pada `lingkungan.txt`.
