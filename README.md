# Repositori Proyek Akhir: Deteksi Citra Ojek Online di Gerbang Kampus

**Nama:** Dani Hadimukti
**NPM:** 251020260014
**Mata Kuliah:** Image Analytics  
**Topik:** Deteksi dan Klasifikasi Citra Ojek Online di Gerbang (End-to-End Pipeline)  
**Tautan Video Presentasi:** [Isi tautan video YouTube / Google Drive Anda]  

---

## Cara Menjalankan

Repositori dimulai dengan folder dataset dan keluaran kosong. Tambahkan foto ke `data/raw/` untuk diberi label melalui dashboard, atau simpan foto yang sudah berlabel di `data/image_labeled/`. Setelah itu, latih model dari menu **Pelatihan → Model** atau lewat CLI. Dataset, checkpoint, dan laporan keluaran disimpan secara lokal.

Aplikasi ini dapat dijalankan melalui **Dua Mode**: Mode Web GUI Studio (All-in-One) atau Mode Skrip Baris Perintah (CLI).

### 1. Persiapan Lingkungan

Gunakan Python 3.10 atau yang lebih baru.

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

- **Dataset** untuk memberi label pada citra dan melihat jumlah citra per kelas. Tekan `0` atau **Lewati** untuk memindahkan citra yang tidak jelas ke `data/lewati/`. Citra di folder itu tidak dipakai untuk pelatihan.
- **Model** untuk mencoba pratinjau pemrosesan, melatih dan menyimpan model, lalu mengevaluasi hasil pada data uji. Status tiap tahap ditampilkan di halaman yang sama.

Menu **Model aktif** berlaku untuk **Aplikasi** dan evaluasi di **Model**. Untuk menambah pilihan, buka **Pelatihan → Model → Pelatihan model**, pilih ConvNeXt-Base atau ResNet-18, lalu beri nama baru. Checkpoint disimpan sebagai `output/<nama>.pt`. Nama yang sudah digunakan akan ditolak. Jika halaman tetap terbuka sampai pelatihan selesai, model baru otomatis menjadi **Model aktif**. Jika halaman dimuat ulang, periksa kembali pilihannya.

### OPSI B: Melalui Skrip Terminal (Langkah demi Langkah)

Siapkan citra di subfolder kelas dalam `data/image_labeled/`, misalnya `ojol/` dan `bukan_ojol/`. Setiap kelas membutuhkan minimal tiga citra berbeda. Untuk mengisi dataset kosong dari folder contoh milik Anda, jalankan `python scripts/01_siapkan_data.py --demo-sample /path/ke/folder-demo`. Susun sumber contoh dengan subfolder per kelas.

Jalankan langkah berikut dari folder proyek dengan nama model baru.

```sh
# 1. Menyiapkan dan memvalidasi dataset
python scripts/01_siapkan_data.py

# 2. Melatih model ConvNeXt-Base (otomatis menggunakan GPU/MPS/CPU)
python scripts/02_latih_model.py --epochs 5 --batch-size 8 --model-name model_kampus

# 3. Mengevaluasi metrik pada dataset pengujian
python scripts/03_evaluasi_model.py --model output/model_kampus.pt

# 4. Menghasilkan visualisasi Explainable AI (Grad-CAM)
python scripts/04_visualisasi_gradcam.py --model output/model_kampus.pt
```

**Waktu komputasi:** bergantung pada perangkat, jumlah citra, base model, dan jumlah epoch. Pelatihan pertama untuk setiap base model juga membutuhkan internet untuk mengunduh bobot pralatih jika belum ada di cache.

---

## Evaluasi dan Metrik

Jika `data/image_test/` berisi citra, seluruh isinya hanya dipakai untuk uji. Isi `data/image_labeled/` dibagi menjadi sekitar 80% latih dan 20% validasi untuk setiap kelas dengan seed tetap. Nama kelas di kedua folder harus sama. Pelatihan ditolak jika ada citra yang identik secara byte di kedua folder. Jika `data/image_test/` kosong, `data/image_labeled/` dibagi menjadi sekitar 70% latih, 10% validasi, dan 20% uji. Simpan gerbang atau tanggal yang tidak ada di data latih pada `data/image_test/`, lalu cek juga kejadian yang sama secara manual. Citra yang identik secara byte berada di bagian yang sama. Cara ini tidak mendeteksi citra yang hanya mirip, misalnya frame CCTV berurutan atau foto yang dikompresi ulang. Pelatihan membutuhkan bobot pralatih, memakai seed 42, menggunakan penurunan learning rate berbentuk kosinus dan label smoothing, serta menyimpan epoch dengan akurasi seimbang (*balanced accuracy*, rata-rata recall per kelas) tertinggi pada data validasi. Ukuran ini memberi bobot yang sama pada setiap kelas meskipun jumlah citranya berbeda. Jika nilainya sama, epoch dengan loss validasi lebih rendah dipilih. Jika loss menjadi tidak valid setelah ada epoch yang valid, pelatihan berhenti dan bobot terbaik sebelumnya tetap disimpan beserta peringatan. Checkpoint menyimpan arsitektur, urutan kelas, hasil validasi terbaik, nama folder data uji, dan daftar citra uji beserta hash-nya. Evaluasi menggunakan daftar uji tersebut dan memilih kelas dengan probabilitas tertinggi.

Skrip evaluasi menghasilkan akurasi keseluruhan, confusion matrix, serta presisi, recall, dan F1 per kelas pada laporan JSON dan CSV. Checkpoint lama tanpa split uji masih dapat dipakai untuk inferensi dan Grad-CAM. Latih model baru untuk membuat checkpoint dengan split uji sebelum menjalankan evaluasi.

### Hasil Akhir (30 November 2026)

Model `ojol-final` memakai ConvNeXt-Base, foto utuh 384×384, 5 epoch (epoch 4 terpilih), learning rate 1e-4, batch 8, dan seed 42. Model ini dilatih dengan `train_classifier()` dari skrip terpisah yang mengatur seed. Sekarang seed yang sama diatur langsung di fungsi itu, sehingga dipakai juga oleh aplikasi dan skrip 02. Hasil pelatihan ulang tetap bisa sedikit berbeda, misalnya karena perangkat atau versi pustaka. Data latih dan validasi berasal dari gerbang A, B, dan D (401 `ojol` dan 735 `bukan_ojol`). Pengaturan ini dikunci sebelum hasil uji dibuka. Setelah itu, model dan label tidak diubah. Angka dalam kurung siku adalah rentang 95% (metode Wilson).

| Metrik | Gerbang C (gerbang baru, 263 citra) | Tanggal baru, mulai 18 November (671 citra) |
|---|---:|---:|
| Akurasi | 91,6% (241/263) | 97,8% (656/671) |
| Recall `ojol` | 87,4% (111/127) [80,5–92,1] | 93,2% (138/148) [88,0–96,3] |
| Presisi `ojol` | 94,9% (111/117) [89,3–97,6] | 96,5% (138/143) [92,1–98,5] |
| `bukan_ojol` yang dikenali dengan benar | 95,6% (130/136) [90,7–98,0] | 99,0% (518/523) [97,8–99,6] |
| Akurasi seimbang | 91,5% | 96,1% |

Uji tanggal baru memakai gerbang A, B, dan D pada tanggal setelah kandidat latih dari server (3–17 November). Evaluasi bawaan aplikasi dan skrip 03 untuk `ojol-final` hanya menghitung gerbang C. Uji tanggal baru dijalankan dengan skrip terpisah. Foto, model, dan skrip uji itu tidak disertakan di repositori, sehingga angka di tabel tidak bisa dihitung ulang dari repositori saja.

**Definisi label.** `ojol` berarti atribut pengemudi ojek online terlihat pada pengendara utama, termasuk ShopeeFood. `bukan_ojol` berarti pengendara terlihat jelas tanpa atribut tersebut, atau foto berisi mobil. Pengemudi ojol tanpa atribut masuk `bukan_ojol`, sehingga recall tidak mengukur semua pengemudi ojol yang lewat.

**Keterbatasan:**

- ShopeeFood belum andal karena contoh latihnya sangat sedikit. Tiga citra uji gerbang C yang ditandai sebagai ShopeeFood semuanya salah diprediksi. Beberapa pengemudi dengan jaket gelap atau atribut yang hanya terlihat di helm juga terlewat.
- Delapan citra gerbang C dan 25 citra tanggal baru tidak dihitung karena atributnya tidak bisa dipastikan. Beberapa foto lain yang berisi petugas, berulang, atau tidak layak juga dikeluarkan saat data dikumpulkan. Hasil di lapangan bisa lebih rendah.
- Uji tanggal baru hanya memuat 10 citra `ojol` malam (8 benar) dan tidak memuat `ojol` dari gerbang D3. Kinerja pada kondisi itu belum bisa disimpulkan.
- Perbandingan kelas di gerbang C tidak mengikuti kondisi lapangan karena citranya dipilih. Uji tanggal baru diambil acak dengan jumlah yang hampir sama untuk setiap gerbang, bukan mengikuti kepadatan lalu lintas.
- Semua label `ojol` dicek ulang. Sebagian label `bukan_ojol` hanya diperiksa dari potongan foto kecil, dan sebagian label awal dibantu AI. Pemeriksa yang sama menangani data latih dan uji.
- Pemeriksaan hash hanya mendeteksi berkas identik. Foto yang mirip atau orang yang sama masih mungkin muncul di data latih dan uji.

Eksperimen lama dengan 40 citra mencatat akurasi 80,0% dan recall `ojol` 60,0% (12 dari 20). Data dan cara ujinya berbeda, sehingga angka itu tidak bisa dibandingkan langsung dengan hasil akhir.

---

## Susunan Folder

| Folder | Isi |
|---|---|
| `app/` | Khusus aplikasi Web GUI Studio (`server.py`, `index.html`, `style.css`, `app.js`) |
| `scripts/` | Program Python terpisah untuk tiap tahap rantai kerja (01 sampai 04) |
| `pipeline.py` | Pemrosesan citra, pembagian data, pelatihan, dan checkpoint yang dipakai aplikasi dan skrip |
| `data/raw/` | Tempat citra mentah sebelum diberi label |
| `data/image_labeled/` | Subfolder citra yang sudah terkelompokkan (`ojol/`, `bukan_ojol/`, atau kelas lain) |
| `data/image_test/` | Opsional. Citra khusus uji dalam subfolder kelas yang sama. Citra di sini tidak dipakai untuk pelatihan |
| `data/lewati/` | Citra yang dilewati saat pelabelan. Folder dibuat saat pertama kali diperlukan dan tidak dipakai untuk pelatihan |
| `output/` | Checkpoint model (`.pt`), laporan metrik (`.json`, `.csv`), dan gambar visualisasi Grad-CAM |

---

## Keadaan yang Perlu Diketahui Pembaca

1. **Domain Gap Kamera Gerbang**: Sudut kamera dan tiang gerbang yang berbeda (misal Gerbang A vs Gerbang C) menghasilkan pencahayaan berbeda. Data augmentasi (*Color Jitter* & *Gaussian Blur*) diterapkan untuk membantu model menghadapi perbedaan ini, tetapi pengaruhnya belum diuji secara terpisah. Model tetap perlu diuji di gerbang yang tidak ada di data latih.
2. **Explainability**: Grad-CAM menyoroti area citra yang berkontribusi pada prediksi. Periksa beberapa citra untuk melihat apakah peta panas terkonsentrasi pada atribut pengendara atau pada latar belakang.

---

## Pemakaian Alat Bantu Kecerdasan Buatan

**Keterangan penggunaan AI generatif.** OpenAI Codex digunakan sebagai alat bantu untuk meninjau dan memperbaiki kode, mengembangkan dashboard, serta menyunting dokumentasi proyek ini. Claude Code (Anthropic) digunakan untuk meninjau dan mengubah kode, mengumpulkan dan menyaring foto, menyiapkan alat pelabelan, menjalankan eksperimen, pelatihan, dan pengujian, serta menyusun dokumentasi dan bahan presentasi. Dani Hadimukti bertanggung jawab atas keputusan akhir, pemeriksaan kode, dan interpretasi hasil evaluasi yang disajikan dalam laporan.

- Pustaka Open-Source: `timm` (PyTorch Image Models) untuk arsitektur backbone ConvNeXt-Base (pralatih ImageNet-22k, lalu disetel pada ImageNet-1k) dan ResNet-18.
- Pustaka Antarmuka: `http.server` untuk dashboard. Pillow dan Matplotlib digunakan untuk membuat visualisasi Grad-CAM.

---

## Lingkungan

Batas versi minimum dependensi tercatat pada `lingkungan.txt`.
