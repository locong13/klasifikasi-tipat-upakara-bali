# Klasifikasi Citra Tipat Upakara Bali

Perbandingan **MobileNetV2, EfficientNetB0, dan ResNet50** menggunakan transfer learning dan fine-tuning, serta implementasi layanan inferensi menggunakan FastAPI.

Proyek kelompok mata kuliah Deep Learning, Program Studi Teknologi Informasi, Fakultas Teknik, Universitas Udayana.

## Deskripsi

Proyek ini mengembangkan model klasifikasi citra untuk mengenali 10 jenis Tipat Upakara Bali. Dataset dikumpulkan dari internet dan pengambilan foto secara manual. Ketiga arsitektur dilatih dengan pembagian dataset yang sama, kemudian dibandingkan berdasarkan metrik klasifikasi. EfficientNetB0 dipilih sebagai kandidat model inferensi pada API berdasarkan hasil eksperimen yang tercatat.

## Dataset

| Kelas            |  Jumlah citra |
| ---------------- | ------------: |
| Tipat Dampulan   |            74 |
| Tipat Gatep      |            60 |
| Tipat Gong       |            67 |
| Tipat Kukur      |            51 |
| Tipat Lepet      |            53 |
| Tipat Nasi       |            68 |
| Tipat Pengambean |            55 |
| Tipat Sari       |            59 |
| Tipat Sirikan    |            68 |
| Tipat Taluh      |            60 |
| **Total**  | **615** |

Tipat Galeng dikecualikan. Dataset dibagi per kelas dengan target proporsi 70:15:15 dan seed 42.

| Subset     | Jumlah citra |
| ---------- | -----------: |
| Training   |          426 |
| Validation |           92 |
| Test       |           97 |

Dataset tidak disertakan secara default dalam repository karena ukuran dan izin penggunaan gambar dari internet perlu diperiksa. Untuk menjalankan EDA atau training, tempatkan folder dataset `Tipat/` di root repository, dengan satu subfolder per kelas.

- Tautan dataset (jika izin memungkinkan): **[ISI TAUTAN DATASET]**.
- Tautan checkpoint training (bila disediakan terpisah): **[ISI TAUTAN GOOGLE DRIVE MODEL]**.
- Paket model API: `Tipat_API_Package/` (bobot EfficientNetB0 berukuran sekitar 27,73 MiB berdasarkan notebook finalisasi). Jika paket tersebut tidak ikut repository, unduh dari tautan bobot model yang disediakan pengelola repository dan tempatkan tiga file sesuai struktur di bawah.

## Struktur proyek

```text
Klasifikasi-Tipat/
├── README.md
├── requirements.txt                       # EDA, training, evaluasi
├── .gitignore
├── EDA_Dataset_Tipat_Tanpa_Simpan.ipynb
├── Perbandingan_MobileNetV2_EfficientNetB0_ResNet50_Tipat.ipynb
├── Tipat_Tahap_3_4_Evaluasi_dan_Finalisasi.ipynb
├── Tipat/                                 # dataset lokal
│   └── Tipat Dampulan/ ...                # 10 folder kelas
├── Foto_Tipat_Baru/                       # opsional; foto eksternal
├── Tipat_Compare_Preprocessed/             # hasil preprocessing lokal
│   ├── train/
│   ├── validation/
│   └── test/
├── Tipat_Compare_Models/                   # checkpoint lokal
│   ├── mobilenetv2_transfer.keras
│   ├── mobilenetv2_fine_tuned.keras
│   ├── efficientnetb0_transfer.keras
│   ├── efficientnetb0_fine_tuned.keras
│   ├── resnet50_transfer.keras
│   └── resnet50_fine_tuned.keras
├── Hasil_Perbandingan_Tipat/
│   ├── class_names.json
│   ├── model_comparison_results.csv
│   ├── test_predictions_all_models.csv
│   ├── training_summary.csv
│   └── Tahap_3_4/
├── Tipat_API_Package/
│   ├── tipat_model.keras
│   ├── class_names.json
│   └── metadata.json
└── Tipat_FastAPI_Postman/
    ├── app.py
    ├── requirements.txt                   # khusus API
    ├── README.md                          # panduan API (opsional)
    └── Tipat_Postman_Collection.json
```

Nama notebook di atas menggunakan nama kanonis tanpa suffix unduhan seperti `(7)` atau `(3)`. Jika file lokal masih memiliki suffix tersebut, tetap boleh digunakan; sesuaikan nama saat membukanya.

## Persyaratan

- Python 3.11 (eksperimen: Python 3.11.9).
- TensorFlow 2.20.0 dan Keras 3.15.1, sebagaimana tercatat pada notebook.
- VS Code dengan ekstensi Python dan Jupyter, atau JupyterLab.
- Postman Desktop (untuk pengujian API, opsional).
- Internet saat instalasi dependensi dan pengunduhan bobot awal ImageNet jika belum tersedia di cache.

Notebook eksperimen mencatat `GPU: []`, sehingga GPU tidak wajib. Training CPU dapat memerlukan waktu yang berbeda pada perangkat lain.

## Instalasi dan menjalankan notebook

Contoh perintah berikut menggunakan Windows PowerShell. Jalankan dari root repository setelah mengunduh atau melakukan clone repository. Pastikan `python --version` menunjukkan Python 3.11.x.

```powershell
python --version
python -m venv tipat_env
.\tipat_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name tipat_env --display-name "Python (tipat_env)"
```

Jika aktivasi PowerShell diblokir, gunakan executable environment secara langsung, misalnya `.\tipat_env\Scripts\python.exe -m pip install -r requirements.txt`.

### 1. EDA

Buka `EDA_Dataset_Tipat_Tanpa_Simpan.ipynb`, pilih kernel `Python (tipat_env)`, dan jalankan seluruh cell. Notebook menampilkan distribusi kelas, contoh citra (dua per kelas jika tersedia), resolusi, format, validitas, dan duplikasi. Versi ini tidak menyimpan hasil EDA ke file tambahan.

### 2. Konfigurasi path

Notebook saat ini masih berisi path absolut dari komputer pengembang. **Sebelum Run All, ubah path agar sesuai dengan lokasi repository pada komputer masing-masing.** Jika notebook dijalankan dari root repository, gunakan konfigurasi berikut pada cell konfigurasi notebook EDA dan training:

```python
from pathlib import Path
SOURCE_DIR = Path.cwd() / "Tipat"
```

Pada notebook `Tipat_Tahap_3_4_Evaluasi_dan_Finalisasi.ipynb`, ganti `PROJECT_PARENT` menjadi:

```python
PROJECT_PARENT = Path.cwd()
```

Pertahankan variabel konfigurasi lainnya. Periksa bahwa `SOURCE_DIR.is_dir()` bernilai `True` sebelum training. Jika working directory bukan root repository, gunakan path absolut milik perangkat masing-masing.

### 3. Training tiga model

Buka `Perbandingan_MobileNetV2_EfficientNetB0_ResNet50_Tipat.ipynb`, pilih kernel yang sama, dan jalankan cell secara berurutan. Notebook memvalidasi citra, membagi dataset, membuat pipeline TensorFlow, melatih ketiga model, dan menghasilkan evaluasi test.

**Perhatian:** cell pembagian data menghapus dan membuat ulang `Tipat_Compare_Preprocessed/`. Training juga dapat menimpa checkpoint dan CSV dengan nama yang sama. Cadangkan hasil eksperimen lama jika ingin mempertahankannya.

| Konfigurasi         | Nilai                                                        |
| ------------------- | ------------------------------------------------------------ |
| Ukuran input        | 224 × 224 × 3 (RGB)                                        |
| Bobot awal          | ImageNet                                                     |
| Batch size          | 16                                                           |
| Optimizer           | Adam                                                         |
| Loss                | Sparse categorical crossentropy                              |
| Transfer learning   | Maks. 20 epoch, learning rate 0,001                          |
| Fine-tuning         | Maks. 15 epoch, learning rate 0,00001                        |
| Layer fine-tuning   | 30 layer terakhir backbone, kecuali BatchNormalization       |
| Classification head | Global Average Pooling, Dropout 0,30, Dense softmax 10 kelas |
| Augmentasi          | Rotasi, translasi, zoom, horizontal flip (hanya training)    |

### 4. Evaluasi lanjutan dan finalisasi

Buka `Tipat_Tahap_3_4_Evaluasi_dan_Finalisasi.ipynb` setelah checkpoint, hasil training, dan split tersedia. Notebook melakukan evaluasi ulang, analisis kesalahan prediksi, audit SHA-256 lintas split, perbandingan transfer learning dan fine-tuning pada validation set, serta ekspor paket model untuk API. Bagian grafik history tambahan memerlukan `training_histories.json` jika tersedia; bagian uji foto eksternal memerlukan `Foto_Tipat_Baru/` dan label aktual untuk menghitung akurasi.

## Hasil eksperimen tercatat

Hasil berikut berasal dari notebook perbandingan terbaru, pada 97 citra test.

| Model          | Accuracy | Precision macro | Recall macro | F1 macro | Test loss |
| -------------- | -------: | --------------: | -----------: | -------: | --------: |
| MobileNetV2    |   93,81% |          94,39% |       94,08% |   94,03% |    0,1724 |
| EfficientNetB0 |   96,91% |          97,46% |       97,35% |   97,30% |    0,1002 |
| ResNet50       |   95,88% |          96,55% |       96,24% |   96,23% |    0,1440 |

EfficientNetB0 dipilih untuk implementasi API. Hasil evaluasi ulang pada notebook finalisasi dapat berbeda karena pipeline pembacaan gambar berbeda; tabel ini tidak mencampurkan kedua prosedur evaluasi.

**Keterbatasan:** notebook finalisasi mencatat tujuh kelompok file identik (SHA-256) yang ditemukan lintas split. Pembagian per file belum menjamin pemisahan berdasarkan objek atau sesi foto. Karena itu, metrik tersebut adalah hasil eksperimen yang tercatat, bukan klaim generalisasi bebas data leakage. Deduplikasi sebelum split dan evaluasi ulang pada test set independen disarankan.

## Menjalankan FastAPI (tanpa training ulang)

Pastikan `Tipat_API_Package/` berisi `tipat_model.keras`, `class_names.json`, dan `metadata.json`. Ketiganya harus berasal dari ekspor model yang sama. Paket model dapat digunakan tanpa dataset training atau checkpoint lain.

Dari root repository, buka terminal baru. Jika environment training masih aktif, jalankan `deactivate` terlebih dahulu.

```powershell
cd .\Tipat_FastAPI_Postman
python -m venv tipat_api_keras3
.\tipat_api_keras3\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import tensorflow as tf; import keras; print(tf.__version__, keras.__version__)"
python -c "import tensorflow as tf; m=tf.keras.models.load_model('../Tipat_API_Package/tipat_model.keras', compile=False); print(m.output_shape)"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Output shape yang diharapkan: `(None, 10)`. Setelah instalasi pertama, cukup masuk ke folder API, aktifkan `tipat_api_keras3`, dan jalankan perintah Uvicorn di atas. Biarkan terminal terbuka; tekan Ctrl+C untuk menghentikan server.

Jangan gunakan environment lama TensorFlow/Keras 2.15 untuk model yang disimpan dengan Keras 3.15.1. Jika lokasi paket model berbeda, atur `$env:TIPAT_MODEL_DIR` ke lokasi folder model sebelum menjalankan server.

## Endpoint dan pengujian Postman

| Method | Endpoint     | Keterangan                                     |
| ------ | ------------ | ---------------------------------------------- |
| GET    | `/health`  | Status model, arsitektur, jumlah kelas         |
| POST   | `/predict` | Klasifikasi satu gambar melalui field `file` |
| GET    | `/docs`    | Dokumentasi interaktif Swagger UI              |

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health
- Prediction: http://127.0.0.1:8000/predict

Buka Postman Desktop dan impor `Tipat_Postman_Collection.json`. Untuk pengujian prediksi, pilih POST, masukkan URL `/predict`, pilih **Body → form-data**, masukkan key `file` bertipe File, pilih gambar JPG/PNG/WEBP maksimal 10 MB, lalu tekan Send. Biarkan Postman membuat header multipart secara otomatis. Hasil yang diharapkan adalah HTTP 200 dan JSON berisi `filename`, `predicted_class`, `class_index`, `confidence`, `model`, serta `probabilities` untuk semua kelas. Nilai confidence adalah skor softmax, bukan jaminan prediksi benar.

Pengujian alternatif di PowerShell (ganti lokasi gambar):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@C:\path\foto.jpg;type=image/jpeg"
```

API menolak content type yang tidak didukung (415), file kosong/rusak (400), atau file melebihi 10 MB (413). Pengujian Postman memeriksa integrasi API, bukan mengukur akurasi model.

## Catatan reproduksibilitas dan publikasi

- Dependensi TensorFlow/Keras dipatok pada versi eksperimen. Rentang versi paket lainnya disusun dari import notebook dan kode API, bukan hasil `pip freeze` dari komputer pengembang. Untuk reproduksi versi lengkap, catat hasil `python -m pip freeze` pada masing-masing environment yang telah berhasil dijalankan.
- Virtual environment, cache, dataset lokal, split, dan checkpoint training besar tidak disertakan secara default. Sertakan kode, notebook, metadata, CSV evaluasi, serta paket model API yang ukurannya sesuai batas GitHub.
- Periksa izin distribusi foto dari internet sebelum membagikan data. Lengkapi tautan unduhan data dan checkpoint yang sah jika tidak dimasukkan ke repository.
- Lengkapi identitas anggota kelompok sesuai kebutuhan pengumpulan tugas.

**Hasil model terbaik disimpan**

[drive.google.com/drive/folders/1esEYEttN_QTPOKtqmydjV00tmGHXcDiC?usp=sharing](https://drive.google.com/drive/folders/1esEYEttN_QTPOKtqmydjV00tmGHXcDiC?usp=sharing)
