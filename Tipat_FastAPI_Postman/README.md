# Tahap 5–6 — FastAPI & Postman Klasifikasi Tipat

API ini menggunakan **EfficientNetB0 fine-tuned** dari notebook `Tipat_Tahap_3_4_Evaluasi_dan_Finalisasi.ipynb`.

## 1. Struktur folder

```text
DEEP LEARNING/
├── Tipat_API_Package/
│   ├── tipat_model.keras
│   ├── class_names.json
│   └── metadata.json
└── proyek/
    ├── app.py
    ├── requirements.txt
    └── Tipat_Postman_Collection.json
```

Boleh juga menyimpan folder `Tipat_API_Package/` di dalam `proyek/`. File `app.py` memeriksa kedua lokasi. Bila lokasinya berbeda, atur environment variable `TIPAT_MODEL_DIR` ke folder paket model.

## 2. Instalasi Windows PowerShell

Gunakan Python 3.11 yang kompatibel dengan versi TensorFlow yang dipilih.

```powershell
cd "C:\Users\Ryan\Documents\JURNEY KAMPUS\S7\DEEP LEARNING\proyek"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Jika PowerShell menolak aktivasi, jalankan tanpa aktivasi:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Terminal harus tetap aktif selama pengujian. Periksa http://127.0.0.1:8000/docs dan http://127.0.0.1:8000/health.

## 3. Uji Postman

1. Buka Postman, klik **Import**, pilih `Tipat_Postman_Collection.json`.
2. Jalankan request **Health Check** (GET). Harus mendapat status HTTP 200 dan `status: ok`.
3. Jalankan **Predict Tipat** (POST). Buka tab **Body -> form-data**.
4. Pada field `file`, pilih tipe **File**, kemudian pilih gambar tipat JPG/PNG/WEBP dari komputermu.
5. Klik **Send**. Akan muncul `predicted_class`, `confidence` dan probabilitas 10 kelas.
6. Uji file non-gambar pada endpoint yang sama dan simpan screenshot error untuk dokumentasi.

**Penting**: nama field POST harus persis `file`, bukan `image` atau `gambar`.

## 4. Endpoint

- `GET /health`: verifikasi model dimuat.
- `POST /predict`: menerima 1 gambar via multipart/form-data field `file`.
- `GET /docs`: dokumentasi Swagger dari FastAPI.

## 5. Preprocessing

Menyalin notebook Tahap 3–4: PIL `convert('RGB')`, `resize((224,224))`, konversi `float32`, lalu `tf.keras.applications.efficientnet.preprocess_input` (pass-through untuk EfficientNetB0 Keras ini). **Jangan menambahkan pembagian 255**, karena tidak digunakan saat training.

## 6. Catatan ilmiah

Pengujian Postman memeriksa **fungsi integrasi API**, bukan mengukur akurasi model. Hasil akurasi tetap berasal dari evaluation notebook dengan label ground truth. Sebelum mengklaim performa final, tangani risiko duplikasi train/validation/test dan selisih pengukuran evaluasi ResNet50 yang ditemukan sebelumnya.
