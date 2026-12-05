"""API klasifikasi Tipat Upakara Bali menggunakan model final dari notebook Tahap 3-4."""
from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
# Bisa berada di sibling folder API, atau di dalam folder API jika disalin pengguna.
CANDIDATE_DIRS = [
    Path(os.environ["TIPAT_MODEL_DIR"]).expanduser().resolve()
    if os.environ.get("TIPAT_MODEL_DIR") else None,
    BASE_DIR / "Tipat_API_Package",
    BASE_DIR.parent / "Tipat_API_Package",
]
MODEL_DIR = next((d for d in CANDIDATE_DIRS if d and (d / "tipat_model.keras").is_file()), None)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 25_000_000

model = None
class_names = []
architecture = "EfficientNetB0"
image_size = (224, 224)


def preprocess_image(blob: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(blob)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(status_code=415, detail="Gunakan JPG, PNG, atau WEBP.")
            # Sama persis dengan notebook: RGB -> resize(224,224) -> float32
            # EfficientNetB0 preprocess_input versi tf.keras adalah pass-through.
            resized = image.convert("RGB").resize(image_size)
            arr = np.asarray(resized, dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="File gambar rusak atau tidak dapat dibaca.") from exc
    return tf.keras.applications.efficientnet.preprocess_input(arr[None, ...])


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, class_names, architecture, image_size
    if MODEL_DIR is None:
        raise RuntimeError(
            "Folder Tipat_API_Package tidak ditemukan. "
            "Letakkan di samping folder API, atau atur TIPAT_MODEL_DIR."
        )
    class_file = MODEL_DIR / "class_names.json"
    meta_file = MODEL_DIR / "metadata.json"
    if not class_file.is_file() or not meta_file.is_file():
        raise RuntimeError("class_names.json / metadata.json belum tersedia di paket model")
    class_names = json.loads(class_file.read_text(encoding="utf-8"))
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    architecture = metadata.get("architecture", "EfficientNetB0")
    image_size = tuple(metadata.get("image_size", [224, 224]))
    if architecture != "EfficientNetB0":
        raise RuntimeError(f"API ini khusus EfficientNetB0, bukan {architecture}")
    model = tf.keras.models.load_model(MODEL_DIR / "tipat_model.keras", compile=False)
    if int(model.output_shape[-1]) != len(class_names):
        raise RuntimeError("Jumlah kelas pada output model tidak cocok dengan class_names.json")
    yield
    model = None


app = FastAPI(title="Tipat Classification API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": architecture, "classes": len(class_names)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum tersedia")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Content-Type harus image/jpeg, image/png, atau image/webp")
    blob = await file.read(MAX_UPLOAD_BYTES + 1)
    if not blob:
        raise HTTPException(status_code=400, detail="File kosong")
    if len(blob) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maksimal 10 MB per gambar")
    x = preprocess_image(blob)
    probabilities = model.predict(x, verbose=0)[0]
    class_index = int(np.argmax(probabilities))
    return {
        "filename": file.filename,
        "predicted_class": class_names[class_index],
        "class_index": class_index,
        "confidence": round(float(probabilities[class_index]), 6),
        "model": architecture,
        "probabilities": {name: round(float(p), 6) for name, p in zip(class_names, probabilities)},
    }
