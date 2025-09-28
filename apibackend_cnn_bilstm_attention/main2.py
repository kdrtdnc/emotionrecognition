# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import librosa
import numpy as np
from tensorflow.keras.models import load_model
import logging

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

app = FastAPI(title="Emotion Recognition API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Geliştirme için, prod’da domain belirt
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model yükle
model_path =r"C:\Users\kdrt2\OneDrive\Masaüstü\emotion-recognition-app\apibackend_cnn_bilstm_attention\cnn_bilstm_attention_model.h5"
model = load_model(model_path)
logger.info("✅ Model başarıyla yüklendi")

# Etiketler (varsa encoder yükle, yoksa default)
labels = ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprise"]

# Özellik çıkarıcı
from io import BytesIO

from io import BytesIO

def extract_features(file) -> np.ndarray:
    file.seek(0)  # dosya başına git
    y, sr = librosa.load(BytesIO(file.read()), sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc = mfcc.T

    # Model 165 frame bekliyor
    if mfcc.shape[0] < 165:
        pad_width = 165 - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode='constant')
    else:
        mfcc = mfcc[:165, :]

    return mfcc[np.newaxis, :, :]



# Predict endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        features = extract_features(file.file)
        preds = model.predict(features, verbose=0)
        predicted_index = np.argmax(preds, axis=1)[0]
        predicted_label = labels[predicted_index]
        confidence = float(np.max(preds))
        return {"label": predicted_label, "confidence": confidence}
    except Exception as e:
        logger.exception("Tahmin sırasında hata oluştu")
        raise HTTPException(status_code=500, detail=str(e))

# Main
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8004, reload=True)
