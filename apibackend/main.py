from fastapi import FastAPI, UploadFile, File
import uvicorn
import librosa
import numpy as np
from keras.models import load_model
import os

# Transformer özel katmanlar
from keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense

# ==========================
# FastAPI App
# ==========================
app = FastAPI(title="🎤 Ses Duygu Analizi API")

# ==========================
# Modelleri Yükle
# ==========================
MODELS = {}

def load_models():
    global MODELS
    try:
        MODELS["CNN"] = load_model("CNN_model.h5")
        MODELS["LSTM"] = load_model("lstm_model.h5")
        MODELS["GRU"] = load_model("gru_model_best.h5")
        MODELS["CNN_LSTM"] = load_model("cnn_lstm_model.h5")
        MODELS["CNN_GRU"] = load_model("cnn_gru_best_model.h5")
        MODELS["RNN"] = load_model("rnn_model_best.h5")

        # Transformer özel katmanlarla yükleniyor
        MODELS["Transformer"] = load_model(
            "transformer_model.h5",
            custom_objects={
                "MultiHeadAttention": MultiHeadAttention,
                "LayerNormalization": LayerNormalization,
                "Dropout": Dropout,
                "Dense": Dense,
            },
        )
        print("✅ Tüm modeller başarıyla yüklendi.")
    except Exception as e:
        print(f"⚠️ Transformer yüklenemedi: {e}")
        print("➡️ Diğer modeller kullanılabilir durumda.")

# Başlangıçta yükle
load_models()

# ==========================
# Etiketler
# ==========================
LABELS = [
    "nötr",       # neutral
    "sakin",      # calm
    "mutlu",      # happy
    "üzgün",      # sad
    "kızgın",     # angry
    "korkmuş",    # fearful
    "tiksinmiş",  # disgust
    "şaşkın"      # surprised
]


# ==========================
# Özellik çıkarma
# ==========================
def extract_features(file_path, max_pad_len=174):
    audio, sample_rate = librosa.load(
        file_path, res_type="kaiser_fast", duration=3, sr=16000, offset=0.5
    )
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)

    # Pad işlemi
    pad_width = max_pad_len - mfccs.shape[1]
    if pad_width > 0:
        mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode="constant")
    else:
        mfccs = mfccs[:, :max_pad_len]

    # 🔥 Transpose: (40,174) → (174,40)
    mfccs = mfccs.T

    return mfccs  # (174,40)

# ==========================
# Root endpoint
# ==========================
@app.get("/")
async def root():
    return {
        "message": "🎶 Ses Duygu Analizi API çalışıyor.",
        "usage": "👉 /docs adresinden ses dosyası yükleyip test edebilirsiniz.",
        "models": list(MODELS.keys()),
    }

# ==========================
# Ses Yükleme endpoint
# ==========================
@app.post("/upload_audio")
async def upload_audio(file: UploadFile = File(...)):
    # Dosyayı kaydet
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # Özellik çıkar
    features = extract_features(file_path)   # (174, 40)

    results = []
    for model_name, model in MODELS.items():
        try:
            x = features.copy()

            # 🔥 Modele göre reshape
            if model_name in ["CNN", "CNN_LSTM", "CNN_GRU"]:
                x = np.expand_dims(x, axis=0)    # (1,174,40)
                x = np.expand_dims(x, axis=-1)   # (1,174,40,1)
            else:
                x = np.expand_dims(x, axis=0)    # (1,174,40)

            # Tahmin
            prediction = model.predict(x)
            predicted_label = LABELS[np.argmax(prediction)]
            confidence = float(np.max(prediction))

            results.append({
                "model": model_name,
                "prediction": predicted_label,
                "confidence": confidence
            })
        except Exception as e:
            results.append({
                "model": model_name,
                "error": str(e)
            })

    # Geçici dosyayı sil
    os.remove(file_path)

    return {"results": results}

# ==========================
# Server başlat
# ==========================
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
