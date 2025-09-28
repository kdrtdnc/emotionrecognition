from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydub import AudioSegment
import uvicorn
import librosa
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense
import os
import pickle
import logging
from typing import Optional, Dict, Any
import uuid

# 🔹 ffmpeg yolunu tanıt
AudioSegment.converter = r"C:\ffmpeg\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe"

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================
# FastAPI App
# ==========================
app = FastAPI(
    title="🎤 RAVDESS Emotion Recognition API",
    description="Ses tabanlı duygu tanıma API'si - RAVDESS veri seti ile eğitilmiş modeller",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# Global Variables
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS = {}
LABEL_ENCODER = None

LABELS = [
    "Nötr", "Sakin", "Mutlu", "Üzgün",
    "Kızgın", "Korkmuş", "Tiksinmiş", "Şaşkın"
]

MODEL_ACCURACY: Dict[str, float] = {
    "CNN": 0.86,
    "LSTM": 0.83,
    "GRU": 0.85,
    "RNN": 0.78,
    "CNN_LSTM": 0.88,
    "CNN_GRU": 0.89
}

MODEL_LABEL_MAPPINGS = {k: LABELS for k in MODEL_ACCURACY.keys()}
MODEL_LABEL_MAPPINGS["Transformer"] = LABELS

# ==========================
# Model Loading Functions
# ==========================
def load_label_encoder():
    global LABEL_ENCODER
    encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")
    if os.path.exists(encoder_path):
        try:
            with open(encoder_path, 'rb') as f:
                LABEL_ENCODER = pickle.load(f)
            logger.info(f"✅ Label encoder loaded from {encoder_path}")
            logger.info(f"   Classes: {LABEL_ENCODER.classes_}")
            return True
        except Exception as e:
            logger.warning(f"⚠️ Could not load label encoder: {e}")
    else:
        logger.info(f"ℹ️ No label encoder found at {encoder_path}")
    return False


def try_load_model(model_name: str, model_path: str) -> Optional[Any]:
    try:
        logger.info(f"🔎 Trying to load {model_name} from: {model_path}")
        custom_objects = {
            "MultiHeadAttention": MultiHeadAttention,
            "LayerNormalization": LayerNormalization,
            "Dropout": Dropout,
            "Dense": Dense,
        }
        model = load_model(model_path, custom_objects=custom_objects, compile=False)
        output_shape = getattr(model, 'output_shape', None)
        if isinstance(output_shape, list):
            output_shape = output_shape[0]
        if output_shape is None:
            logger.warning(f"⚠️ {model_name}: output_shape unknown")
            return None
        logger.info(f"✅ {model_name} loaded successfully")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to load {model_name} from {model_path}: {str(e)}")
        return None
    

@app.on_event("startup")
async def startup_event():
    logger.info("🚀 Starting RAVDESS Emotion Recognition API")
    load_label_encoder()

    # Model dosyası kontrolü
    cnn_model_path = os.path.join(BASE_DIR, "cnn_lstm_model.h5")
    if not os.path.exists(cnn_model_path):
        logger.error(f"❌ Model dosyası bulunamadı: {cnn_model_path}")

    if not load_all_models():
        logger.error("❌ No models could be loaded!")
    else:
        logger.info("✅ API ready for predictions")



def load_all_models():
    global MODELS
    model_files = {
        "CNN_LSTM": os.path.join(BASE_DIR, "cnn_lstm_model.h5")
    }
    loaded_count = 0
    for model_name, filename in model_files.items():
        if os.path.exists(filename):
            model = try_load_model(model_name, filename)
            if model:
                MODELS[model_name] = model
                loaded_count += 1
            else:
                logger.error(f"❌ {model_name} failed to load")
        else:
            logger.warning(f"⚠️ Model file not found: {filename}")
    logger.info(f"📊 Loaded {loaded_count}/{len(model_files)} models")
    return loaded_count > 0

# ==========================
# Audio Processing Functions
# ==========================
def extract_features(file_path: str, max_pad_len: int = 165) -> np.ndarray:
    def normalize_features(mfccs: np.ndarray) -> np.ndarray:
        mean = np.mean(mfccs, axis=1, keepdims=True)
        std = np.std(mfccs, axis=1, keepdims=True) + 1e-6
        return (mfccs - mean) / std

    def pad_and_transpose(mfccs: np.ndarray) -> np.ndarray:
        pad_width = max_pad_len - mfccs.shape[1]
        if pad_width > 0:
            mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)), mode="constant")
        else:
            mfccs = mfccs[:, :max_pad_len]
        return mfccs.T

    try:
        audio, sr = librosa.load(file_path, sr=22050, mono=True)
        audio, _ = librosa.effects.trim(audio, top_db=30)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40, n_fft=2048, hop_length=512)
        mfccs = normalize_features(mfccs)
        return pad_and_transpose(mfccs)
    except Exception as e:
        logger.warning(f"⚠️ Librosa failed, trying pydub: {e}")

    try:
        root, ext = os.path.splitext(file_path)
        if ext.lower() != '.wav':
            wav_path = root + "_converted.wav"
            AudioSegment.from_file(file_path).set_frame_rate(16000).set_channels(1).export(wav_path, format="wav")
            audio, sr = librosa.load(wav_path, sr=22050, mono=True)
            audio, _ = librosa.effects.trim(audio, top_db=30)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40, n_fft=2048, hop_length=512)
            mfccs = normalize_features(mfccs)
            result = pad_and_transpose(mfccs)
            os.remove(wav_path)
            return result
        else:
            logger.error("WAV file but librosa failed")
            return np.zeros((max_pad_len, 40))
    except Exception as e:
        logger.error(f"❌ Audio processing failed: {e}")
        return np.zeros((max_pad_len, 40))



def preprocess_for_model(model: Any, features: np.ndarray, model_name: str) -> np.ndarray:
    try:
        input_shape = getattr(model, 'input_shape', None)
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        rank = len(input_shape) if input_shape else 3

        if rank == 4:
            return np.expand_dims(np.expand_dims(features, axis=0), axis=-1)
        elif rank == 3:
            if len(input_shape) >= 2 and input_shape[1] == 40 and input_shape[2] == 1:
                return features.mean(axis=0).reshape(1, 40, 1)
            else:
                return np.expand_dims(features, axis=0)
        elif rank == 2:
            return features.mean(axis=0).reshape(1, -1)
        else:
            return np.expand_dims(features, axis=0)
    except Exception as e:
        logger.error(f"❌ Preprocessing failed for {model_name}: {e}")
        return np.expand_dims(features, axis=0)

# ==========================
# API Endpoints
# ==========================
@app.on_event("startup")
async def startup_event():
    logger.info("🚀 Starting RAVDESS Emotion Recognition API")
    load_label_encoder()
    if not load_all_models():
        logger.error("❌ No models could be loaded!")
    else:
        logger.info("✅ API ready for predictions")


@app.get("/")
async def root():
    return {
        "message": "🎤 RAVDESS Emotion Recognition API",
        "version": "1.0.0",
        "status": "running",
        "loaded_models": list(MODELS.keys()),
        "total_models": len(MODELS)
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": len(MODELS),
        "available_models": list(MODELS.keys())
    }


@app.get("/models")
async def list_models():
    return {
        "loaded_models": [
            {
                "name": name,
                "input_shape": str(getattr(model, 'input_shape', None)),
                "output_shape": str(getattr(model, 'output_shape', None)),
                "status": "loaded"
            }
            for name, model in MODELS.items()
        ],
        "total_count": len(MODELS)
    }


@app.post("/upload_audio")
async def predict_emotion(file: UploadFile = File(...), model: Optional[str] = Query(default="CNN_LSTM")):
    if not MODELS:
        raise HTTPException(status_code=503, detail="No models loaded")

    file_path = os.path.join(BASE_DIR, f"temp_{uuid.uuid4().hex}_{file.filename}")
    with open(file_path, "wb") as f:
        f.write(await file.read())

    try:
        features = extract_features(file_path)

        models_to_run = {model: MODELS[model]} if model in MODELS else {"CNN_LSTM": MODELS.get("CNN_LSTM")}
        if not models_to_run:
            raise HTTPException(status_code=404, detail="Model not found")

        results = []
        for model_name, model_obj in models_to_run.items():
            try:
                x = preprocess_for_model(model_obj, features, model_name)
                prediction = model_obj.predict(x, verbose=0)
                pred_idx = int(np.argmax(prediction))
                confidence = float(np.max(prediction))
                labels = MODEL_LABEL_MAPPINGS.get(model_name, LABELS)
                predicted_emotion = labels[pred_idx] if pred_idx < len(labels) else "Bilinmiyor"

                results.append({
                    "model": model_name,
                    "prediction": predicted_emotion,
                    "confidence": confidence,
                    "all_scores": prediction[0].tolist()
                })
            except Exception as e:
                results.append({
                    "model": model_name,
                    "error": str(e),
                    "prediction": None,
                    "confidence": 0.0
                })

        valid_results = [r for r in results if "error" not in r]
        top_prediction = (
            max(valid_results, key=lambda r: MODEL_ACCURACY.get(r["model"], r["confidence"]))
            if valid_results else None
        )

        return {
            "success": True,
            "results": results,
            "top_prediction": top_prediction,
            "total_models": len(results),
            "successful_predictions": len(valid_results)
        }

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@app.post("/predict")
async def predict_single(file: UploadFile = File(...), model_file: Optional[str] = Query(default="cnn_lstm_model.h5")):
    temp_path = os.path.join(BASE_DIR, f"temp_{uuid.uuid4().hex}_{file.filename}")
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    try:
        features = extract_features(temp_path)
        model_path = os.path.join(BASE_DIR, model_file)
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail=f"Model file not found: {model_file}")

        model = load_model(
            model_path,
            custom_objects={
                "MultiHeadAttention": MultiHeadAttention,
                "LayerNormalization": LayerNormalization,
                "Dropout": Dropout,
                "Dense": Dense
            },
            compile=False
        )

        x = preprocess_for_model(model, features, model_file)
        prediction = model.predict(x, verbose=0)
        pred_idx = int(np.argmax(prediction))
        confidence = float(np.max(prediction))
        predicted_emotion = LABELS[pred_idx] if pred_idx < len(LABELS) else "Bilinmiyor"

        return {
            "success": True,
            "model_file": model_file,
            "prediction": predicted_emotion,
            "confidence": confidence,
            "all_scores": prediction[0].tolist()
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/test-audio")
async def test_audio(file: UploadFile = File(...)):
    temp_path = os.path.join(BASE_DIR, f"temp_{uuid.uuid4().hex}_{file.filename}")
    with open(temp_path, "wb") as f:
        f.write(await file.read())
    try:
        features = extract_features(temp_path)
        return {"features_shape": features.shape}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ==========================
# Main
# ==========================
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True, log_level="info")
