from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================
# FastAPI App
# ==========================
app = FastAPI(
    title="🎤 Simple Emotion Recognition API",
    description="Basit duygu tanıma API'si",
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
MODEL_LOADED = False

# Turkish emotion labels
LABELS = [
    "Nötr", "Sakin", "Mutlu", "Üzgün", 
    "Kızgın", "Korkmuş", "Tiksinmiş", "Şaşkın"
]

# ==========================
# Model Loading
# ==========================

def load_cnn_model():
    """Load only CNN model"""
    global MODEL_LOADED
    try:
        from tensorflow.keras.models import load_model
        
        model_path = os.path.join(BASE_DIR, "CNN_model.h5")
        if not os.path.exists(model_path):
            logger.error(f"❌ CNN model not found: {model_path}")
            return False
        
        logger.info("🔄 Loading CNN model...")
        model = load_model(model_path, compile=False)
        
        # Store model globally
        app.state.cnn_model = model
        MODEL_LOADED = True
        
        logger.info("✅ CNN model loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to load CNN model: {e}")
        return False

# ==========================
# Audio Processing
# ==========================

def extract_features_simple(file_path: str) -> np.ndarray:
    """Simple feature extraction"""
    try:
        import librosa
        
        # Load audio
        audio, sample_rate = librosa.load(file_path, sr=16000, mono=True)
        logger.info(f"📊 Audio loaded: {len(audio)} samples, {sample_rate} Hz")
        
        # Extract MFCC
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        logger.info(f"📊 MFCC shape: {mfccs.shape}")
        
        # Normalize
        mean = np.mean(mfccs, axis=1, keepdims=True)
        std = np.std(mfccs, axis=1, keepdims=True) + 1e-6
        mfccs = (mfccs - mean) / std
        
        # Pad or trim to 174
        max_pad_len = 174
        pad_width = max_pad_len - mfccs.shape[1]
        if pad_width > 0:
            mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)), mode="constant")
        else:
            mfccs = mfccs[:, :max_pad_len]
        
        # Transpose to (174, 40)
        features = mfccs.T
        logger.info(f"✅ Features extracted: {features.shape}")
        
        return features
        
    except Exception as e:
        logger.error(f"❌ Feature extraction failed: {e}")
        return np.zeros((174, 40))

def predict_emotion_simple(features: np.ndarray) -> dict:
    """Simple emotion prediction"""
    try:
        if not MODEL_LOADED or not hasattr(app.state, 'cnn_model'):
            raise Exception("Model not loaded")
        
        model = app.state.cnn_model
        
        # Preprocess for CNN (4D input)
        x = np.expand_dims(np.expand_dims(features, axis=0), axis=-1)
        logger.info(f"📊 Input shape: {x.shape}")
        
        # Predict
        prediction = model.predict(x, verbose=0)
        logger.info(f"📈 Prediction shape: {prediction.shape}")
        logger.info(f"📈 Prediction values: {prediction[0]}")
        
        # Get results
        pred_idx = int(np.argmax(prediction))
        confidence = float(np.max(prediction))
        predicted_emotion = LABELS[pred_idx] if pred_idx < len(LABELS) else "Bilinmiyor"
        
        logger.info(f"🎯 Predicted: {predicted_emotion} ({confidence:.3f})")
        
        return {
            "emotion": predicted_emotion,
            "confidence": confidence,
            "all_scores": prediction[0].tolist(),
            "model": "CNN"
        }
        
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        return {
            "emotion": "Hata",
            "confidence": 0.0,
            "all_scores": [0.0] * 8,
            "model": "CNN",
            "error": str(e)
        }

# ==========================
# API Endpoints
# ==========================

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    logger.info("🚀 Starting Simple Emotion Recognition API")
    
    if load_cnn_model():
        logger.info("✅ API ready for predictions")
    else:
        logger.error("❌ API started but no models loaded")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "🎤 Simple Emotion Recognition API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": MODEL_LOADED
    }

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy" if MODEL_LOADED else "unhealthy",
        "model_loaded": MODEL_LOADED
    }

@app.post("/upload_audio")
async def predict_emotion(file: UploadFile = File(...)):
    """Predict emotion from audio"""
    
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Save uploaded file
    file_path = os.path.join(BASE_DIR, f"temp_{file.filename}")
    try:
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to save file: {str(e)}")
    
    try:
        # Extract features
        features = extract_features_simple(file_path)
        
        # Predict emotion
        result = predict_emotion_simple(features)
        
        return {
            "success": True,
            "top_prediction": result,
            "results": [result]
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    finally:
        # Clean up temp file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except:
                pass

# ==========================
# Main
# ==========================
if __name__ == "__main__":
    uvicorn.run(
        "simple_main:app",
        host="127.0.0.1",
        port=8001,
        reload=True,
        log_level="info"
    )
