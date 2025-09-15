from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import librosa
import numpy as np
from tensorflow.keras.models import load_model
import os
import pickle
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Query
from typing import Optional, Dict, Any, List
import logging

# Transformer custom objects
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense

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

# Turkish emotion labels in correct order
LABELS = [
    "Nötr", "Sakin", "Mutlu", "Üzgün", 
    "Kızgın", "Korkmuş", "Tiksinmiş", "Şaşkın"
]

# Model-specific label mappings (if needed)
MODEL_LABEL_MAPPINGS = {
    "CNN": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"],
    "CNN_GRU": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"],
    "CNN_LSTM": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"],
    "GRU": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"],
    "LSTM": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"],
    "RNN": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"],
    "Transformer": ["Kızgın", "Sakin", "Tiksinmiş", "Korkmuş", "Mutlu", "Nötr", "Üzgün", "Şaşkın"]
}

# ==========================
# Model Loading Functions
# ==========================

def load_label_encoder():
    """Load label encoder if exists"""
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
    """Safely load a model with error handling"""
    try:
        # Custom objects for transformer models
        custom_objects = {
                "MultiHeadAttention": MultiHeadAttention,
                "LayerNormalization": LayerNormalization,
                "Dropout": Dropout,
                "Dense": Dense,
        }
        
        model = load_model(model_path, custom_objects=custom_objects, compile=False)
        
        # Check output shape
        output_shape = getattr(model, 'output_shape', None)
        if isinstance(output_shape, list):
            output_shape = output_shape[0]
        
        if output_shape and len(output_shape) > 1:
            num_classes = output_shape[-1]
            if num_classes != 8:
                logger.warning(f"⚠️ {model_name}: Expected 8 classes, got {num_classes}")
                return None
        
        logger.info(f"✅ {model_name} loaded successfully")
        return model
        
    except Exception as e:
        logger.error(f"❌ Failed to load {model_name}: {str(e)}")
        return None

def load_all_models():
    """Load all available models"""
    global MODELS
    
    # All available models
    model_files = {
        "CNN": "CNN_model.h5",
        "LSTM": "lstm_model.h5",
        "GRU": "gru_model_best.h5",
        "RNN": "rnn_model_best.h5",
        "CNN_LSTM": "cnn_lstm_model.h5",
        "CNN_GRU": "cnn_gru_best_model.h5"
    }
    
    loaded_count = 0
    
    for model_name, filename in model_files.items():
        model_path = os.path.join(BASE_DIR, filename)
        if os.path.exists(model_path):
            logger.info(f"🔄 Loading {model_name}...")
            model = try_load_model(model_name, model_path)
            if model is not None:
                MODELS[model_name] = model
                loaded_count += 1
                logger.info(f"✅ {model_name} loaded successfully")
            else:
                logger.error(f"❌ {model_name} failed to load")
        else:
            logger.warning(f"⚠️ Model file not found: {filename}")
    
    logger.info(f"📊 Loaded {loaded_count}/{len(model_files)} models")
    return loaded_count > 0

# ==========================
# Audio Processing Functions
# ==========================

def extract_features(file_path: str, max_pad_len: int = 174) -> np.ndarray:
    """Extract MFCC features from audio file"""
    def normalize_features(mfccs: np.ndarray) -> np.ndarray:
        """Normalize MFCC features"""
        mean = np.mean(mfccs, axis=1, keepdims=True)
        std = np.std(mfccs, axis=1, keepdims=True) + 1e-6
        return (mfccs - mean) / std
    
    def pad_and_transpose(mfccs: np.ndarray) -> np.ndarray:
        """Pad or trim to max_pad_len and transpose"""
    pad_width = max_pad_len - mfccs.shape[1]
    if pad_width > 0:
        mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)), mode="constant")
    else:
        mfccs = mfccs[:, :max_pad_len]
        return mfccs.T  # (174, 40)
    
    logger.info(f"🎵 Extracting features from: {file_path}")
    
    # Try librosa first
    try:
        logger.info("🔍 Trying librosa...")
        audio, sample_rate = librosa.load(file_path, sr=16000, mono=True)
        logger.info(f"📊 Audio loaded: {len(audio)} samples, {sample_rate} Hz")
        
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        logger.info(f"📊 MFCC shape: {mfccs.shape}")
        
        mfccs = normalize_features(mfccs)
        result = pad_and_transpose(mfccs)
        logger.info(f"✅ Features extracted successfully: {result.shape}")
        return result
        
    except Exception as e:
        logger.warning(f"⚠️ Librosa failed: {e}")
    
    # Fallback: pydub + ffmpeg
    try:
        logger.info("🔍 Trying pydub fallback...")
        from pydub import AudioSegment
        
        # Convert to WAV if needed
        root, ext = os.path.splitext(file_path)
        if ext.lower() != '.wav':
            wav_path = root + "_converted.wav"
            logger.info(f"🔄 Converting to WAV: {wav_path}")
            AudioSegment.from_file(file_path).set_frame_rate(16000).set_channels(1).export(wav_path, format="wav")
            
            audio, sample_rate = librosa.load(wav_path, sr=16000, mono=True)
            logger.info(f"📊 Converted audio: {len(audio)} samples, {sample_rate} Hz")
            
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
            mfccs = normalize_features(mfccs)
            result = pad_and_transpose(mfccs)
            
            # Clean up converted file
            if os.path.exists(wav_path):
                os.remove(wav_path)
            
            logger.info(f"✅ Features extracted via pydub: {result.shape}")
            return result
        else:
            raise Exception("WAV file but librosa failed")
            
    except Exception as e:
        logger.error(f"❌ Audio processing failed: {e}")
        # Return zero features as fallback
        logger.warning("⚠️ Returning zero features as fallback")
        return np.zeros((174, 40))

def preprocess_for_model(model: Any, features: np.ndarray, model_name: str) -> np.ndarray:
    """Preprocess features based on model's expected input shape"""
    try:
        input_shape = getattr(model, 'input_shape', None)
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        
        logger.info(f"🔧 Preprocessing {model_name}: input_shape={input_shape}, features_shape={features.shape}")
        
        if input_shape is None:
            # Default: 3D input
            result = np.expand_dims(features, axis=0)
            logger.info(f"✅ {model_name}: Using default 3D input {result.shape}")
            return result
        
        try:
            rank = len(input_shape)
        except:
            rank = 3
        
        # Strategy based on input rank and shape
        if rank == 4:  # (None, T, F, C) - CNN models
            result = np.expand_dims(np.expand_dims(features, axis=0), axis=-1)
            logger.info(f"✅ {model_name}: Using 4D input {result.shape}")
            return result
        
        elif rank == 3:  # (None, T, F) or (None, F, C)
            if len(input_shape) >= 2 and input_shape[1] == 40 and input_shape[2] == 1:
                # Model expects (None, 40, 1) - average over time
                mean_features = features.mean(axis=0)
                result = mean_features.reshape(1, 40, 1)
                logger.info(f"✅ {model_name}: Using averaged input {result.shape}")
                return result
            else:
                # Model expects (None, T, F)
                result = np.expand_dims(features, axis=0)
                logger.info(f"✅ {model_name}: Using 3D input {result.shape}")
                return result
        
        elif rank == 2:  # (None, F)
            mean_features = features.mean(axis=0)
            result = mean_features.reshape(1, -1)
            logger.info(f"✅ {model_name}: Using 2D input {result.shape}")
            return result
        
        else:
            # Fallback
            result = np.expand_dims(features, axis=0)
            logger.info(f"✅ {model_name}: Using fallback input {result.shape}")
            return result
            
    except Exception as e:
        logger.error(f"❌ Preprocessing failed for {model_name}: {e}")
        # Fallback to 3D
        return np.expand_dims(features, axis=0)

# ==========================
# API Endpoints
# ==========================

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    logger.info("🚀 Starting RAVDESS Emotion Recognition API")
    
    # Load label encoder
    load_label_encoder()
    
    # Load models
    if not load_all_models():
        logger.error("❌ No models could be loaded!")
    else:
        logger.info("✅ API ready for predictions")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "🎤 RAVDESS Emotion Recognition API",
        "version": "1.0.0",
        "status": "running",
        "loaded_models": list(MODELS.keys()),
        "total_models": len(MODELS),
        "endpoints": {
            "predict": "/upload_audio",
            "models": "/models",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(MODELS),
        "available_models": list(MODELS.keys())
    }

@app.get("/models")
async def list_models():
    """List all loaded models with their shapes"""
    models_info = []
    
    for name, model in MODELS.items():
        input_shape = getattr(model, 'input_shape', None)
        output_shape = getattr(model, 'output_shape', None)
        
        models_info.append({
            "name": name,
            "input_shape": str(input_shape),
            "output_shape": str(output_shape),
            "status": "loaded"
        })
    
    return {
        "loaded_models": models_info,
        "total_count": len(models_info)
    }

@app.post("/upload_audio")
async def predict_emotion(
    file: UploadFile = File(...),
    model: Optional[str] = Query(default=None, description="Specific model to use (optional)")
):
    """Predict emotion from audio file"""
    
    if not MODELS:
        raise HTTPException(status_code=503, detail="No models loaded")
    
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
        features = extract_features(file_path)
        
        # Select models to run
        models_to_run = MODELS
        if model and model in MODELS:
            models_to_run = {model: MODELS[model]}
        elif model:
            raise HTTPException(status_code=404, detail=f"Model '{model}' not found")
        
        # Run predictions
    results = []
        for model_name, model_obj in models_to_run.items():
            try:
                logger.info(f"🔍 Processing {model_name}...")
                
                # Preprocess features
                x = preprocess_for_model(model_obj, features, model_name)
                logger.info(f"📊 {model_name} input shape: {x.shape}")
                
                # Get prediction
                prediction = model_obj.predict(x, verbose=0)
                logger.info(f"📈 {model_name} prediction shape: {prediction.shape}")
                logger.info(f"📈 {model_name} prediction values: {prediction[0] if len(prediction.shape) > 1 else prediction}")
                
                # Check for NaN or invalid values
                if np.isnan(prediction).any():
                    raise ValueError("Prediction contains NaN values")
                
                if np.isinf(prediction).any():
                    raise ValueError("Prediction contains infinite values")
                
                # Get predicted class and confidence
                pred_idx = int(np.argmax(prediction))
            confidence = float(np.max(prediction))
                
                logger.info(f"🎯 {model_name} predicted class: {pred_idx}, confidence: {confidence:.4f}")
                
                # Map to Turkish labels
                labels = MODEL_LABEL_MAPPINGS.get(model_name, LABELS)
                predicted_emotion = labels[pred_idx] if pred_idx < len(labels) else "Bilinmiyor"
                
                logger.info(f"✅ {model_name} final result: {predicted_emotion}")

            results.append({
                "model": model_name,
                    "prediction": predicted_emotion,
                    "confidence": confidence,
                    "all_scores": prediction[0].tolist() if len(prediction.shape) > 1 else prediction.tolist()
            })
                
        except Exception as e:
                logger.error(f"❌ {model_name} failed: {str(e)}")
            results.append({
                "model": model_name,
                    "error": str(e),
                    "prediction": None,
                    "confidence": 0.0
                })
        
        # Find best prediction
        valid_results = [r for r in results if "error" not in r]
        if valid_results:
            best_result = max(valid_results, key=lambda x: x["confidence"])
            top_prediction = {
                "emotion": best_result["prediction"],
                "confidence": best_result["confidence"],
                "model": best_result["model"]
            }
        else:
            top_prediction = None
        
        return {
            "success": True,
            "results": results,
            "top_prediction": top_prediction,
            "total_models": len(results),
            "successful_predictions": len(valid_results)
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
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )

 # git token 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



