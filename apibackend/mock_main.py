from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
import os
import logging
import random

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================
# FastAPI App
# ==========================
app = FastAPI(
    title="🎤 Mock Emotion Recognition API",
    description="Mock duygu tanıma API'si - test için",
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

# Turkish emotion labels
LABELS = [
    "Nötr", "Sakin", "Mutlu", "Üzgün", 
    "Kızgın", "Korkmuş", "Tiksinmiş", "Şaşkın"
]

# ==========================
# Mock Functions
# ==========================

def mock_extract_features(file_path: str) -> np.ndarray:
    """Mock feature extraction"""
    logger.info(f"🎵 Mock extracting features from: {file_path}")
    
    # Return random features
    features = np.random.random((174, 40))
    logger.info(f"✅ Mock features: {features.shape}")
    return features

def mock_predict_emotion(features: np.ndarray) -> dict:
    """Mock emotion prediction"""
    logger.info("🤖 Mock predicting emotion...")
    
    # Generate random prediction
    scores = np.random.random(8)
    scores = scores / np.sum(scores)  # Normalize to probabilities
    
    pred_idx = int(np.argmax(scores))
    confidence = float(np.max(scores))
    predicted_emotion = LABELS[pred_idx]
    
    logger.info(f"🎯 Mock predicted: {predicted_emotion} ({confidence:.3f})")
    
    return {
        "emotion": predicted_emotion,
        "confidence": confidence,
        "all_scores": scores.tolist(),
        "model": "Mock"
    }

# ==========================
# API Endpoints
# ==========================

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    logger.info("🚀 Starting Mock Emotion Recognition API")
    logger.info("✅ API ready for mock predictions")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "🎤 Mock Emotion Recognition API",
        "version": "1.0.0",
        "status": "running",
        "mode": "mock"
    }

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy",
        "mode": "mock"
    }

@app.get("/models")
async def list_models():
    """List models"""
    return {
        "loaded_models": [
            {
                "name": "Mock",
                "input_shape": "(1, 174, 40, 1)",
                "output_shape": "(1, 8)",
                "status": "loaded"
            }
        ],
        "total_count": 1
    }

@app.post("/upload_audio")
async def predict_emotion(file: UploadFile = File(...)):
    """Predict emotion from audio"""
    
    logger.info(f"📁 Received file: {file.filename}")
    
    # Save uploaded file
    file_path = os.path.join(BASE_DIR, f"temp_{file.filename}")
    try:
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info(f"💾 File saved: {file_path}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to save file: {str(e)}")
    
    try:
        # Extract features (mock)
        features = mock_extract_features(file_path)
        
        # Predict emotion (mock)
        result = mock_predict_emotion(features)
        
        return {
            "success": True,
            "top_prediction": result,
            "results": [result],
            "total_models": 1,
            "successful_predictions": 1
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    finally:
        # Clean up temp file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info(f"🧹 Cleaned up: {file_path}")
            except:
                pass

# ==========================
# Main
# ==========================
if __name__ == "__main__":
    uvicorn.run(
        "mock_main:app",
        host="127.0.0.1",
        port=8002,
        reload=True,
        log_level="info"
    )






