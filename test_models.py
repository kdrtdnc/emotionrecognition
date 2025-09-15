#!/usr/bin/env python3
"""
RAVDESS Model Test Script
Tests all .h5 models and their input/output shapes with different preprocessing strategies
"""

import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense
import warnings
warnings.filterwarnings('ignore')

def create_test_audio():
    """Create a test audio file for testing"""
    test_file = "test_sample.wav"
    if os.path.exists(test_file):
        return test_file
        
    print(f"🎵 Creating test audio: {test_file}")
    
    # Generate a simple test tone with some variation
    duration = 3.0
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create a simple sine wave with some variation
    frequency = 440  # A4 note
    audio = np.sin(2 * np.pi * frequency * t) * 0.3
    
    # Add some noise to make it more realistic
    noise = np.random.normal(0, 0.1, len(audio))
    audio = audio + noise
    
    # Normalize
    audio = audio / np.max(np.abs(audio))
    
    # Save as WAV
    import soundfile as sf
    sf.write(test_file, audio, sample_rate)
    print(f"✅ Created {test_file}")
    
    return test_file

def extract_features(file_path, max_pad_len=174):
    """Extract MFCC features from audio file"""
    try:
        audio, sample_rate = librosa.load(file_path, sr=16000, mono=True)
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        
        # Normalize features
        mean = np.mean(mfccs, axis=1, keepdims=True)
        std = np.std(mfccs, axis=1, keepdims=True) + 1e-6
        mfccs = (mfccs - mean) / std
        
        # Pad or trim to max_pad_len
        pad_width = max_pad_len - mfccs.shape[1]
        if pad_width > 0:
            mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)), mode="constant")
        else:
            mfccs = mfccs[:, :max_pad_len]
            
        return mfccs.T  # (174, 40)
    except Exception as e:
        print(f"❌ Feature extraction failed: {e}")
        return np.zeros((174, 40))

def test_model_loading():
    """Test loading all .h5 models and print their shapes"""
    models_dir = "apibackend"
    model_files = {
        "CNN": "CNN_model.h5",
        "CNN_GRU": "cnn_gru_best_model.h5", 
        "CNN_LSTM": "cnn_lstm_model.h5",
        "GRU": "gru_model_best.h5",
        "LSTM": "lstm_model.h5",
        "RNN": "rnn_model_best.h5",
        "Transformer": "transformer_model.h5"
    }
    
    print("🔍 Testing Model Loading and Shapes")
    print("=" * 60)
    
    loaded_models = {}
    
    for model_name, filename in model_files.items():
        model_path = os.path.join(models_dir, filename)
        if not os.path.exists(model_path):
            print(f"❌ {model_name}: File not found ({filename})")
            continue
            
        try:
            # Custom objects for transformer models
            custom_objects = {
                "MultiHeadAttention": MultiHeadAttention,
                "LayerNormalization": LayerNormalization,
                "Dropout": Dropout,
                "Dense": Dense,
            }
            
            model = load_model(model_path, custom_objects=custom_objects, compile=False)
            
            input_shape = getattr(model, 'input_shape', None)
            output_shape = getattr(model, 'output_shape', None)
            
            # Get model summary info
            total_params = model.count_params()
            num_layers = len(model.layers)
            
            print(f"✅ {model_name}")
            print(f"   File: {filename}")
            print(f"   Input Shape:  {input_shape}")
            print(f"   Output Shape: {output_shape}")
            print(f"   Layers: {num_layers}")
            print(f"   Parameters: {total_params:,}")
            
            loaded_models[model_name] = {
                'model': model,
                'input_shape': input_shape,
                'output_shape': output_shape,
                'filename': filename
            }
            
        except Exception as e:
            print(f"❌ {model_name}: {str(e)}")
    
    return loaded_models

def test_preprocessing_strategies(model, features, model_name):
    """Test different preprocessing strategies for a model"""
    print(f"\n🧪 Testing preprocessing strategies for {model_name}")
    print("-" * 50)
    
    input_shape = getattr(model, 'input_shape', None)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    
    strategies = []
    
    # Strategy 1: 4D input (1, T, F, 1) - CNN models
    try:
        x_4d = np.expand_dims(np.expand_dims(features, axis=0), axis=-1)
        pred = model.predict(x_4d, verbose=0)
        strategies.append(("4D (1,T,F,1)", x_4d.shape, pred.shape, pred[0][:3], "SUCCESS"))
    except Exception as e:
        strategies.append(("4D (1,T,F,1)", "ERROR", "ERROR", str(e)[:50], "FAILED"))
    
    # Strategy 2: 3D input (1, T, F) - RNN models
    try:
        x_3d = np.expand_dims(features, axis=0)
        pred = model.predict(x_3d, verbose=0)
        strategies.append(("3D (1,T,F)", x_3d.shape, pred.shape, pred[0][:3], "SUCCESS"))
    except Exception as e:
        strategies.append(("3D (1,T,F)", "ERROR", "ERROR", str(e)[:50], "FAILED"))
    
    # Strategy 3: Average over time (1, 40, 1) - Special cases
    try:
        mean_40 = features.mean(axis=0)
        x_avg = mean_40.reshape(1, 40, 1)
        pred = model.predict(x_avg, verbose=0)
        strategies.append(("Avg (1,40,1)", x_avg.shape, pred.shape, pred[0][:3], "SUCCESS"))
    except Exception as e:
        strategies.append(("Avg (1,40,1)", "ERROR", "ERROR", str(e)[:50], "FAILED"))
    
    # Strategy 4: 2D input (1, 40) - Dense models
    try:
        mean_40 = features.mean(axis=0)
        x_2d = mean_40.reshape(1, 40)
        pred = model.predict(x_2d, verbose=0)
        strategies.append(("2D (1,40)", x_2d.shape, pred.shape, pred[0][:3], "SUCCESS"))
    except Exception as e:
        strategies.append(("2D (1,40)", "ERROR", "ERROR", str(e)[:50], "FAILED"))
    
    # Print results
    print(f"{'Strategy':<15} | {'Input Shape':<15} | {'Output Shape':<15} | {'Sample Output':<20} | {'Status'}")
    print("-" * 90)
    for strategy_name, input_shape, output_shape, sample_output, status in strategies:
        status_icon = "✅" if status == "SUCCESS" else "❌"
        print(f"{strategy_name:<15} | {str(input_shape):<15} | {str(output_shape):<15} | {str(sample_output):<20} | {status_icon}")
    
    # Find successful strategies
    successful = [s for s in strategies if s[4] == "SUCCESS"]
    if successful:
        print(f"\n🎯 Recommended strategy for {model_name}: {successful[0][0]}")
    else:
        print(f"\n⚠️ No successful strategies for {model_name}")

def test_label_encoder():
    """Test if label encoder exists"""
    encoder_path = "apibackend/label_encoder.pkl"
    if os.path.exists(encoder_path):
        try:
            import pickle
            with open(encoder_path, 'rb') as f:
                le = pickle.load(f)
            print(f"✅ Label encoder found: {encoder_path}")
            print(f"   Classes: {le.classes_}")
            return True
        except Exception as e:
            print(f"❌ Label encoder corrupted: {e}")
    else:
        print(f"ℹ️ No label encoder found at {encoder_path}")
    return False

def main():
    print("🚀 RAVDESS Model Testing Script")
    print("=" * 60)
    
    # Test label encoder
    print("\n📋 Checking Label Encoder")
    print("-" * 30)
    has_encoder = test_label_encoder()
    
    # Test model loading
    print("\n🔍 Testing Model Loading")
    print("-" * 30)
    loaded_models = test_model_loading()
    
    if not loaded_models:
        print("\n❌ No models could be loaded!")
        return
    
    # Create test audio
    print("\n🎵 Creating Test Audio")
    print("-" * 30)
    test_file = create_test_audio()
    
    # Extract features
    print(f"\n🎵 Extracting features from {test_file}")
    features = extract_features(test_file)
    print(f"✅ Features shape: {features.shape}")
    
    # Test each loaded model
    print("\n🧪 Testing Preprocessing Strategies")
    print("=" * 60)
    
    for model_name, model_info in loaded_models.items():
        model = model_info['model']
        test_preprocessing_strategies(model, features, model_name)
    
    # Summary
    print(f"\n📊 Summary")
    print("=" * 60)
    print(f"   Label encoder: {'✅ Found' if has_encoder else '❌ Not found'}")
    print(f"   Loaded models: {len(loaded_models)}")
    print(f"   Test audio: {test_file}")
    print(f"   Features shape: {features.shape}")
    print(f"   Available models: {list(loaded_models.keys())}")
    
    # Clean up
    if os.path.exists(test_file):
        os.remove(test_file)
        print(f"🧹 Cleaned up {test_file}")

if __name__ == "__main__":
    main()