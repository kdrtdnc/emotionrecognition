#!/usr/bin/env python3
"""
Quick Model Test
Tests model loading and basic functionality
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Dropout, Dense
import warnings
warnings.filterwarnings('ignore')

def test_single_model(model_path, model_name):
    """Test a single model"""
    print(f"\n🔍 Testing {model_name}")
    print("-" * 30)
    
    if not os.path.exists(model_path):
        print(f"❌ File not found: {model_path}")
        return False
    
    try:
        # Load model
        custom_objects = {
            "MultiHeadAttention": MultiHeadAttention,
            "LayerNormalization": LayerNormalization,
            "Dropout": Dropout,
            "Dense": Dense,
        }
        
        model = load_model(model_path, custom_objects=custom_objects, compile=False)
        print(f"✅ Model loaded successfully")
        
        # Get model info
        input_shape = getattr(model, 'input_shape', None)
        output_shape = getattr(model, 'output_shape', None)
        
        print(f"   Input shape: {input_shape}")
        print(f"   Output shape: {output_shape}")
        
        # Test with dummy data
        if input_shape:
            if isinstance(input_shape, list):
                input_shape = input_shape[0]
            
            # Create dummy input based on shape
            if len(input_shape) == 4:  # (None, T, F, C)
                dummy_input = np.random.random((1, 174, 40, 1))
            elif len(input_shape) == 3:  # (None, T, F) or (None, F, C)
                if input_shape[1] == 40 and input_shape[2] == 1:
                    dummy_input = np.random.random((1, 40, 1))
                else:
                    dummy_input = np.random.random((1, 174, 40))
            elif len(input_shape) == 2:  # (None, F)
                dummy_input = np.random.random((1, 40))
            else:
                dummy_input = np.random.random((1, 174, 40))
            
            print(f"   Testing with input shape: {dummy_input.shape}")
            
            # Make prediction
            prediction = model.predict(dummy_input, verbose=0)
            print(f"   Prediction shape: {prediction.shape}")
            print(f"   Prediction values: {prediction[0]}")
            
            # Check for valid output
            if np.isnan(prediction).any():
                print("❌ Prediction contains NaN")
                return False
            if np.isinf(prediction).any():
                print("❌ Prediction contains infinite values")
                return False
            
            print("✅ Model prediction successful")
            return True
        else:
            print("⚠️ No input shape found")
            return False
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False

def main():
    print("🚀 Quick Model Test")
    print("=" * 50)
    
    models = {
        "CNN": "apibackend/CNN_model.h5",
        "CNN_GRU": "apibackend/cnn_gru_best_model.h5",
        "CNN_LSTM": "apibackend/cnn_lstm_model.h5",
        "GRU": "apibackend/gru_model_best.h5",
        "LSTM": "apibackend/lstm_model.h5",
        "RNN": "apibackend/rnn_model_best.h5",
        "Transformer": "apibackend/transformer_model.h5"
    }
    
    working_models = []
    
    for name, path in models.items():
        if test_single_model(path, name):
            working_models.append(name)
    
    print(f"\n📊 Summary")
    print("=" * 50)
    print(f"Working models: {len(working_models)}/{len(models)}")
    for model in working_models:
        print(f"  ✅ {model}")
    
    if not working_models:
        print("❌ No models are working!")
    else:
        print(f"\n🎯 You can use these models: {', '.join(working_models)}")

if __name__ == "__main__":
    main()






