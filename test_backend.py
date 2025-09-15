#!/usr/bin/env python3
"""
Backend Test Script
Tests the backend API directly
"""

import requests
import os
import time

def test_backend():
    """Test backend endpoints"""
    base_url = "http://127.0.0.1:8000"
    
    print("🧪 Testing Backend API")
    print("=" * 50)
    
    # Test 1: Health check
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        if response.status_code == 200:
            print("✅ Health check passed")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return
    
    # Test 2: Models list
    try:
        response = requests.get(f"{base_url}/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Models endpoint: {data['total_count']} models loaded")
            for model in data['loaded_models']:
                print(f"   - {model['name']}: {model['input_shape']} -> {model['output_shape']}")
        else:
            print(f"❌ Models endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Models endpoint error: {e}")
    
    # Test 3: Create test audio file
    test_file = "test_audio.wav"
    if not os.path.exists(test_file):
        print(f"🎵 Creating test audio: {test_file}")
        import numpy as np
        import soundfile as sf
        
        # Generate simple test tone
        duration = 3.0
        sample_rate = 16000
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = np.sin(2 * np.pi * 440 * t) * 0.3
        audio = audio / np.max(np.abs(audio))
        
        sf.write(test_file, audio, sample_rate)
        print(f"✅ Created {test_file}")
    
    # Test 4: Upload audio
    try:
        print(f"🎤 Testing audio upload...")
        with open(test_file, 'rb') as f:
            files = {'file': (test_file, f, 'audio/wav')}
            response = requests.post(f"{base_url}/upload_audio", files=files, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Audio upload successful")
            print(f"   Success: {data.get('success', False)}")
            print(f"   Total models: {data.get('total_models', 0)}")
            print(f"   Successful predictions: {data.get('successful_predictions', 0)}")
            
            if data.get('top_prediction'):
                top = data['top_prediction']
                print(f"   Top prediction: {top['emotion']} ({top['confidence']:.3f}) from {top['model']}")
            
            print("\n📊 All results:")
            for result in data.get('results', []):
                if 'error' in result:
                    print(f"   ❌ {result['model']}: {result['error']}")
                else:
                    print(f"   ✅ {result['model']}: {result['prediction']} ({result['confidence']:.3f})")
        else:
            print(f"❌ Audio upload failed: {response.status_code}")
            print(f"   Response: {response.text}")
    except Exception as e:
        print(f"❌ Audio upload error: {e}")
    
    # Clean up
    if os.path.exists(test_file):
        os.remove(test_file)
        print(f"🧹 Cleaned up {test_file}")

if __name__ == "__main__":
    test_backend()
