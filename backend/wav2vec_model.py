# wav2vec_model_fixed.py

import os
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import numpy as np

# Parametreler
DATA_PATH = r"C:/Users/kdrt2/OneDrive/Masaüstü/model2/Audio_Speech_Actors_01-24 (1)/"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_SR = 16000  # Wav2Vec2 için zorunlu

# Processor ve model
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(DEVICE)

# Veri yükleme ve özellik çıkarımı
X, y = [], []

for label in os.listdir(DATA_PATH):
    class_path = os.path.join(DATA_PATH, label)
    if not os.path.isdir(class_path):
        continue
    for file in os.listdir(class_path):
        file_path = os.path.join(class_path, file)
        try:
            waveform, sr = torchaudio.load(file_path)
            waveform = waveform.mean(dim=0)  # mono

            # Yeniden örnekleme
            if sr != TARGET_SR:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SR)
                waveform = resampler(waveform)
                sr = TARGET_SR

            # Wav2Vec2 girişine çevir
            inputs = processor(waveform, sampling_rate=sr, return_tensors="pt", padding=True)
            with torch.no_grad():
                outputs = wav2vec_model(inputs.input_values.to(DEVICE))
                hidden_states = outputs.last_hidden_state.mean(dim=1).cpu().numpy()  # (1, hidden_size)
            X.append(hidden_states.squeeze())
            y.append(label)
        except Exception as e:
            print(f"Hata: {file_path} -> {e}")

X = np.array(X)

# Etiket encode
le = LabelEncoder()
y_enc = to_categorical(le.fit_transform(y))

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

# Basit Dense sınıflandırıcı
model = Sequential()
model.add(Dense(256, activation="relu", input_shape=(X_train.shape[1],)))
model.add(Dropout(0.3))
model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))
model.add(Dense(y_train.shape[1], activation="softmax"))

model.compile(loss="categorical_crossentropy", optimizer=Adam(0.0001), metrics=["accuracy"])

# Eğit
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=30, batch_size=16)

# Kaydet
model.save("wav2vec_model_fixed.h5")
print("Wav2Vec2 tabanlı model başarıyla eğitildi ve kaydedildi!")
