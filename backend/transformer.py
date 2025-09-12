# transformer_model.py

import os
import numpy as np
import librosa
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization, GlobalAveragePooling1D
from tensorflow.keras.layers import MultiHeadAttention
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam

# 1. Parametreler
DATA_PATH ="C:/Users/kdrt2/OneDrive/Masaüstü/model2/Audio_Speech_Actors_01-24 (1)/"
n_mfcc = 40

# 2. Veri yükleme
X, y = [], []
for label in os.listdir(DATA_PATH):
    class_path = os.path.join(DATA_PATH, label)
    if not os.path.isdir(class_path):
        continue
    for file in os.listdir(class_path):
        file_path = os.path.join(class_path, file)
        try:
            signal, sr = librosa.load(file_path, sr=16000)
            mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc).T
            X.append(mfcc)
            y.append(label)
        except Exception as e:
            print(f"Hata: {file_path} -> {e}")

# 3. Padding
max_len = max([mfcc.shape[0] for mfcc in X])
X_pad = pad_sequences(X, maxlen=max_len, padding='post', dtype='float32')

# 4. Etiket encode
le = LabelEncoder()
y_enc = to_categorical(le.fit_transform(y))

# 5. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X_pad, y_enc, test_size=0.2, random_state=42)

# 6. Transformer Bloğu
def transformer_block(inputs, head_size, num_heads, ff_dim, dropout=0.3):
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads)(inputs, inputs)
    x = Dropout(dropout)(x)
    x = LayerNormalization(epsilon=1e-6)(x + inputs)

    ffn = Dense(ff_dim, activation="relu")(x)
    ffn = Dropout(dropout)(ffn)
    ffn = Dense(inputs.shape[-1])(ffn)
    out = LayerNormalization(epsilon=1e-6)(x + ffn)
    return out

# 7. Model girişi
inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

x = transformer_block(inputs, head_size=64, num_heads=4, ff_dim=128)
x = transformer_block(x, head_size=64, num_heads=4, ff_dim=128)

x = GlobalAveragePooling1D()(x)
x = Dropout(0.3)(x)
outputs = Dense(y_train.shape[1], activation="softmax")(x)

model = Model(inputs, outputs)

# 8. Compile
model.compile(loss="categorical_crossentropy", optimizer=Adam(learning_rate=0.001), metrics=["accuracy"])

# 9. Train
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=16)

# 10. Kaydet
model.save("transformer_model.h5")

print("Transformer modeli başarıyla eğitildi ve kaydedildi!")
