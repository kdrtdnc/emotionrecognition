import os
import numpy as np
import librosa
import tqdm
import re

DATA_DIR = r"C:\Users\kdrt2\OneDrive\Masaüstü\emotion-recognition\data\RAVDESS\Audio_Speech_Actors_01-24"
OUTPUT_FILE = 'features/mfcc_data.npz'

def extract_emotion_label(filename):
    # Örnek format: '03-01-05-01-01-01-01.wav' → 3. parça duyguyu temsil eder
    emotion_code = int(filename.split('-')[2])
    return emotion_code - 1  # 1-8 arası → 0-7'e çeviriyoruz

def extract_speaker_label(folder_name):
    # Actor_01 → 0, Actor_24 → 23
    actor_number = int(re.findall(r'\d+', folder_name)[0])
    return actor_number - 1

def extract_features():
    X = []
    emotion_labels = []
    speaker_labels = []

    print("[🔁] Öznitelikler çıkarılıyor...")
    for actor_folder in tqdm.tqdm(sorted(os.listdir(DATA_DIR))):
        actor_path = os.path.join(DATA_DIR, actor_folder)
        if not os.path.isdir(actor_path):
            continue
        speaker_label = extract_speaker_label(actor_folder)

        for file in os.listdir(actor_path):
            if file.endswith('.wav'):
                file_path = os.path.join(actor_path, file)
                y, sr = librosa.load(file_path, sr=None)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
                mfcc_mean = np.mean(mfcc.T, axis=0)  # (40,)
                X.append(mfcc_mean)
                emotion_labels.append(extract_emotion_label(file))
                speaker_labels.append(speaker_label)

    print(f"[✅] Toplam {len(X)} dosya işlendi.")

    os.makedirs('features', exist_ok=True)

    np.savez(OUTPUT_FILE,
             features=np.array(X),
             emotion_labels=np.array(emotion_labels),
             speaker_labels=np.array(speaker_labels))

    print(f"[💾] Kaydedildi: {OUTPUT_FILE}")

if __name__ == "__main__":
    extract_features()
