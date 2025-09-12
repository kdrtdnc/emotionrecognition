import sounddevice as sd
import wavio
import requests

def record_and_predict(duration=3, samplerate=16000, model_name="LSTM"):
    print("🎤 Konuşmaya başla...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()
    print("✅ Kayıt tamamlandı.")

    filename = "recorded.wav"
    wavio.write(filename, audio, samplerate, sampwidth=2)

    with open(filename, "rb") as f:
        response = requests.post(
            "http://127.0.0.1:8000/upload_audio",
            files={"file": f},
            data={"model_name": model_name}
        )

    print("🔮 Tahmin:", response.json())

if __name__ == "__main__":
    record_and_predict()
