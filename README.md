# 🎤 RAVDESS Emotion Recognition App

Ses tabanlı duygu tanıma uygulaması - RAVDESS veri seti ile eğitilmiş makine öğrenmesi modelleri kullanarak müşteri hizmetleri için duygu analizi yapar.

## 🚀 Özellikler

- **7 Farklı Model**: CNN, LSTM, GRU, CNN_LSTM, CNN_GRU, RNN, Transformer
- **Canlı Ses Kaydı**: Mikrofon ile gerçek zamanlı analiz
- **Dosya Yükleme**: WAV, MP3, WebM formatlarını destekler
- **Akıllı Paket Önerileri**: Duygu durumuna göre Turkcell paket önerileri
- **Modern UI**: Responsive tasarım ve animasyonlar
- **Güven Skoru**: Tahmin güvenilirliği gösterimi

## 📁 Proje Yapısı

```
emotion-recognition-app/
├── apibackend/                 # FastAPI Backend
│   ├── main.py                # Ana API dosyası
│   ├── requirements.txt       # Python bağımlılıkları
│   ├── CNN_model.h5          # Eğitilmiş modeller
│   ├── cnn_gru_best_model.h5
│   ├── cnn_lstm_model.h5
│   ├── gru_model_best.h5
│   ├── lstm_model.h5
│   ├── rnn_model_best.h5
│   └── transformer_model.h5
├── frontend/frontend/          # React Frontend
│   ├── src/
│   │   ├── App.js            # Ana React komponenti
│   │   └── styles.css        # CSS stilleri
│   └── package.json
├── test_models.py             # Model test scripti
└── README.md
```

## 🛠️ Kurulum

### 1. Backend Kurulumu

```bash
# Sanal ortam oluştur
python -m venv venv

# Sanal ortamı aktifleştir
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Bağımlılıkları yükle
pip install -r apibackend/requirements.txt

# Backend'i çalıştır
cd apibackend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Kurulumu

```bash
# Frontend klasörüne git
cd frontend/frontend

# Bağımlılıkları yükle
npm install

# Frontend'i çalıştır
npm start
```

### 3. FFmpeg Kurulumu (Ses işleme için)

**Windows:**
1. [FFmpeg Builds](https://github.com/BtbN/FFmpeg-Builds/releases) sayfasından son sürümü indir
2. `C:\ffmpeg` klasörüne çıkar
3. `C:\ffmpeg\bin` klasörünü Sistem PATH'e ekle
4. Terminali yeniden başlat

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

## 🧪 Model Testi

Tüm modelleri test etmek için:

```bash
python test_models.py
```

Bu script:
- Tüm .h5 dosyalarını yükler
- Input/output şekillerini raporlar
- Farklı preprocessing stratejilerini test eder
- Test ses dosyası oluşturur ve temizler

## 📊 API Endpoints

### Ana Endpoint'ler

- `GET /` - API bilgileri
- `GET /health` - Sağlık kontrolü
- `GET /models` - Yüklenen modeller
- `POST /upload_audio` - Ses analizi

### Ses Analizi

```bash
curl -X POST "http://127.0.0.1:8000/upload_audio" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_audio.wav"
```

**Parametreler:**
- `file`: Ses dosyası (WAV, MP3, WebM)
- `model`: Belirli model kullan (opsiyonel)

**Yanıt:**
```json
{
  "success": true,
  "results": [
    {
      "model": "CNN",
      "prediction": "Mutlu",
      "confidence": 0.85,
      "all_scores": [0.1, 0.05, 0.85, 0.0, ...]
    }
  ],
  "top_prediction": {
    "emotion": "Mutlu",
    "confidence": 0.85,
    "model": "CNN"
  }
}
```

## 🎯 Kullanım

1. **Canlı Kayıt**: "Dinle (Canlı)" butonuna basın ve konuşun
2. **Dosya Yükleme**: "Ses Dosyasını Yükle" ile dosya seçin
3. **Sonuçları İnceleyin**: Duygu tahmini ve güven skorunu görün
4. **Paket Önerileri**: Duygu durumuna göre önerilen paketleri inceleyin

## 🔧 Model Detayları

### Desteklenen Modeller

| Model | Input Shape | Output | Açıklama |
|-------|-------------|--------|----------|
| CNN | (1, 174, 40, 1) | 8 sınıf | Konvolüsyonel ağ |
| LSTM | (1, 174, 40) | 8 sınıf | Uzun kısa vadeli bellek |
| GRU | (1, 174, 40) | 8 sınıf | Gated Recurrent Unit |
| CNN_LSTM | (1, 174, 40, 1) | 8 sınıf | Hibrit model |
| CNN_GRU | (1, 174, 40, 1) | 8 sınıf | Hibrit model |
| RNN | (1, 174, 40) | 8 sınıf | Recurrent ağ |
| Transformer | (1, 174, 40) | 8 sınıf | Attention mekanizması |

### Duygu Sınıfları

1. **Nötr** - Duygusal olarak nötr
2. **Sakin** - Sakin ve huzurlu
3. **Mutlu** - Pozitif ve neşeli
4. **Üzgün** - Üzüntülü ve depresif
5. **Kızgın** - Öfkeli ve sinirli
6. **Korkmuş** - Korkulu ve endişeli
7. **Tiksinmiş** - İğrenme ve tiksinme
8. **Şaşkın** - Şaşkın ve hayret eden

## 🎨 Paket Önerileri

Her duygu durumu için özel paket önerileri:

- **Mutlu** → Eğlence ve internet paketleri
- **Üzgün** → Destek ve danışmanlık paketleri
- **Kızgın** → Öncelikli müşteri hizmetleri
- **Nötr** → Genel kullanım paketleri
- **Sakin** → Aile ve sosyal paketler
- **Korkmuş** → Güvenlik ve sabit faturalı paketler
- **Tiksinmiş** → Temiz içerik paketleri
- **Şaşkın** → Keşif ve esnek paketler

## 🐛 Sorun Giderme

### Yaygın Sorunlar

1. **Modeller yüklenmiyor**
   - `.h5` dosyalarının `apibackend` klasöründe olduğundan emin olun
   - Model dosyalarının 8 sınıflı olduğunu kontrol edin

2. **Ses dosyaları işlenmiyor**
   - FFmpeg'in kurulu ve PATH'te olduğunu kontrol edin
   - Desteklenen formatları kullanın (WAV, MP3, WebM)

3. **Frontend bağlanamıyor**
   - Backend'in `http://127.0.0.1:8000` adresinde çalıştığını kontrol edin
   - CORS ayarlarının aktif olduğunu kontrol edin

4. **Düşük tahmin doğruluğu**
   - Net ve gürültüsüz ses kayıtları kullanın
   - 3 saniye veya daha uzun kayıtlar yapın
   - Farklı modelleri deneyin

### Log Kontrolü

Backend loglarını kontrol etmek için:

```bash
# Backend çalışırken terminal çıktısını izleyin
# Model yükleme durumunu ve hata mesajlarını göreceksiniz
```

## 📈 Performans

- **Model Yükleme**: ~2-5 saniye
- **Tahmin Süresi**: ~0.5-2 saniye (model başına)
- **Ses İşleme**: ~0.1-0.5 saniye
- **Toplam Yanıt Süresi**: ~1-5 saniye

## 🤝 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Commit yapın (`git commit -m 'Add amazing feature'`)
4. Push yapın (`git push origin feature/amazing-feature`)
5. Pull Request oluşturun

## 📄 Lisans

Bu proje MIT lisansı altında lisanslanmıştır.

## 📞 Destek

Sorunlar için:
1. GitHub Issues kullanın
2. Test scriptini çalıştırın (`python test_models.py`)
3. Log dosyalarını kontrol edin

---

**Not**: Bu uygulama RAVDESS veri seti ile eğitilmiş modeller kullanır. Farklı veri setleri için modellerin yeniden eğitilmesi gerekebilir."# emotionrecognition" 
