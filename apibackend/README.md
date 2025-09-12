



# emotion-recognition
🎯 Mevcut Durum (Özet)


RAVDESS veri setinden MFCC öznitelikleri çıkardık.

Basit bir CNN modeliyle bu verileri eğittik.

Yaklaşık %45 doğruluk elde ettik.



🔧 Amaç: Daha Yüksek Başarı ve Daha İyi Modelleme
💡 İyileştirme Hedefleri:
Model mimarisini geliştirmek

Veri ön işleme adımlarını iyileştirmek (örneğin normalizasyon)

Veri artırımı (augmentation)

Veri dengesizliği varsa çözümlemek

Optimizasyon: dropout, batch normalization, scheduler, vs.

Detaylı eğitim raporu ve grafiklerle performans analizi
🧱 Başlangıç: Model Mimarisi Geliştirme
İlk olarak, kullandığımız basit CNN yerine daha derin, daha güçlü bir model inşa edeceğiz. Örneğin:

Conv2d katmanları art arda bağlanacak.

Batch Normalization eklenecek.

Dropout ile aşırı öğrenme engellenecek.

Flatten → Fully Connected → Output düzeni geliştirilecek.

📈 Geliştirilmiş CNN Modeli (improved_model.py)
Bu sürümde temel CNN modeline kıyasla şu iyileştirmeler yapılmıştır:

Konvolüsyon katmanları artırıldı (3 katman: 32→64→128 filtre).

Dropout oranı yükseltildi (overfitting'i azaltmak için).

Eğitim doğruluğu artırıldı.

Flatten sonrası boyutlar dikkatle ayarlandı.

Modelin test setindeki doğruluğu: %70.83

bash
Kopyala
Düzenle
