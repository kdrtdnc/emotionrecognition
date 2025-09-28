import React, { useState, useRef } from "react";
import axios from "axios";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ResponsiveContainer
} from "recharts";
import "./styles.css";

export default function App() {
  const [file, setFile] = useState(null);
  const [results, setResults] = useState([]);
  const [currentEmotion, setCurrentEmotion] = useState("Mutlu");
  const [emotionRotation, setEmotionRotation] = useState({});
  const [listening, setListening] = useState(false);
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const [speechText, setSpeechText] = useState("");
  const [listeningSpeech, setListeningSpeech] = useState(false);

  const toTr = {
    neutral: "Nötr",
    calm: "Nötr",
    happy: "Mutlu",
    sad: "Üzgün",
    angry: "Kızgın",
    fear: "Korkmuş",
    disgust: "Tiksinmiş",
    surprise: "Şaşkın"
  };

  // --- Canlı mikrofon ---
  const handleListen = async () => {
    if (listening) {
      mediaRecorderRef.current.stop();
      setListening(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;
      audioChunksRef.current = [];

      mediaRecorder.ondataavailable = (e) => audioChunksRef.current.push(e.data);

      mediaRecorder.onstop = async () => {
        if (!audioChunksRef.current.length) return;
        const audioBlob = new Blob(audioChunksRef.current, { type: "audio/wav" });

        const formData = new FormData();
        formData.append("file", audioBlob, "live_audio.wav");

        try {
          const res = await axios.post("http://127.0.0.1:8003/upload_audio", formData, {
            headers: { "Content-Type": "multipart/form-data" }
          });

          const api = res.data || { prediction: "neutral", confidence: 0.8 };
          const predTr = api.prediction ? (toTr[api.prediction] || api.prediction) : "Nötr";
          const newResults = [{ model: "MockApp", prediction: predTr, confidence: api.confidence || 0 }];

          setResults(newResults);

          const nextEmotion = newResults[0].prediction;
          setCurrentEmotion(nextEmotion);
          setEmotionRotation((r) => ({ ...r, [nextEmotion]: ((r[nextEmotion] || 0) + 1) }));

        } catch (err) {
          console.error(err);
          alert("Canlı analiz sırasında hata oluştu.");
        }
      };

      mediaRecorder.start();
      setListening(true);
    } catch (err) {
      console.error(err);
      alert("Mikrofon açılamadı.");
    }
  };

  // --- Dosya yükle ---
  const handleFileChange = async (e) => {
    const selectedFile = e.target.files[0];
    if (!selectedFile) return;
    setFile(selectedFile);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const res = await axios.post("http://127.0.0.1:8003/upload_audio", formData, {
        headers: { "Content-Type": "multipart/form-data" }
      });

      const api = res.data || { prediction: "neutral", confidence: 0.8 };
      const predTr = api.prediction ? (toTr[api.prediction] || api.prediction) : "Nötr";
      const newResults = [{ model: "MockApp", prediction: predTr, confidence: api.confidence || 0 }];

      setResults(newResults);

      const nextEmotion = newResults[0].prediction;
      setCurrentEmotion(nextEmotion);
      setEmotionRotation((r) => ({ ...r, [nextEmotion]: ((r[nextEmotion] || 0) + 1) }));

    } catch (err) {
      console.error(err);
      alert("Dosya yüklenirken hata oluştu.");
    }
  };

  // --- Konuşma Analizi ---
  const handleSpeechAnalysis = () => {
    setSpeechText("");
    setListeningSpeech(true);

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert("Tarayıcınız konuşma tanımayı desteklemiyor.");
      setListeningSpeech(false);
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = "tr-TR";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      setSpeechText(transcript);
      setListeningSpeech(false);
    };

    recognition.onerror = () => {
      setSpeechText("Konuşma algılanamadı.");
      setListeningSpeech(false);
    };

    recognition.start();
  };

  const dynamicChartData = results.map((r) => ({
    name: r.model,
    value: r.confidence * 100,
    label: r.prediction
  }));

  const emojis = [
    { label: "Kızgın", icon: "😡" },
    { label: "Üzgün", icon: "😢" },
    { label: "Şaşkın", icon: "😱" },
    { label: "Mutlu", icon: "😄" },
    { label: "Nötr", icon: "😐" },
    { label: "Düşünceli", icon: "🤔" },
    { label: "Memnun", icon: "😍" },
    { label: "Yorgun", icon: "😴" }
  ];

  return (
    <div className="container">
      <div className="logo-banner">
        <div className="logo-text">🎤 Duygu Analizi (MockApp)</div>
      </div>

      <div className="hero">
        <h1>Müşteri Hizmetleri Duygu Durum Analizi</h1>
        <p>Ses dosyası yükleyin veya canlı kayıttan anında analiz edin.</p>

        <div className="buttons">
          <button className="yellow-btn" onClick={handleListen}>
            {listening ? "Kaydı Durdur" : "Dinle (Canlı)"}
          </button>
          <label className="yellow-btn">
            Ses Dosyasını Yükle
            <input type="file" accept="audio/*" onChange={handleFileChange} hidden />
          </label>
          <button className="yellow-btn" onClick={handleSpeechAnalysis}>
            {listeningSpeech ? "Dinleniyor..." : "Konuşma Analiz Et"}
          </button>
        </div>

        {file && <p className="file-name">Seçilen Dosya: {file.name}</p>}

        {speechText && (
          <div className="speech-bubble">
            <h4>Bu kişi bunları söylüyor:</h4>
            <p>{speechText}</p>
          </div>
        )}

        <div className="emojis">
          {emojis.map((e) => (
            <div
              key={e.label}
              style={{
                border: e.label === currentEmotion ? "2px solid #fff" : "none"
              }}
            >
              {e.icon} {e.label}
            </div>
          ))}
        </div>

        {dynamicChartData.length > 0 && (
          <div className="chart-wrapper">
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={dynamicChartData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 100]} unit="%" />
                <Tooltip
                  formatter={(value, name, props) => [`${value.toFixed(1)}%`, props.payload.label]}
                />
                <Bar dataKey="value" fill="#FFD700" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Paketler */}
        {currentEmotion && (
          <div className="packages-section">
            <h2 style={{color:'#003366'}}>Size Önerilen Turkcell Paketleri</h2>
            {(() => {
              const cardsMap = {
                "Mutlu": [
                  { title: "GNÇ 10GB", price: "129 TL", desc: "Gençlere özel 10GB internet", badge: "Gençlere Özel" },
                  { title: "Eğlence Paketi", price: "149 TL", desc: "Müzik & TV platformlarında sınırsız", badge: "Eğlence" },
                  { title: "Sosyal Medya 10GB", price: "99 TL", desc: "Instagram/TikTok 10GB", badge: "Sosyal" }
                ],
                "Üzgün": [
                  { title: "Hediye 5GB", price: "0 TL", desc: "Sevdiklerine 5GB hediye et", badge: "Hediye" },
                  { title: "Sohbet Paketi", price: "79 TL", desc: "Sınırsız konuşma + 2GB internet", badge: "Sohbet" },
                  { title: "Video Paketi", price: "89 TL", desc: "YouTube/TV sınırsız", badge: "Video" }
                ],
                "Kızgın": [
                  { title: "Rahatlatıcı Müzik Paketi", price: "59 TL", desc: "Müzik platformlarında sınırsız", badge: "Müzik" },
                  { title: "Limitsiz Sosyal Medya", price: "169 TL", desc: "Sosyal medyada sınırsız internet", badge: "Sosyal" },
                  { title: "Oyun 10GB", price: "119 TL", desc: "Mobil oyunlar için 10GB", badge: "Oyun" }
                ],
                "Nötr": [
                  { title: "Standart Paket", price: "129 TL", desc: "10GB internet + 500 dakika", badge: "Standart" },
                  { title: "Günlük 1GB", price: "9 TL", desc: "İhtiyacın kadar günlük internet", badge: "Günlük" },
                  { title: "Haftalık 5GB", price: "39 TL", desc: "Haftalık 5GB internet", badge: "Haftalık" }
                ]
              };
              const list = cardsMap[currentEmotion] || [];
              const rot = emotionRotation[currentEmotion] || 0;
              const rotateBy = list.length ? (rot % list.length) : 0;
              const cards = list.length ? [...list.slice(rotateBy), ...list.slice(0, rotateBy)].slice(0, 2) : [];
              return (
                <div className="packages-grid">
                  {cards.map((c) => (
                    <div key={c.title} className="package-card">
                      <div className="package-badge">{c.badge}</div>
                      <div className="package-title">{c.title}</div>
                      <div className="package-price">{c.price}</div>
                      <div className="package-desc">{c.desc}</div>
                      <button className="package-cta">Hemen İncele</button>
                    </div>
                  ))}
                </div>
              );
            })()}
          </div>
        )}
      </div>
    </div>
  );
}
