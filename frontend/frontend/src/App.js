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
import turkcellLogo from './turkcell-logo.png';
import "./styles.css";

export default function App() {
  const [file, setFile] = useState(null);
  const [results, setResults] = useState([]);
  const [currentEmotion, setCurrentEmotion] = useState("Mutlu");
  const [listening, setListening] = useState(false);
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const [chartData, setChartData] = useState([
    { name: "CNN", value: 85, label: "CNN Model" },
    { name: "LSTM", value: 78, label: "LSTM Model" },
    { name: "GRU", value: 82, label: "GRU Model" },
    { name: "CNN+LSTM", value: 90, label: "CNN+LSTM Model" },
    { name: "CNN+GRU", value: 88, label: "CNN+GRU Model" }
  ]);

  const [speechText, setSpeechText] = useState("");
  const [listeningSpeech, setListeningSpeech] = useState(false);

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
          const res = await axios.post("http://127.0.0.1:8000/upload_audio", formData, {
            headers: { "Content-Type": "multipart/form-data" }
          });

          const newResults = res.data.results || [];
          setResults(newResults);

          if (newResults.length) {
            const top = newResults.reduce(
              (a, b) => (a.confidence > b.confidence ? a : b),
              { confidence: 0 }
            );
            setCurrentEmotion(top.prediction);
          } else {
            setCurrentEmotion(null);
          }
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
      const res = await axios.post("http://127.0.0.1:8000/upload_audio", formData, {
        headers: { "Content-Type": "multipart/form-data" }
      });

      const newResults = res.data.results || [];
      setResults(newResults);

      if (newResults.length) {
        const top = newResults.reduce(
          (a, b) => (a.confidence > b.confidence ? a : b),
          { confidence: 0 }
        );
        setCurrentEmotion(top.prediction);
      } else {
        setCurrentEmotion(null);
      }
    } catch (err) {
      console.error(err);
      alert("Dosya yüklenirken hata oluştu.");
    }
  };

  // --- Konuşma Analizi ---
  const handleSpeechAnalysis = () => {
    setSpeechText("");
    setListeningSpeech(true);

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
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

  const dynamicChartData = Array.isArray(results)
    ? results.map((r) => ({
        name: r.model,
        value: r.confidence * 100,
        label: r.prediction
      }))
    : chartData;

  const emojis = [
  { label: "Kızgın", icon: "😡" },
  { label: "Üzgün", icon: "😢" },
  { label: "Şaşkın", icon: "😱" },
  { label: "Mutlu", icon: "😄" },
  { label: "Nötr", icon: "😐" },
  { label: "Düşünceli", icon: "🤔" },
  { label: "Memnun", icon: "😍" },   // backend'deki "Memnun" ile uyumlu
  { label: "Yorgun", icon: "😴" }
];


  return (
    <div className="container">
      <div className="logo-banner">
        <img src={turkcellLogo} alt="Turkcell Logo" className="turkcell-logo-img" />
        <div className="logo-text">Duygu Analizi</div>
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
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dynamicChartData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 100]} unit="%" />
                <Tooltip
                  formatter={(value, name, props) => [
                    `${value.toFixed(1)}%`,
                    props.payload.label
                  ]}
                />
                <Bar dataKey="value" fill="#FFD700" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {currentEmotion && (
          <div className="paketler">
            <h2>Size Önerilen Turkcell Paketleri</h2>
            <ul>
              {currentEmotion === "Mutlu" && (
                <>
                  <li><strong>Platinum Plus</strong> – 499 TL <br /> Limitsiz internet + 100 GB yurtdışı</li>
                  <li><strong>Mega İnternet</strong> – 299 TL <br /> 50 GB internet + sınırsız sosyal medya</li>
                </>
              )}
              {currentEmotion === "Üzgün" && (
                <>
                  <li><strong>Ekonomik Paket</strong> – 99 TL <br /> 5 GB internet + 500 dakika</li>
                  <li><strong>Mini Tarif</strong> – 59 TL <br /> 2 GB internet + 250 dakika</li>
                </>
              )}
              {currentEmotion === "Kızgın" && (
                <>
                  <li><strong>Orta Yol</strong> – 199 TL <br /> 15 GB internet + sınırsız konuşma</li>
                  <li><strong>Standart Paket</strong> – 149 TL <br /> 10 GB internet + 1000 dakika</li>
                </>
              )}
              {currentEmotion === "Yorgun" && (
                <>
                  <li><strong>Gece Kuşu</strong> – 139 TL <br /> Gece 00-06 arası sınırsız internet</li>
                  <li><strong>Uyum Paketi</strong> – 179 TL <br /> Gün boyu limitsiz internet</li>
                </>
              )}
            </ul>
          </div>
        )}

        <style jsx>{`
          .speech-bubble {
            margin-top: 20px;
            padding: 15px 20px;
            background: #f1f1f1;
            border-radius: 20px;
            max-width: 80%;
            position: relative;
            font-size: 16px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
          }
          .speech-bubble h4 {
            margin: 0 0 8px 0;
            font-weight: bold;
            color: #444;
          }
          .speech-bubble p {
            margin: 0;
            color: #222;
          }
          .speech-bubble::after {
            content: "";
            position: absolute;
            bottom: -15px;
            left: 40px;
            border-width: 15px 15px 0;
            border-style: solid;
            border-color: #f1f1f1 transparent transparent transparent;
          }
        `}</style>
      </div>
    </div>
  );
}
