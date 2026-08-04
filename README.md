# Nova - Akıllı Sanal Sesli Asistan 🎙️

Bu proje, doğal dil işleme (NLP) yetenekleriyle donatılmış, Python tabanlı bir masaüstü sanal sesli asistandır. Haliç Üniversitesi Bilgisayar Teknolojisi bölümü bitirme projesi olarak geliştirilmiştir. Kullanıcının sesli ve yazılı komutlarını algılar, niyet (intent) analizi yapar ve API entegrasyonları ile çeşitli görevleri yerine getirir.

## 🚀 Özellikler
* **Çift Modlu Etkileşim:** Hem sesli (mikrofon üzerinden) hem de yazılı komutlarla çalışabilme.
* **Gelişmiş Niyet Analizi:** `SentenceTransformers` (MiniLM) modeli ve Kosinüs Benzerliği kullanılarak kullanıcı komutlarının en doğru kategoriye (intent) eşleştirilmesi.
* **Modern Arayüz:** Kullanıcı dostu, renkli ve akıcı Tkinter masaüstü grafik arayüzü.
* **Doğal Ses Sentezi:** `edge-tts` kullanılarak akıcı ve doğal Türkçe sesli geri bildirimler.
* **Dinamik API Entegrasyonları:**
  * OpenWeatherMap API ile güncel hava durumu sorgulama.
  * YouTube, Google ve Spotify üzerinde sesli komutla arama yapabilme.
* **Kişiselleştirme:** Kullanıcıyı tanıma, adıyla hitap etme ve günün saatine göre dinamik selamlama.

## 🛠️ Kullanılan Teknolojiler
* **Dil:** Python
* **Arayüz:** Tkinter
* **Makine Öğrenmesi & NLP:** SentenceTransformers, Scikit-learn (Cosine Similarity)
* **Ses & Konuşma:** SpeechRecognition, edge-tts, Pygame (ses oynatma)
* **Ağ & API:** Requests, Asyncio

## 📂 Proje Yapısı
* `nova_ui.py`: Tkinter arayüzünü barındıran ve asistanın çalıştığı ana uygulama dosyası.
* `training.py`: `intents.json` içerisindeki verileri okuyup NLP modelini eğiten ve vektörleri asistanın beyni olarak kaydeden eğitim betiği.
* `intents.json`: Asistanın, kullanıcı komutlarını ve bu komutlara verilecek esnek yanıtları öğrendiği veri seti.

## 💻 Kurulum ve Çalıştırma
1. Depoyu bilgisayarınıza klonlayın:
   ```bash
   git clone https://github.com/Airff/Nova-Voice-Assistant.git
   
2.Gerekli kütüphaneleri yükleyin:
  pip install sentence-transformers scikit-learn pygame SpeechRecognition edge-tts requests

3.Modeli eğitin (sadece ilk seferde):
  python training.py
  
4.Asistanı başlatın:
  python nova_ui.py
