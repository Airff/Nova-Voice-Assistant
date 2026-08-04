import json
import io
import pickle
import random
import webbrowser
import datetime
import os
import threading
import tkinter as tk
import pygame
import requests
import speech_recognition as sr
import edge_tts
import asyncio
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ── SABİTLER ──
WEATHER_API_KEY = "eac5c13fcbf14431132423d9d30c507e"
WEATHER_HAVA_DURUMU_TR = {
    'clear sky': 'açık hava', 'few clouds': 'az bulutlu',
    'scattered clouds': 'parçalı bulutlu', 'broken clouds': 'çok bulutlu',
    'shower rain': 'sağanak yağışlı', 'rain': 'yağmurlu',
    'thunderstorm': 'fırtınalı', 'snow': 'karlı', 'mist': 'sisli',
    'overcast clouds': 'kapalı', 'light rain': 'hafif yağmurlu',
    'moderate rain': 'orta şiddetli yağmurlu',
    'heavy intensity rain': 'yoğun yağmurlu',
    'light snow': 'hafif karlı', 'drizzle': 'çiseleyen yağmur',
}
AYLAR = {
    'January': 'Ocak', 'February': 'Şubat', 'March': 'Mart',
    'April': 'Nisan', 'May': 'Mayıs', 'June': 'Haziran',
    'July': 'Temmuz', 'August': 'Ağustos', 'September': 'Eylül',
    'October': 'Ekim', 'November': 'Kasım', 'December': 'Aralık'
}
GUNLER = {
    'Monday': 'Pazartesi', 'Tuesday': 'Salı', 'Wednesday': 'Çarşamba',
    'Thursday': 'Perşembe', 'Friday': 'Cuma',
    'Saturday': 'Cumartesi', 'Sunday': 'Pazar'
}

# ── RENKLER ──
BG = "#0a0e1a"
BG_PANEL = "#0f1523"
BG_INPUT = "#141929"
ACCENT = "#4f8ef7"
ACCENT_DIM = "#1e3a6e"
TEXT = "#e8eaf6"
TEXT_DIM = "#5c6580"
NOVA_BALOON = "#141d35"
USER_BALOON = "#1a2744"
SUCCESS = "#3dd68c"
DANGER = "#f75555"
BORDER = "#1e2a45"


# ── YARDIMCI FONKSİYONLAR ──
def tarih_turkce():
    s = datetime.datetime.now()
    return f"{s.day} {AYLAR[s.strftime('%B')]} {s.year}"

def gun_turkce():
    return GUNLER[datetime.datetime.now().strftime('%A')]

def saat_str():
    return datetime.datetime.now().strftime('%H:%M')

def selam_vakti():
    h = datetime.datetime.now().hour
    if h < 12:
        return "Günaydın"
    elif h < 17:
        return "Tünaydın"
    elif h < 21:
        return "İyi akşamlar"
    else:
        return "İyi geceler"

# ── KULLANICI PROFİLİ ──
def load_user_profile():
    if os.path.exists('user_profile.json'):
        with open('user_profile.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def save_user_profile(name, gender):
    title = "Bey" if gender.lower() == 'e' else "Hanım"
    profile = {'name': name, 'title': title, 'full_name': f"{name} {title}"}
    with open('user_profile.json', 'w', encoding='utf-8') as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    return profile

# ── MODEL ──
with open('nova_brain.pkl', 'rb') as f:
    brain = pickle.load(f)
vectors = brain['vectors']
labels = brain['labels']
intents = brain['intents']
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# ── SES ──
_loop = asyncio.new_event_loop()
asyncio.set_event_loop(_loop)
pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)

async def _speak_async(text):
    communicate = edge_tts.Communicate(text, voice="tr-TR-EmelNeural")
    ses = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            ses.write(chunk["data"])
    ses.seek(0)
    return ses

def speak_audio(text):
    try:
        ses = _loop.run_until_complete(_speak_async(text))
        pygame.mixer.music.load(ses)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        pygame.mixer.music.unload()
    except Exception:
        pass

# ── NORMALİZASYON ──
NORMALIZASYON = {
    'napabilirsin': 'ne yapabilirsin', 'napıyorsun': 'ne yapıyorsun',
    'napıyon': 'ne yapıyorsun', 'nbr': 'ne haber', 'naber': 'ne haber',
    'slm': 'selam', 'mrb': 'merhaba', 'tmm': 'tamam',
    'tşk': 'teşekkürler', 'tşkr': 'teşekkürler', 'bb': 'bay bay',
    'ney': 'ne', 'bi': 'bir', 'bişey': 'bir şey',
}

def normalize(text):
    return ' '.join([NORMALIZASYON.get(w, w) for w in text.lower().split()])

PLATFORM_INTENTLER = {
    'googleda': 'google_arama', 'googlede': 'google_arama',
    'youtubeda': 'youtube_arama', 'youtubede': 'youtube_arama',
    'spotifyda': 'spotify_arama', 'spotifyde': 'spotify_arama',
}

SELAM_INTENTLER = {
    'günaydın': 'selam_sabah', 'hayırlı sabahlar': 'selam_sabah',
    'iyi sabahlar': 'selam_sabah', 'tünaydın': 'selam_oglen',
    'iyi öğlenler': 'selam_oglen', 'hayırlı öğlenler': 'selam_oglen',
    'iyi akşamlar': 'selam_aksam', 'hayırlı akşamlar': 'selam_aksam',
    'iyi geceler': 'selam_gece', 'hayırlı geceler': 'selam_gece',
    'selam': 'selam_genel', 'merhaba': 'selam_genel',
    'selamlar': 'selam_genel', 'merhabalar': 'selam_genel',
    'hey': 'selam_genel', 'slm': 'selam_genel', 'mrb': 'selam_genel',
}

KAPAT_KELIMELERI = {
    'kapat', 'kapan', 'kendini kapat', 'çıkış yap', 'sistemi durdur',
    'görüşürüz', 'bay bay', 'hoşça kal', 'sus', 'yeterli bu kadar',
    'çık', 'kapat artık', 'görüşmek üzere', 'bb'
}

HAVA_KELIMELERI = {
    'hava', 'derece', 'yağmur', 'soğuk', 'sıcak', 'nem', 'rüzgar',
    'dışarısı', 'yağıyor', 'karlı', 'güneşli'
}


def keyword_intent_kontrol(text):
    temiz = text.lower().replace("'", "").replace('"', "").strip()
    kelimeler = temiz.split()
    if not kelimeler:
        return None

    for kelime in kelimeler:
        platform = PLATFORM_INTENTLER.get(kelime)
        if platform:
            return platform

    if 'hava' in kelimeler or any(hw in kelimeler for hw in HAVA_KELIMELERI):
        if 'bugün' in temiz or 'nasıl' in temiz:
            return 'hava_durumu'

    if temiz in KAPAT_KELIMELERI:
        return 'sistem_kapat'

    for selam, intent in SELAM_INTENTLER.items():
        if temiz == selam or temiz.startswith(selam + ' '):
            saat_k = ['saat', 'vakit', 'zaman', 'kaç oldu']
            tarih_k = ['tarih', 'günlerden', 'ne günü', 'ayın']
            if any(k in temiz for k in saat_k):
                return 'selam_karisik_saat'
            if any(k in temiz for k in tarih_k):
                return 'selam_karisik_tarih'
            return intent

    return None


def get_intent(text):
    kw = keyword_intent_kontrol(text)
    if kw:
        return kw
    norm = normalize(text)
    uv = model.encode([norm])
    sims = cosine_similarity(uv, vectors)[0]
    best_idx = sims.argmax()
    best_score = sims[best_idx]
    if best_score < 0.60:
        return None
    return labels[best_idx]


def get_response(intent_tag, USER):
    for intent in intents['intents']:
        if intent['tag'] == intent_tag:
            r = random.choice(intent['responses'])
            r = r.replace('{isim}', USER)
            if r.startswith('FONKSIYON:'):
                return None
            return r
    return None


def query_temizle(user_text, noise_words):
    temiz = user_text.replace("'", "").replace('"', "").replace(",", "").replace(".", "")
    return ' '.join([w for w in temiz.split() if w.lower() not in noise_words]).strip()


def handle_action(intent_tag, user_text, USER):
    if intent_tag == 'saat_sorgusu':
        return f"Saat şu an {saat_str()} efendim."
    if intent_tag == 'tarih_sorgusu':
        return f"Bugün {gun_turkce()}, {tarih_turkce()} {USER}."
    if intent_tag == 'saat_ve_tarih':
        return f"Saat {saat_str()}, bugün {gun_turkce()} {tarih_turkce()} {USER}."
    if intent_tag == 'selam_karisik_saat':
        return f"{selam_vakti()} {USER}! Saat şu an {saat_str()}."
    if intent_tag == 'selam_karisik_tarih':
        return f"{selam_vakti()} {USER}! Bugün {gun_turkce()}, {tarih_turkce()}."
    if intent_tag in ('hava_durumu', 'hava_google'):
        noise = ['hava', 'durumu', 'nasıl', 'kaç', 'derece', 'bugün', 'dışarısı',
                 'soğuk', 'mu', 'sıcak', 'yağmur', 'yağıyor', 'nova', 'söyle', 'açık', 'ne', 'var', 'için', 'de', 'da']
        sehir_words = [w for w in user_text.lower().split() if w not in noise]
        sehir = ' '.join(sehir_words).strip() or 'Istanbul'
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={sehir}&appid={WEATHER_API_KEY}&units=metric&lang=tr"
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                d = r.json()
                sicaklik = round(d['main']['temp'])
                hissedilen = round(d['main']['feels_like'])
                nem = d['main']['humidity']
                durum = WEATHER_HAVA_DURUMU_TR.get(d['weather'][0]['description'], d['weather'][0]['description'])
                return f"{d['name']}'da şu an {sicaklik} derece, {durum}. Hissedilen {hissedilen} derece, nem %{nem}."
            elif r.status_code == 404:
                return f"Üzgünüm {USER}, bu şehri bulamadım."
            else:
                return f"Hava durumu alınamadı {USER}, lütfen tekrar deneyin."
        except:
            return f"İnternet bağlantısı yok {USER}, hava durumu alınamıyor."
    if intent_tag == 'youtube_genel':
        webbrowser.open('https://www.youtube.com')
        return f"YouTube açılıyor {USER}, keyifli seyirler."
    if intent_tag == 'youtube_arama':
        noise = ['youtubeda', 'youtubede', 'youtube', 'ara', 'aç', 'bul', 'izlemek',
                 'istiyorum', 'arat', 'video', 'izle', 'göster', 'getir', 'hadi', 'haydi',
                 'nova', 'lütfen', 'diye', 'şeklinde', 'ile', 'için', 'bir', 'bana', 'gir', 've']
        q = query_temizle(user_text, noise)
        if q:
            webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            return f"{q} YouTube'da aranıyor {USER}."
        webbrowser.open('https://www.youtube.com')
        return "YouTube açılıyor efendim."
    if intent_tag == 'google_arama':
        noise = ['googleda', 'googlede', 'google', 'ara', 'aç', 'bul', 'internette', 'arat',
                 'araştır', 'araştırmak', 'istiyorum', 'nova', 'lütfen', 'hadi', 'haydi',
                 'diye', 'şeklinde', 'ile', 'için', 'bir', 'bana', 'gir', 've', 'internet', 'tarayıcı', 'web']
        q = query_temizle(user_text, noise)
        if q:
            webbrowser.open(f"https://www.google.com/search?q={q}")
            return f"{q} Google'da aranıyor {USER}."
        webbrowser.open('https://www.google.com')
        return "Google açılıyor efendim."
    if intent_tag == 'sistem_kapat':
        return "KAPAT"
    return None


# ════════════════════════════════════════════════════════
#  ARAYÜZ
# ════════════════════════════════════════════════════════

class NovaApp(tk.Tk): # Tkinter ana penceresinin oluşturulması, boyutlandırılması ve kullanıcı kontrolünün yapıldığı sınıf başlatıcısı
    def __init__(self):
        super().__init__()
        self.title("Nova")
        self.geometry("860x640")
        self.minsize(700, 500)
        self.configure(bg=BG)
        self.resizable(True, True)

        try:
            self.iconbitmap("nova_icon.ico")
        except:
            pass

        self.USER = ""
        self.ses_modu = False
        self.dinleniyor = False

        profile = load_user_profile()
        if profile:
            self.USER = profile['full_name']
            self._build_main()
        else:
            self._build_karsilama()

    def _build_karsilama(self): # Kullanıcı bilgisayarda ilk kez Nova'yı açıyorsa çalışacak olan kayıt ekranı arayüz
        self._clear()
        f = tk.Frame(self, bg=BG)
        f.place(relx=0.5, rely=0.5, anchor='center')

        tk.Label(f, text="N O V A", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 38, "bold")).pack(pady=(0, 4))
        tk.Label(f, text="Kişisel Yapay Zeka Asistanı", bg=BG, fg=TEXT_DIM,
                 font=("Segoe UI", 11)).pack(pady=(0, 40))

        tk.Label(f, text="Adınız nedir?", bg=BG, fg=TEXT,
                 font=("Segoe UI", 12)).pack(anchor='w')
        self._name_entry = tk.Entry(f, bg=BG_INPUT, fg=TEXT, insertbackground=ACCENT,
                                    relief='flat', font=("Segoe UI", 13),
                                    width=28, bd=0, highlightthickness=1,
                                    highlightbackground=BORDER, highlightcolor=ACCENT)
        self._name_entry.pack(pady=(6, 20), ipady=8, ipadx=10)

        tk.Label(f, text="Cinsiyetiniz?", bg=BG, fg=TEXT,
                 font=("Segoe UI", 12)).pack(anchor='w')
        self._gender_var = tk.StringVar(value='e')
        rf = tk.Frame(f, bg=BG)
        rf.pack(anchor='w', pady=(6, 30))
        for val, lbl in [('e', 'Erkek'), ('k', 'Kadın')]:
            tk.Radiobutton(rf, text=lbl, variable=self._gender_var, value=val,
                           bg=BG, fg=TEXT, selectcolor=BG_INPUT,
                           activebackground=BG, activeforeground=ACCENT,
                           font=("Segoe UI", 11)).pack(side='left', padx=(0, 20))

        btn = tk.Button(f, text="Başla  →", bg=ACCENT, fg=BG,
                        font=("Segoe UI", 12, "bold"), relief='flat',
                        cursor='hand2', bd=0, padx=24, pady=10,
                        command=self._kaydet_profil,
                        activebackground="#6ba3ff", activeforeground=BG)
        btn.pack()

    def _kaydet_profil(self): # Başla butonuna basıldığında yazılan ismin doğrulanması ve dosya sistemine kaydedilmesi
        name = self._name_entry.get().strip()
        if not name:
            return
        profile = save_user_profile(name, self._gender_var.get())
        self.USER = profile['full_name']
        self._build_main()

    def _build_main(self): # Ana sohbet ekranının, bilgi çubuğunun ve mesajların döküleceği Canvas yapısının kurulması
        self._clear()
        #ÜST BAR
        topbar = tk.Frame(self, bg=BG_PANEL, height=56)
        topbar.pack(fill='x', side='top')
        topbar.pack_propagate(False)

        tk.Label(topbar, text="◈ NOVA", bg=BG_PANEL, fg=ACCENT,
                 font=("Segoe UI", 16, "bold")).pack(side='left', padx=20)

        self._durum_label = tk.Label(topbar, text="● Hazır", bg=BG_PANEL,
                                     fg=SUCCESS, font=("Segoe UI", 10))
        self._durum_label.pack(side='left', padx=4)

        tk.Label(topbar, text=self.USER, bg=BG_PANEL, fg=TEXT_DIM,
                 font=("Segoe UI", 10)).pack(side='right', padx=20)

        self._mod_label = tk.Label(topbar, text="🔊 Sesli", bg=BG_PANEL,
                                   fg=ACCENT, font=("Segoe UI", 10))
        self._mod_label.pack(side='right', padx=(0, 12))

        #CHAT ALANI
        chat_frame = tk.Frame(self, bg=BG)
        chat_frame.pack(fill='both', expand=True, padx=0, pady=0)

        self._canvas = tk.Canvas(chat_frame, bg=BG, bd=0,
                                 highlightthickness=0, relief='flat')
        scrollbar = tk.Scrollbar(chat_frame, orient='vertical',
                                 command=self._canvas.yview,
                                 bg=BG_PANEL, troughcolor=BG,
                                 activebackground=ACCENT_DIM)
        self._canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self._canvas.pack(side='left', fill='both', expand=True)

        self._msg_frame = tk.Frame(self._canvas, bg=BG)
        self._canvas_window = self._canvas.create_window(
            (0, 0), window=self._msg_frame, anchor='nw')

        self._msg_frame.bind('<Configure>', self._on_frame_configure)
        self._canvas.bind('<Configure>', self._on_canvas_configure)
        self._canvas.bind_all('<MouseWheel>', self._on_mousewheel)

        #alt bar
        bottom = tk.Frame(self, bg=BG_PANEL, height=70)
        bottom.pack(fill='x', side='bottom')
        bottom.pack_propagate(False)

        #buton frame
        btn_frame = tk.Frame(bottom, bg=BG_PANEL)
        btn_frame.pack(side='left', padx=16, pady=14)

        # Mikrofon butonu
        self._mic_frame = tk.Frame(btn_frame, bg="#1a2744",
                                   highlightthickness=2, highlightbackground=BORDER)
        self._mic_frame.pack(side='left', padx=4)

        self._mic_btn = tk.Button(
            self._mic_frame, text="🎤", bg="#1a2744", fg="#6ba3ff",
            font=("Segoe UI Emoji", 18), relief='flat', bd=0,
            cursor='hand2', padx=12, pady=8,
            command=self._toggle_ses,
            activebackground="#2a3754", activeforeground="#8fc3ff"
        )
        self._mic_btn.pack()
        self._mic_btn.bind('<Enter>', lambda e: self._mic_btn.config(bg="#2a3754", fg="#8fc3ff"))
        self._mic_btn.bind('<Leave>', lambda e: self._mic_btn.config(
            bg=ACCENT if self.dinleniyor else "#1a2744",
            fg=BG if self.dinleniyor else "#6ba3ff"
        ))

        # Sessiz mod butonu
        self.sessiz_mod = False
        self._sessiz_frame = tk.Frame(btn_frame, bg="#1a2744",
                                      highlightthickness=2, highlightbackground=BORDER)
        self._sessiz_frame.pack(side='left', padx=4)

        self._sessiz_btn = tk.Button(
            self._sessiz_frame, text="🔊", bg="#1a2744", fg="#6ba3ff",
            font=("Segoe UI Emoji", 16), relief='flat', bd=0,
            cursor='hand2', padx=12, pady=8,
            command=self._toggle_sessiz,
            activebackground="#2a3754", activeforeground="#8fc3ff"
        )
        self._sessiz_btn.pack()
        self._sessiz_btn.bind('<Enter>', lambda e: self._sessiz_btn.config(bg="#2a3754", fg="#8fc3ff"))
        self._sessiz_btn.bind('<Leave>', lambda e: self._sessiz_btn.config(
            bg=ACCENT_DIM if self.sessiz_mod else "#1a2744",
            fg=ACCENT if self.sessiz_mod else "#6ba3ff"
        ))

        # Yazı girişi
        input_frame = tk.Frame(bottom, bg=BG_INPUT,
                               highlightthickness=1,
                               highlightbackground=BORDER,
                               highlightcolor=ACCENT)
        input_frame.pack(side='left', fill='both', expand=True, pady=14)

        self._entry = tk.Text(input_frame, height=1, bg=BG_INPUT, fg=TEXT,
                              insertbackground=ACCENT, relief='flat',
                              font=("Segoe UI", 12), bd=0, wrap='word',
                              padx=12, pady=10)
        self._entry.pack(fill='both', expand=True)
        self._entry.bind('<Return>', self._gonder)
        self._entry.bind('<Shift-Return>', lambda e: None)

        # Gönder butonu
        send_frame = tk.Frame(bottom, bg=ACCENT, highlightthickness=0)
        send_frame.pack(side='left', padx=(8, 16), pady=14)

        send_btn = tk.Button(
            send_frame, text="→", bg=ACCENT, fg=BG,
            font=("Segoe UI", 18, "bold"), relief='flat', bd=0,
            cursor='hand2', padx=16, pady=8,
            command=lambda: self._gonder(None),
            activebackground="#6ba3ff", activeforeground=BG
        )
        send_btn.pack()
        send_btn.bind('<Enter>', lambda e: send_btn.config(bg="#6ba3ff"))
        send_btn.bind('<Leave>', lambda e: send_btn.config(bg=ACCENT))

        # Açılış mesajı
        acilis = random.choice([
            f"Merhaba {self.USER}, sistemlerim hazır. Buyurun efendim.",
            f"{selam_vakti()} {self.USER}, Nova aktif. Size nasıl yardımcı olabilirim?",
            f"Hoş geldiniz {self.USER}, sizi dinliyorum.",
            f"Nova hazır {self.USER}, emrinizdeyim.",
        ])
        self.after(400, lambda: self._nova_mesaj(acilis, sesli=True))
        self._entry.focus()

    def _on_frame_configure(self, e):
        self._canvas.configure(scrollregion=self._canvas.bbox('all'))

    def _on_canvas_configure(self, e):
        self._canvas.itemconfig(self._canvas_window, width=e.width)

    def _on_mousewheel(self, e):
        self._canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

    def _scroll_bottom(self):
        self._canvas.update_idletasks()
        self._canvas.yview_moveto(1.0)

    def _nova_mesaj(self, text, sesli=False):
        self._mesaj_ekle(text, taraf='nova')
        if sesli and text != "KAPAT" and not self.sessiz_mod:
            threading.Thread(target=speak_audio, args=(text,), daemon=True).start()

    def _kullanici_mesaj(self, text):
        self._mesaj_ekle(text, taraf='kullanici')

    def _mesaj_ekle(self, text, taraf):
        renk = NOVA_BALOON if taraf == 'nova' else USER_BALOON
        fg = TEXT
        anchor = 'w' if taraf == 'nova' else 'e'
        prefix = "◈  " if taraf == 'nova' else ""

        satir_frame = tk.Frame(self._msg_frame, bg=BG)
        satir_frame.pack(fill='x', padx=16, pady=4)

        baloon = tk.Frame(satir_frame, bg=renk,
                          highlightthickness=1,
                          highlightbackground=BORDER)
        baloon.pack(anchor=anchor, padx=4)

        lbl = tk.Label(baloon, text=prefix + text, bg=renk, fg=fg,
                       font=("Segoe UI", 11), wraplength=520,
                       justify='left', padx=14, pady=10)
        lbl.pack()

        self.after(50, self._scroll_bottom)

    def _durum_goster(self, text, renk=TEXT_DIM):
        self._durum_label.config(text=text, fg=renk)

    def _gonder(self, event):
        if event and event.state & 0x1:
            return
        text = self._entry.get("1.0", "end-1c").strip()
        if not text:
            return "break"
        self._entry.delete("1.0", "end")
        self._kullanici_mesaj(text)
        threading.Thread(target=self._isle, args=(text,), daemon=True).start()
        return "break"

    def _isle(self, text):
        self._durum_goster("● Düşünüyor...", ACCENT)
        intent_tag = get_intent(text)

        if intent_tag is None:
            cevap = random.choice([
                f"Bunu tam anlayamadım {self.USER}, farklı söyler misiniz?",
                "Anlayamadım efendim, biraz farklı ifade edebilir misiniz?",
                f"Bu isteği anlayamadım {self.USER}, tekrar söyler misiniz?"
            ])
            self.after(0, lambda: self._nova_mesaj(cevap, sesli=True))
            self.after(0, lambda: self._durum_goster("● Hazır", SUCCESS))
            return

        aksiyon = handle_action(intent_tag, text, self.USER)

        if aksiyon == "KAPAT":
            kap = random.choice([
                f"Görüşmek üzere {self.USER}, iyi çalışmalar.",
                f"Hoşça kalın {self.USER}, görüşürüz.",
                f"İyi günler {self.USER}, Nova kapanıyor."
            ])
            self.after(0, lambda: self._nova_mesaj(kap, sesli=True))
            self.after(0, lambda: self._durum_goster("● Kapatılıyor", DANGER))
            self.after(5000, self.destroy)

            return

        if aksiyon:
            self.after(0, lambda a=aksiyon: self._nova_mesaj(a, sesli=True))
        else:
            cevap = get_response(intent_tag, self.USER)
            if cevap:
                self.after(0, lambda c=cevap: self._nova_mesaj(c, sesli=True))

        self.after(0, lambda: self._durum_goster("● Hazır", SUCCESS))

    def _toggle_sessiz(self):
        self.sessiz_mod = not self.sessiz_mod
        if self.sessiz_mod:
            self._sessiz_btn.config(text="🔇", bg=ACCENT_DIM, fg=ACCENT)
            self._sessiz_frame.config(bg=ACCENT_DIM, highlightbackground=ACCENT)
            self._mod_label.config(text="🔇 Sessiz", fg=TEXT_DIM)
        else:
            self._sessiz_btn.config(text="🔊", bg="#1a2744", fg="#6ba3ff")
            self._sessiz_frame.config(bg="#1a2744", highlightbackground=BORDER)
            self._mod_label.config(text="🔊 Sesli", fg=ACCENT)

    def _toggle_ses(self):
        if self.dinleniyor:
            self.dinleniyor = False
            self._mic_btn.config(bg="#1a2744", fg="#6ba3ff")
            self._mic_frame.config(bg="#1a2744", highlightbackground=BORDER)
            self._durum_goster("● Hazır", SUCCESS)
        else:
            self.dinleniyor = True
            self._mic_btn.config(bg=ACCENT, fg=BG)
            self._mic_frame.config(bg=ACCENT, highlightbackground=ACCENT)
            self._durum_goster("● Dinleniyor...", ACCENT)
            threading.Thread(target=self._dinle, daemon=True).start()

    def _dinle(self):
        recognizer = sr.Recognizer()
        while self.dinleniyor:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.2)
                try:
                    audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)
                    text = recognizer.recognize_google(audio, language='tr-TR')
                    self.after(0, lambda t=text: self._kullanici_mesaj(t))
                    self.dinleniyor = False
                    self.after(0, lambda: self._mic_btn.config(bg="#1a2744", fg="#6ba3ff"))
                    self.after(0, lambda: self._mic_frame.config(bg="#1a2744", highlightbackground=BORDER))
                    self._isle(text.lower())
                    return
                except sr.WaitTimeoutError:
                    continue
                except sr.UnknownValueError:
                    continue
                except sr.RequestError:
                    self.after(0, lambda: self._nova_mesaj(
                        "Ses servisi şu an çalışmıyor.", sesli=False))
                    break
        self.dinleniyor = False
        self.after(0, lambda: self._mic_btn.config(bg="#1a2744", fg="#6ba3ff"))
        self.after(0, lambda: self._mic_frame.config(bg="#1a2744", highlightbackground=BORDER))
        self.after(0, lambda: self._durum_goster("● Hazır", SUCCESS))

    def _clear(self):
        for w in self.winfo_children():
            w.destroy()


if __name__ == '__main__':
    app = NovaApp()
    app.mainloop()