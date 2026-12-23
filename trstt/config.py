"""Tüm ayarlar, güven eşikleri ve Türkçe halüsinasyon kalıpları."""

import re
from dataclasses import dataclass


# ─── Türkçe Whisper Halüsinasyon Kalıpları ────────────────────────────────────
# Whisper'ın sessizlikte veya gürültüde uydurduğu, altyazı ve YouTube kaynaklı
# çıktılar. Kalıplar segmentin TAMAMIYLA eşleşmelidir (fullmatch): içinde
# "youtube" veya ".com" geçen gerçek müşteri cümleleri silinmemelidir.
TURKISH_HALLUCINATION_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"alt\s?yazı(lar)?\W*(m\.?\s?k\.?)?",
        r"m\.\s?k\.?",
        r"subtitles?( by .*)?",
        r"çizgi\s*film",
        r"müzik(\s*çalıyor)?",
        r"(kanal\w*\s+)?abone\s+ol(un|mayı\s+unutmayın)?",
        r"(videoyu\s+)?beğen\w*(\s+ve)?\s+(kanal\w*\s+)?abone\s+ol.*",
        r"iyi\s*seyirler",
        r"teşekkürler",
        r".*izlediğiniz\s*için\s*teşekkür.*",
        r"[\u266a\u266b\U0001F3B5\U0001F3B6\s]+.*",  # müzik sembolleri
    )
]

# Örnek yardımcı prompt: bankacılık terimleri.
# Whisper'ı finansal Türkçe kelime dağarcığına yönlendirir,
# altyazı/çizgi film halüsinasyonlarını bastırır.
BANKING_INITIAL_PROMPT = (
    "Vadeli hesap, vadesiz hesap, hesap numarası, IBAN, havale, EFT, "
    "kredi kartı, mevduat, faiz oranı, Türk Lirası, TL, hesap bakiyesi, "
    "para transferi, gönder, transfer et, yatır, çek, öde, sorgula, "
    "ödeme, taksit, döviz kuru, müşteri, bakiye, vadeli, vadesiz, FAST."
)


@dataclass
class STTConfig:
    """STT ayarları."""

    # ── Model ──────────────────────────────────────────────────
    whisper_model: str = "large-v3"
    device: str = "auto"  # auto: ekran kartı varsa cuda, yoksa cpu
    compute_type: str = "auto"  # auto: cuda için float16, cpu için int8

    # ── Ses ────────────────────────────────────────────────────
    sample_rate: int = 16000
    max_buffer_s: float = 15.0  # Konuşma bu süreyi aşarsa parça parça çevrilir
    pre_roll_s: float = 0.5  # Konuşma başlamadan önce tutulan ses (ilk hece kaybolmasın)
    speech_threshold: float = 0.5  # Konuşma sayılma eşiği (0-1), düştükçe daha duyarlı
    end_of_speech_s: float = 1.2  # Konuşma sonu sessizlik eşiği (saniye) - Nefes alma/düşünme payı için 1.2s idealdir.
    live_preview: bool = True  # Konuşurken geçici metin göster (saniyede bir hızlı çeviri)

    # ── Whisper Ayarları ───────────────────────────────────────
    beam_size: int = 5  # Büyüdükçe yavaşlar; 1 en hızlısıdır
    temperature: float = 0.0  # Deterministik çıktı
    language: str = "tr"
    vad_filter: bool = True
    vad_min_silence_ms: int = 200  # VAD sessizlik eşiği
    word_timestamps: bool = True  # Hizalama zorunluluğu → halüsinasyon azaltır
    suppress_blank: bool = True  # Boş token bastırma
    condition_on_previous_text: bool = False  # Geri besleme döngüsünü kır

    # Yardımcı prompt: modele alanınızın terimlerini ipucu olarak verir
    use_initial_prompt: bool = False  # True → açık, False → kapalı
    initial_prompt: str = BANKING_INITIAL_PROMPT  # Kendi metninizi de yazabilirsiniz

    # ── Güven Eşikleri ─────────────────────────────────────────
    no_speech_threshold: float = 0.6  # Whisper'ın varsayılanı; konuşmayı zaten VAD doğruluyor
    avg_logprob_threshold: float = -0.7  # Bankacılık için sıkı
    compression_ratio_max: float = 2.0  # Üstü: aynı kelime çok tekrarlanmış, doğrulama istenir
    accept_confidence: float = 0.75  # ≥ 0.75 → ACCEPTED
    low_confidence_min: float = 0.50  # 0.50-0.74 → LOW_CONFIDENCE, < 0.50 → REJECTED
