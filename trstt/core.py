"""
Türkçe Konuşmadan Metne (STT) motoru.

Felsefe: TAHMİN ETME, REDDET.
  Güven düşükse "Anlayamadım, tekrar eder misiniz?" demek,
  yanlış metin vermekten her zaman daha iyidir.
"""

import os
import shutil
import sys
import sysconfig

# Windows'ta pip/uv ile kurulan CUDA DLL'leri PATH'te aranır
if sys.platform == "win32":
    for _lib in ("cublas", "cudnn"):
        _dll_dir = os.path.join(sysconfig.get_path("platlib"), "nvidia", _lib, "bin")
        if os.path.isdir(_dll_dir):
            os.environ["PATH"] = _dll_dir + os.pathsep + os.environ["PATH"]

# huggingface_hub bu değişkenleri import sırasında okur, önce ayarlanmalı
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_EXPERIMENTAL_WARNING", "1")

import time
import queue
import logging
from dataclasses import replace
from typing import Callable, Iterable, Iterator, Optional

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model

from .config import STTConfig
from .models import TranscriptionResult, TranscriptionStatus
from .filters import HallucinationFilter

logger = logging.getLogger(__name__)

BLOCK_S = 0.1  # Mikrofondan okunan ses bloğunun süresi (saniye)
VAD_WINDOW = 512  # Silero VAD'ın sabit pencere boyu (örnek)


# ═══════════════════════════════════════════════════════════════════════════
# STT — Ana Motor
# ═══════════════════════════════════════════════════════════════════════════


class STT:
    """
    Mikrofondan gerçek zamanlı Türkçe konuşma çevirisi.

        for sonuc in STT().stream():
            print(sonuc.text)

    Özellikler:
      - Model ısınması (JIT derleme için sessiz ses transkripsiyon)
      - Generator arayüzü: stream() sonuçları hazır oldukça yield eder
      - Uzun konuşmayı ses kaybetmeden parça parça çevirme
      - Çok katmanlı halüsinasyon filtresi
      - Silero VAD ile konuşma algılama (sessizliği Whisper'a göndermez)
      - Konuşurken geçici metin (PREVIEW)
      - Güven bazlı sonuç sınıflandırma (ACCEPTED/LOW_CONFIDENCE/REJECTED/SILENCE)
      - Kuyruk taşma koruması
    """

    def __init__(
        self,
        config: Optional[STTConfig] = None,
        on_result: Optional[Callable[[TranscriptionResult], None]] = None,
        **settings,
    ):
        """
        Args:
            config: Tüm ayarlar. Verilmezse varsayılanlar kullanılır.
            on_result: start() ile kullanılır; her sonuçta çağrılır.
            **settings: STTConfig alanları, örn. STT(whisper_model="small").
        """
        config = replace(config or STTConfig(), **settings)
        if config.device == "auto":
            config.device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        if config.compute_type == "auto":
            config.compute_type = "float16" if config.device == "cuda" else "int8"
        self.config = config
        self.on_result = on_result or self._default_callback
        self._filter = HallucinationFilter(config)

        self._prompt = config.initial_prompt if config.use_initial_prompt else None
        self._vad = get_vad_model()  # faster-whisper ile gelen Silero VAD, CPU'da çalışır

        self._audio_queue: queue.Queue = queue.Queue()

        # Model indirme durumunu kontrol et
        local_exists = self._check_local_model_exists(config.whisper_model)
        if local_exists:
            logger.info(
                "Model yerel diskte bulundu. İnternet kontrolü bypass ediliyor (local_files_only=True)."
            )

        # Model yükle
        logger.info(
            "Model yükleniyor: %s (%s/%s)",
            config.whisper_model,
            config.device,
            config.compute_type,
        )
        self._model = WhisperModel(
            config.whisper_model,
            device=config.device,
            compute_type=config.compute_type,
            local_files_only=local_exists,
        )

        # CUDA JIT derlemesini tetikle
        self._warmup()
        logger.info("Pipeline hazır.")

    # ── Model Kontrolü  ─────────────────────────────────────────────────────
    def _check_local_model_exists(self, model_name: str) -> bool:
        """
        Hugging Face cache dizinini kontrol ederek modelin yerelde olup olmadığını denetler.
        """
        # Kullanıcının model indirdiği varsayılan dizin
        cache_dir = os.path.expanduser(r"~/.cache/huggingface/hub")

        # Kısa model isimlerinin repo karşılıkları
        repo_map = {
            "tiny": "Systran/faster-whisper-tiny",
            "tiny.en": "Systran/faster-whisper-tiny.en",
            "base": "Systran/faster-whisper-base",
            "base.en": "Systran/faster-whisper-base.en",
            "small": "Systran/faster-whisper-small",
            "small.en": "Systran/faster-whisper-small.en",
            "medium": "Systran/faster-whisper-medium",
            "medium.en": "Systran/faster-whisper-medium.en",
            "large-v1": "Systran/faster-whisper-large-v1",
            "large-v2": "Systran/faster-whisper-large-v2",
            "large-v3": "Systran/faster-whisper-large-v3",
            "large": "Systran/faster-whisper-large-v3",
        }

        repo_id = repo_map.get(model_name, model_name)
        formatted_repo = f"models--{repo_id.replace('/', '--')}"
        model_path = os.path.join(cache_dir, formatted_repo)

        # Dizin ve snapshot kontrolü
        if os.path.exists(model_path):
            snapshots_dir = os.path.join(model_path, "snapshots")
            if os.path.exists(snapshots_dir) and os.listdir(snapshots_dir):
                return True

        # Doğrudan yerel bir klasör yolu verilmişse
        if os.path.exists(model_name):
            return True

        return False

    # ── Model Isınması ─────────────────────────────────────────────────────

    def _warmup(self):
        """1 saniyelik sessiz ses ile CUDA JIT derlemesini tetikle.
        İlk gerçek transkripsiyon böylece hızlı olur."""
        logger.info("Model ısınma çalıştırılıyor...")
        warmup_audio = np.zeros(self.config.sample_rate, dtype=np.float32)
        try:
            segments, _ = self._model.transcribe(
                warmup_audio,
                language=self.config.language,
                beam_size=1,  # Hızlı ısınma
                vad_filter=False,  # VAD'a gerek yok
            )
            # Jeneratörü tüket → gerçekten çıkarım çalışsın
            for _ in segments:
                pass
            logger.info("Model ısınması tamamlandı.")
        except Exception as e:
            # Isınma çalışmıyorsa gerçek konuşma da çevrilemez, sessizce devam etme
            message = f"Model çalıştırılamadı ({self.config.device}/{self.config.compute_type}): {e}"
            if self.config.device == "cuda":
                message += (
                    '\nCUDA kütüphaneleri için: pip install "trstt[cuda]"'
                    '\nEkran kartı olmadan çalıştırmak için: STT(device="cpu")'
                )
            raise RuntimeError(message) from e

    # ── Ses Giriş Yönetimi ────────────────────────────────────────────────

    def _audio_callback(self, indata, frames, time_info, status):
        """sounddevice callback — veriyi kuyruğa ekle, engelleme yapma."""
        if status:
            logger.warning("Mikrofon hatası: %s", status)
        try:
            self._audio_queue.put_nowait(indata.copy())
        except queue.Full:
            # Kuyruk doluysa en eski chunk'ı at, yenisini ekle
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(indata.copy())
            except queue.Full:
                logger.warning("Audio kuyruk taşması — chunk atlandı")

    def _microphone_blocks(self) -> Iterator[np.ndarray]:
        """Mikrofondan BLOCK_S uzunluğunda bloklar üret."""
        import sounddevice as sd  # Yalnızca mikrofon kullanılırken gerekli

        # Yaklaşık 60 saniyelik ses: çeviri sürerken gelen konuşma burada bekler.
        # Her dinlemede yenilenir, önceki dinlemeden kalan ses karışmaz.
        self._audio_queue = queue.Queue(maxsize=int(60 / BLOCK_S))

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(self.config.sample_rate * BLOCK_S),
            callback=self._audio_callback,
        ):
            logger.info("Mikrofon: %s", sd.query_devices(kind="input")["name"])
            while True:
                try:
                    # Windows'ta timeout olmadan beklerken Ctrl+C çalışmaz
                    block = self._audio_queue.get(timeout=2)
                except queue.Empty:
                    logger.warning("Mikrofondan ses gelmiyor. Windows ses ayarlarını kontrol edin.")
                    continue
                yield block.reshape(-1)

    # ── Transkripsiyon ─────────────────────────────────────────────────────

    def _transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        """Tam filtreleme zinciri ile transkripsiyon çalıştır."""
        start_time = time.perf_counter()

        segments, _info = self._model.transcribe(
            audio,
            language=self.config.language,
            beam_size=self.config.beam_size,
            temperature=self.config.temperature,
            vad_filter=self.config.vad_filter,
            vad_parameters=(
                dict(min_silence_duration_ms=self.config.vad_min_silence_ms)
                if self.config.vad_filter
                else None
            ),
            initial_prompt=self._prompt,
            condition_on_previous_text=self.config.condition_on_previous_text,
            word_timestamps=self.config.word_timestamps,
            suppress_blank=self.config.suppress_blank,
        )

        # segments bir generator: çıkarım burada, tüketilirken çalışır
        valid, rejected = self._filter.filter_segments(segments)
        processing_ms = (time.perf_counter() - start_time) * 1000.0
        return self._filter.build_result(valid, rejected, processing_ms)

    def _preview(self, audio: np.ndarray) -> str:
        """Konuşma sürerken gösterilecek geçici metin: hızlı, tek ihtimalli çeviri."""
        segments, _info = self._model.transcribe(
            audio,
            language=self.config.language,
            beam_size=1,
            temperature=0.0,
            vad_filter=self.config.vad_filter,
            initial_prompt=self._prompt,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(
            s.text.strip()
            for s in segments
            if not self._filter.is_hallucination(s.text)
        )

    def _is_speech(self, recent: np.ndarray, speaking: bool) -> bool:
        """Son sesin sonunda konuşma var mı? Konuşma sürerken eşik biraz düşer."""
        missing = -len(recent) % VAD_WINDOW
        probs = self._vad(np.pad(recent, (missing, 0)))
        threshold = self.config.speech_threshold - (0.15 if speaking else 0.0)
        return float(probs[-4:].max()) >= threshold

    # ── Varsayılan Callback ────────────────────────────────────────────────

    @staticmethod
    def _default_callback(result: TranscriptionResult):
        """Sonucu terminale yazar. Geçici metin aynı satırda güncellenir."""
        width = shutil.get_terminal_size().columns - 1
        if result.status == TranscriptionStatus.PREVIEW:
            print("\r" + result.text[-width:].ljust(width), end="", flush=True)
            return
        print("\r" + " " * width, end="\r")

        if result.status == TranscriptionStatus.REJECTED:
            print("[ANLAŞILAMADI] Tekrar eder misiniz?")
        elif result.text:
            note = " (doğrulama gerekli)" if result.status == TranscriptionStatus.LOW_CONFIDENCE else ""
            more = "" if result.is_final else " ..."
            print(f"[{result.confidence:.0%} | {result.processing_time_ms:.0f}ms] {result.text}{more}{note}")

    # ── Akış ───────────────────────────────────────────────────────────────

    def stream(self, blocks: Optional[Iterable[np.ndarray]] = None) -> Iterator[TranscriptionResult]:
        """
        Ses bloklarını dinler, sonuçları hazır oldukça yield eder.

        Konuşma max_buffer_s'yi aşarsa o ana kadarki parça is_final=False ile
        gelir. Konuşma bitince son parça is_final=True ile gelir. İşlem yapan
        uygulama is_final=True gelene kadar beklemelidir: "gönder" dedikten
        sonra "vazgeçtim" denebilir.

        live_preview açıksa konuşma sürerken PREVIEW durumlu geçici metinler de
        gelir. Bunlar değişebilir, yalnızca ekranda göstermek içindir.

        blocks verilmezse mikrofon dinlenir.
        """
        cfg = self.config
        max_samples = int(cfg.sample_rate * cfg.max_buffer_s)
        pre_roll_samples = int(cfg.sample_rate * cfg.pre_roll_s)
        end_samples = int(cfg.sample_rate * cfg.end_of_speech_s)

        buffer = np.array([], dtype=np.float32)
        recent = buffer  # VAD'ın baktığı son yarım saniye
        since_preview = 0
        speaking = False
        partial_sent = False
        silence = 0

        for block in blocks if blocks is not None else self._microphone_blocks():
            buffer = np.concatenate((buffer, block))

            recent = np.concatenate((recent, block))[-16 * VAD_WINDOW :]
            since_preview += len(block)

            if self._is_speech(recent, speaking):
                if not speaking:
                    logger.info("Konuşma algılandı, dinleniyor...")
                    since_preview = 0  # ilk geçici çeviri için 1 saniyelik konuşma birikmeli
                speaking = True
                silence = 0
            elif speaking:
                silence += len(block)
            else:
                buffer = buffer[-pre_roll_samples:]
                continue

            if silence >= end_samples:
                result = self._transcribe(buffer)
                # Parça gönderildiyse bitiş bilgisi metin boş olsa da iletilir
                if partial_sent or result.status != TranscriptionStatus.SILENCE:
                    yield result
                buffer = buffer[:0]
                speaking = partial_sent = False
                silence = 0
            elif len(buffer) >= max_samples:
                cut = self._quietest_point(buffer)
                result = self._transcribe(buffer[:cut])
                buffer = buffer[cut:]
                if result.status != TranscriptionStatus.SILENCE:
                    result.is_final = False
                    partial_sent = True
                    yield result
            elif (
                cfg.live_preview
                and silence == 0
                and since_preview >= cfg.sample_rate
                and self._audio_queue.empty()  # geride kaldıysak önce sesi yakala
            ):
                since_preview = 0
                text = self._preview(buffer)
                if text:
                    yield TranscriptionResult(
                        text, TranscriptionStatus.PREVIEW, 0.0, 0.0, is_final=False
                    )

        # Kaynak bitti (ör. dosya): kalan konuşmayı da çevir
        if speaking:
            result = self._transcribe(buffer)
            if partial_sent or result.status != TranscriptionStatus.SILENCE:
                yield result

    def _quietest_point(self, audio: np.ndarray) -> int:
        """Kelimeyi ortadan bölmemek için son 2 saniyedeki en sessiz noktayı bul."""
        size = int(self.config.sample_rate * BLOCK_S)
        starts = range(max(size, len(audio) - 20 * size), len(audio) - size + 1, size)
        return min(starts, key=lambda i: float(np.sum(audio[i : i + size] ** 2))) + size // 2

    def start(self):
        """Mikrofonu dinle, her sonucu on_result'a ilet. Ctrl+C ile durur."""
        print("Sistem hazır, konuşmaya başlayın (çıkmak için Ctrl+C)\n")
        try:
            for result in self.stream():
                self.on_result(result)
        except KeyboardInterrupt:
            print("\nÇıkış yapılıyor...")
