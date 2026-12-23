"""
Çok katmanlı halüsinasyon filtreleme motoru.

Katman sırası:
  1. Konuşma algılama       → Konuşma yoksa Whisper'a gönderilmez (core.py)
  2. Whisper VAD            → Silero VAD (transcribe içinde)
  3. Kara Liste             → Türkçe halüsinasyon kalıpları
  4. no_speech_prob         → Yüksekse segment elenir
  5. avg_logprob            → Düşükse segment elenir
  6. compression_ratio      → Yüksekse (çok tekrar) doğrulama istenir
  7. Güven Birleştirme      → Ağırlıklı skor → durum kararı

3. katmanda elenenler gürültü sayılır. 4-5'te elenenler gerçek konuşma
olabilir: sonuç "eksik" işaretlenir, sessizce yutulmaz. Tekrarlı metin silinmez,
çünkü gerçek tekrar ile Whisper'ın takılması metinden ayırt edilemez.
"""

import logging
from typing import List, Tuple

from .config import TURKISH_HALLUCINATION_PATTERNS, STTConfig
from .models import SegmentDetail, TranscriptionResult, TranscriptionStatus

logger = logging.getLogger(__name__)


class HallucinationFilter:
    """Bankacılık düzeyinde çok katmanlı filtreleme."""

    def __init__(self, config: STTConfig):
        self.config = config

    # ── Katman 3: Kara Liste ───────────────────────────────────────────────

    def is_hallucination(self, text: str) -> bool:
        """Türkçe halüsinasyon kara listesine karşı kontrol."""
        text_stripped = text.strip()
        if not text_stripped:
            return True

        for pattern in TURKISH_HALLUCINATION_PATTERNS:
            if pattern.fullmatch(text_stripped.rstrip(" .!")):
                return True
        return False

    # ── Segment Güven Skoru ────────────────────────────────────────────────

    @staticmethod
    def _segment_confidence(no_speech_prob: float, avg_logprob: float,
                            compression_ratio: float) -> float:
        """
        Tek segment için 0.0–1.0 arası güven skoru hesapla.

        Ağırlıklar:
          - avg_logprob   → %50  (en güvenilir sinyal)
          - no_speech_prob → %30  (konuşma var mı?)
          - compression    → %20  (tekrar var mı?)
        """
        # avg_logprob: -0.7 → ~0.3, 0.0 → 1.0
        logprob_score = max(0.0, min(1.0, (avg_logprob + 1.0) / 1.0))

        # no_speech_prob: 0.0 → 1.0, 0.3 → 0.7
        speech_score = 1.0 - no_speech_prob

        # compression_ratio: 1.0 → 1.0, 2.0 → 0.5, 4.0 → 0.25
        compression_score = max(0.0, min(1.0, 1.0 / max(compression_ratio, 0.01)))

        return logprob_score * 0.5 + speech_score * 0.3 + compression_score * 0.2

    # ── Ana Filtreleme ─────────────────────────────────────────────────────

    def _reject_reason(self, seg) -> str:
        """Segment güvenilir değilse nedenini, güvenilirse boş metin döndürür."""
        if seg.no_speech_prob > self.config.no_speech_threshold:
            return f"no_speech_prob {seg.no_speech_prob:.2f}"
        if seg.avg_logprob < self.config.avg_logprob_threshold:
            return f"avg_logprob {seg.avg_logprob:.2f}"
        return ""

    def filter_segments(self, segments) -> Tuple[List[SegmentDetail], List[SegmentDetail]]:
        """
        Whisper segmentlerini filtreden geçir.

        Döner:
            (geçerli_segmentler, anlaşılamayan_segmentler)
        """
        valid: List[SegmentDetail] = []
        rejected: List[SegmentDetail] = []

        for seg in segments:
            if self.is_hallucination(seg.text):
                logger.info("Halüsinasyon elendi: '%s'", seg.text.strip())
                continue

            detail = SegmentDetail(
                text=seg.text.strip(),
                start=seg.start,
                end=seg.end,
                no_speech_prob=seg.no_speech_prob,
                avg_logprob=seg.avg_logprob,
                compression_ratio=seg.compression_ratio,
            )
            reason = self._reject_reason(seg)
            if reason:
                logger.info("Segment elendi (%s)", reason)
                rejected.append(detail)
            else:
                valid.append(detail)

        return valid, rejected

    # ── Sonuç Oluşturma ───────────────────────────────────────────────────

    def build_result(
        self,
        valid: List[SegmentDetail],
        rejected: List[SegmentDetail],
        processing_time_ms: float,
    ) -> TranscriptionResult:
        """Filtrelenmiş segmentlerden TranscriptionResult oluştur."""
        segments = valid or rejected
        if not segments:
            return TranscriptionResult(
                "", TranscriptionStatus.SILENCE, 0.0, processing_time_ms
            )

        confidence = sum(
            self._segment_confidence(s.no_speech_prob, s.avg_logprob, s.compression_ratio)
            for s in segments
        ) / len(segments)

        repeated = any(
            s.compression_ratio > self.config.compression_ratio_max for s in valid
        )

        if not valid or (confidence < self.config.low_confidence_min and not repeated):
            status = TranscriptionStatus.REJECTED
        elif rejected or repeated or confidence < self.config.accept_confidence:
            status = TranscriptionStatus.LOW_CONFIDENCE
        else:
            status = TranscriptionStatus.ACCEPTED

        return TranscriptionResult(
            text=" ".join(s.text for s in segments),
            status=status,
            confidence=confidence,
            processing_time_ms=processing_time_ms,
            segments=segments,
            is_incomplete=bool(rejected),
        )
