"""Türkçe, gerçek zamanlı konuşmadan metne çeviri."""

from .config import BANKING_INITIAL_PROMPT, STTConfig
from .core import STT
from .models import SegmentDetail, TranscriptionResult, TranscriptionStatus

__all__ = [
    "STT",
    "STTConfig",
    "TranscriptionResult",
    "TranscriptionStatus",
    "SegmentDetail",
    "BANKING_INITIAL_PROMPT",
]
