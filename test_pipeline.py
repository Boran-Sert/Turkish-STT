"""Müşteriye yanlış işlem yaptırabilecek hatalar için testler. Model ve mikrofon gerekmez."""

from types import SimpleNamespace

import numpy as np
import pytest

from trstt import STT, TranscriptionStatus, core

SR = 16000


def segment(text, logprob=-0.2):
    return SimpleNamespace(
        text=text, start=0.0, end=1.0,
        no_speech_prob=0.02, avg_logprob=logprob, compression_ratio=1.3,
    )


@pytest.fixture
def run(monkeypatch):
    """Verilen sesi STT'den geçirir; sonuçları ve modele giden sesleri döndürür."""

    def _run(audio, segments):
        heard = []

        class FakeModel:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, audio, **kwargs):
                heard.append(audio)
                return iter(segments), None

        monkeypatch.setattr(core, "WhisperModel", FakeModel)
        # Test sesi gerçek konuşma değil: VAD yerine ses var mı diye bakılır
        monkeypatch.setattr(
            STT, "_is_speech", lambda self, recent, speaking: recent[-1] > 0
        )
        stt = STT(live_preview=False)
        heard.clear()  # ısınma çağrısını sayma
        blocks = [audio[i : i + 1600] for i in range(0, len(audio), 1600)]
        return list(stt.stream(blocks)), heard

    return _run


SPEECH = np.concatenate([np.full(SR, 0.1), np.zeros(2 * SR)]).astype(np.float32)


def test_eksik_cumle_onaylanmaz(run):
    results, _ = run(SPEECH, [segment("Beş bin lira gönder."), segment("Yok, vazgeçtim.", -0.75)])
    assert results[0].status == TranscriptionStatus.LOW_CONFIDENCE
    assert results[0].is_incomplete


def test_anlasilmayan_konusma_bildirilir(run):
    results, _ = run(SPEECH, [segment("Beş bin lira gönder.", -0.9)])
    assert [r.status for r in results] == [TranscriptionStatus.REJECTED]


def test_uzun_konusmada_ses_kaybolmaz(run):
    # Her örnek farklı: kaybolan ya da iki kez çevrilen ses fark edilir
    speech = np.linspace(0.1, 0.9, 40 * SR, dtype=np.float32)
    results, heard = run(np.concatenate([speech, np.zeros(2 * SR, np.float32)]), [segment("devam")])
    assert np.array_equal(np.concatenate(heard)[: len(speech)], speech)
    assert [r.is_final for r in results] == [False] * (len(results) - 1) + [True]
    assert len(results) > 1
