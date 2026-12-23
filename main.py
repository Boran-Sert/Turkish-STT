"""Mikrofonu dinleyip sonuçları terminale yazan örnek. Tüm ayarlar: trstt/config.py"""

import logging

from trstt import STT

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    # Ayar değiştirmek için örnek: STT(beam_size=1, live_preview=False)
    STT().start()
