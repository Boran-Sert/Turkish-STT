<p align="center">
  <img src="https://raw.githubusercontent.com/Boran-Sert/Turkish-STT/main/assets/banner.svg" alt="trstt: Türkçe konuşmayı canlı metne çevirir" width="820">
</p>

<p align="center">
  <a href="https://pypi.org/project/trstt/"><img alt="PyPI sürümü" src="https://img.shields.io/pypi/v/trstt?color=0891b2&label=pypi&cacheSeconds=3600"></a>
  <img alt="Python 3.10 ve üstü" src="https://img.shields.io/badge/python-3.10%2B-0891b2">
  <a href="https://github.com/Boran-Sert/Turkish-STT/actions/workflows/release.yml"><img alt="Test ve yayın durumu" src="https://github.com/Boran-Sert/Turkish-STT/actions/workflows/release.yml/badge.svg"></a>
  <a href="https://github.com/Boran-Sert/Turkish-STT#ölçümler"><img alt="OpenAI Whisper'dan 1,8 kat hızlı" src="https://img.shields.io/badge/h%C4%B1z-Whisper%27dan%201%2C8%20kat-34d399"></a>
  <a href="https://github.com/Boran-Sert/Turkish-STT/blob/main/LICENSE"><img alt="Lisans: MIT" src="https://img.shields.io/badge/lisans-MIT-34d399"></a>
</p>

Mikrofondan gelen Türkçe konuşmayı bilgisayarınızda metne çeviren bir Python kütüphanesi. Altında [faster-whisper](https://github.com/SYSTRAN/faster-whisper) ve Whisper large-v3 modeli çalışır. Üzerine konuşurken akan geçici metin, konuşma sonu tespiti, halüsinasyon filtresi ve her sonuç için bir güven durumu ekler.

Whisper sessizlikte veya gürültüde "Altyazı M.K." ya da "İzlediğiniz için teşekkürler" gibi hiç söylenmemiş cümleler üretebilir (halüsinasyon). Bankacılık gibi alanlarda yanlış metin, metin çıkmamasından daha risklidir. Bu yüzden proje emin olmadığı sonucu onaylamaz.

## Kurulum

Python 3.10 veya üstü gerekir.

```bash
pip install "trstt[cuda]"   # Windows ve NVIDIA ekran kartı (CUDA kütüphaneleri dahil, yaklaşık 1,2 GB)
pip install trstt           # ekran kartı olmadan
```

Linux'ta GPU için CUDA 12 ve cuDNN 9 kütüphanelerinin sistemde kurulu olması gerekir.

Model ilk çalıştırmada indirilir (large-v3 için yaklaşık 3 GB). Ekran kartı yoksa large-v3 gerçek zamana yetişemez, daha küçük bir model seçin: `STT(whisper_model="small")`.

## Kullanım

```python
from trstt import STT, TranscriptionStatus

stt = STT()

for sonuc in stt.stream():
    if sonuc.status == TranscriptionStatus.PREVIEW:
        print("...", sonuc.text)  # geçici metin, yalnızca göstermek için
    elif sonuc.status == TranscriptionStatus.ACCEPTED:
        print(sonuc.text)
    elif sonuc.status == TranscriptionStatus.LOW_CONFIDENCE:
        print("Doğru mu anladım?", sonuc.text)
    elif sonuc.status == TranscriptionStatus.REJECTED:
        print("Anlayamadım, tekrar eder misiniz?")
```

Döngüden `break` ile çıkınca mikrofon kapanır. `STT` nesnesini bir kez oluşturup saklayın, çünkü model o sırada yüklenir. Sonraki `stream()` çağrıları beklemeden başlar.

Kısa konuşmalar tek sonuç olarak gelir. 15 saniyeyi aşan konuşma parça parça çevrilir ve son parçada `is_final=True` olur. İşlem yapan bir uygulama parçaları biriktirip bu son parçayı beklemelidir, çünkü kullanıcı "gönder" dedikten sonra "vazgeçtim" diyebilir.

| Durum | Anlamı |
|---|---|
| `ACCEPTED` | Güven skoru yeterli |
| `LOW_CONFIDENCE` | Doğrulama isteyin: skor düşük, aynı kelime çok tekrarlanmış ya da cümlenin bir kısmı anlaşılamadı (`is_incomplete`) |
| `REJECTED` | Anlaşılamadı, kullanıcıdan tekrar isteyin |
| `PREVIEW` | Konuşurken gelen geçici metin. Kelimeler değişebilir, işlem yapmak için kullanmayın |
| `SILENCE` | Metin yok. Yalnızca uzun bir konuşmanın bittiğini bildirmek için gelir |

## Nasıl çalışır

1. Ses 0,1 saniyelik bloklarla okunur. Her blokta konuşma olup olmadığına Silero VAD karar verir.
2. Konuşma başlayınca ses biriktirilir ve yaklaşık saniyede bir hızlıca çevrilip geçici metin olarak gösterilir. 1,2 saniye sessizlik olursa konuşma bitmiş kabul edilir.
3. Biriken ses asıl ayarlarla bir kez daha çevrilir.
4. Bilinen halüsinasyon kalıpları atılır. Güven değerleri düşük olan segmentler ayrılır ve sonuç buna göre işaretlenir.

## Ayarlar

Ayarlar `STT` oluşturulurken verilir:

```python
stt = STT(
    beam_size=1,
    use_initial_prompt=True,
    initial_prompt="Reçete, tahlil, randevu, poliklinik",
)
```

Tamamı [`trstt/config.py`](https://github.com/Boran-Sert/Turkish-STT/blob/main/trstt/config.py) içindedir. En sık değiştirilenler:

| Ayar | Etkisi |
|---|---|
| `device` | `auto` (varsayılan), `cuda` ya da `cpu` |
| `compute_type` | `int8_float16`, `float16`'dan daha az GPU belleği kullanır |
| `beam_size` | Küçüldükçe hızlanır |
| `speech_threshold` | Kısık sesler kaçıyorsa düşürün, gürültü konuşma sanılıyorsa yükseltin |
| `live_preview` | Kapatılırsa geçici metin gelmez, GPU daha az çalışır |
| `end_of_speech_s` | Kısaldıkça sonuç erken gelir, ama duraksayan konuşmacı bölünebilir |
| `use_initial_prompt` | Yardımcı promptu açar (`True`) ya da kapatır (`False`, varsayılan) |
| `initial_prompt` | Yardımcı promptun metni: alanınızın terimleri. Örnek olarak bankacılık terimleri yazılı |

## Ölçümler

trstt, OpenAI Whisper ile aynı doğruluk düzeyinde ve yaklaşık 1,8 kat hızlı çıktı. İki sistem de Google FLEURS Türkçe test bölümündeki 743 kaydı aynı modelle (large-v3, float16) ve aynı beam genişliğiyle (5) çevirdi. Test RTX 4060 (8 GB) ekran kartında, Aralık 2026'da yapıldı.

| | trstt | OpenAI Whisper |
|---|---|---|
| Kelime hata oranı (WER) | %5,70 | %5,07 |
| Bir kayıt hariç WER (aşağıda açıklandı) | %5,08 | %5,08 |
| Karakter hata oranı (CER) | %2,02 | %1,37 |
| Kayıt başına ortalama süre | 1,29 sn | 2,37 sn |
| Kayıtların %95'i şu sürede bitti | 2,17 sn | 3,67 sn |
| 1 saniyelik sesin işlenme süresi (RTF) | 0,10 sn | 0,19 sn |
| GPU belleği | 3,3 GB | 3,6 GB |
| Boş dönen kayıt | 0 | 0 |

![trstt ve OpenAI Whisper karşılaştırması](https://raw.githubusercontent.com/Boran-Sert/Turkish-STT/main/benchmark_charts.png)

**Doğruluk.** WER farkı tek bir kayıttan geliyor. 20 saniyelik bu kayıtta model takıldı ve aynı cümleyi tekrar tekrar yazdı, tek başına 81 hata çıkardı. Kalan 742 kayıtta trstt 659, Whisper 658 kelime hatası yaptı, yani fark bir kelime. Böyle takılan metinler `ACCEPTED` olmaz, doğrulama istenir.

**Hız.** trstt 743 kaydın 742'sinde daha hızlıydı. Kazancın kaynağı faster-whisper'ın kullandığı CTranslate2 motoru. Ölçülen süre çeviri süresidir. Canlı kullanımda buna konuşmanın bittiğini anlamak için beklenen 1,2 saniye eklenir.

**Yöntem.** trstt, mikrofondakiyle aynı yoldan (`stream()`) ölçüldü, geçici metin kapalıydı. Whisper'ın ağırlıkları float16'ya çevrildi, çünkü varsayılan float32 haliyle 8 GB belleğe sığmıyor.

Testi kendiniz çalıştırmak için (PyTorch'un CUDA sürümü gerekir):

```bash
git clone https://github.com/Boran-Sert/Turkish-STT.git
cd Turkish-STT
pip install -e ".[cuda,benchmark]"
python benchmark.py
```

## Sınırlar

- Geçici metin yaklaşık saniyede bir güncellenir ve değişebilir. Kesin metin, konuşma bitince ya da 15 saniyelik parça dolunca gelir.
- Konuşmacı ayırt etmez ve arka plan gürültüsünü temizlemez.
- Halüsinasyonu azaltır, sıfırlamaz. Kalıp listesinde olmayan uydurma bir cümle geçebilir.
- Model nadiren takılıp aynı cümleyi tekrarlayabilir (testte 743 kayıtta bir kez). Bu metinler `LOW_CONFIDENCE` olarak işaretlenir.
- Şimdilik yalnızca mikrofonu dinler. Ses dosyası ve dışarıdan ses akışı desteği planlanıyor.
- FLEURS okuma sesi içerir. Telefon hattı ve çağrı merkezi sesinde başarı ayrıca ölçülmelidir.

## Geliştirme

```bash
pip install -e ".[cuda]" pytest
python main.py   # mikrofonla dene
pytest
```

`main`'e push edilince testler çalışır ve gerekiyorsa yeni sürüm PyPI'a yüklenir. Sürümü commit mesajı belirler: `fix: ...` 0.0.1, `feat: ...` 0.1.0, `feat!: ...` 1.0.0 artırır. Diğer mesajlar (`docs:`, `chore:` gibi) sürüm çıkarmaz.

## Lisans

MIT
