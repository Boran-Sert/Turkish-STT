"""
Bu projeyi OpenAI Whisper ile aynı FLEURS (tr_tr) kayıtlarında karşılaştırır.

    python benchmark.py                 # test bölümünün tamamı
    python benchmark.py --samples 100   # hızlı deneme
    python benchmark.py --beam 16       # farklı beam genişliği

Bizim sistem, mikrofondakiyle aynı yoldan (stream) ölçülür. Çıktılar:
benchmark_raw_results.csv, benchmark_results.md, benchmark_charts.png
"""

import argparse
import csv
import gc
import re
import time

import numpy as np

SR = 16000
OURS, VANILLA = "trstt", "OpenAI Whisper"
COLORS = {OURS: "#257de0", VANILLA: "#e8833a"}


# num2words sayıları bitişik yazar (onyedi), kayıt metinleri ayrı (on yedi)
NUMBER_WORDS = re.compile(
    "sıfır|bir|iki|üç|dört|beş|altmış|altı|yedi|sekiz|dokuz|yirmi|otuz|kırk|elli|yetmiş"
    "|seksen|doksan|yüz|bin|milyon|milyar|trilyon|on"
)


def number_to_text(number: int) -> str:
    from num2words import num2words

    text = num2words(number, lang="tr")
    words = NUMBER_WORDS.findall(text)
    return " ".join(words) if "".join(words) == text.replace(" ", "") else text


def normalize_text(text: str) -> str:
    """Küçük harf, noktalama temizliği ve sayıların okunuşa çevrilmesi."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\b\d+\b", lambda m: number_to_text(int(m.group())), text)
    return re.sub(r"\s+", " ", text).strip()


def vram_mb() -> float:
    """Ekran kartında o an kullanılan toplam bellek (MB)."""
    import pynvml

    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2**20


def load_ours(beam: int):
    from trstt import STT, TranscriptionStatus

    stt = STT(beam_size=beam, live_preview=False)

    def transcribe(audio):
        audio = np.concatenate([audio, np.zeros(2 * SR, np.float32)])  # konuşma sonu
        blocks = (audio[i : i + SR // 10] for i in range(0, len(audio), SR // 10))
        return " ".join(
            r.text for r in stt.stream(blocks) if r.status != TranscriptionStatus.REJECTED
        )

    return transcribe


def load_vanilla(beam: int):
    import torch
    import whisper
    from trstt import STTConfig

    # Whisper ağırlıkları float32 yükler ve 8 GB karta sığmaz. Karşılaştırma adil
    # olsun diye float16'ya çevriliyor (LayerNorm, Whisper kodu gereği float32 kalır).
    model = whisper.load_model("large-v3", device="cpu").half()
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.float()
    model = model.to("cuda")

    config = STTConfig()
    prompt = config.initial_prompt if config.use_initial_prompt else None

    def transcribe(audio):
        return model.transcribe(
            audio, language="tr", beam_size=beam, temperature=0.0, fp16=True,
            condition_on_previous_text=False, initial_prompt=prompt,
        )["text"]

    return transcribe


def measure(name, load, dataset, beam):
    print(f"\n{name} yükleniyor...")
    baseline = vram_mb()
    transcribe = load(beam)
    transcribe(dataset[0]["audio"]["array"].astype(np.float32))  # ısınma, ölçülmez

    rows = []
    for i, item in enumerate(dataset):
        audio = item["audio"]["array"].astype(np.float32)
        start = time.perf_counter()
        text = transcribe(audio)
        rows.append({
            "model": name,
            "id": i,
            "duration_s": len(audio) / SR,
            "process_s": time.perf_counter() - start,
            "vram_mb": vram_mb() - baseline,
            "ref": normalize_text(item["transcription"]),
            "pred": normalize_text(text),
        })
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(dataset)}")
    return rows


def summarize(rows):
    import jiwer

    refs, preds = [r["ref"] for r in rows], [r["pred"] for r in rows]
    times = [r["process_s"] for r in rows]
    return {
        "Kayıt sayısı": len(rows),
        "WER (%)": jiwer.wer(refs, preds) * 100,
        "CER (%)": jiwer.cer(refs, preds) * 100,
        "Boş dönen kayıt": sum(not p for p in preds),
        "RTF": sum(times) / sum(r["duration_s"] for r in rows),
        "Ortalama süre (sn)": float(np.mean(times)),
        "p95 süre (sn)": float(np.percentile(times, 95)),
        "VRAM (MB)": max(r["vram_mb"] for r in rows),
    }


def write_table(summary, path="benchmark_results.md"):
    def fmt(v):
        return str(v) if isinstance(v, int) else f"{v:.0f}" if v >= 100 else f"{v:.2f}"

    lines = ["| | " + " | ".join(summary) + " |", "|---" * (len(summary) + 1) + "|"]
    for key in summary[OURS]:
        lines.append(f"| {key} | " + " | ".join(fmt(s[key]) for s in summary.values()) + " |")
    table = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(table)
    print("\n" + table)


def draw_charts(rows, summary, path="benchmark_charts.png"):
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
        "text.color": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.labelcolor": "#666666", "font.size": 11,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    names = list(summary)
    panels = [
        ("WER (%)", "Kelime hata oranı, WER (%)", "{:.2f}"),
        ("RTF", "1 saniyelik sesin işlenme süresi, RTF (sn)", "{:.3f}"),
        ("VRAM (MB)", "GPU bellek kullanımı (MB)", "{:.0f}"),
    ]
    for ax, (key, title, fmt) in zip(axes.flat, panels):
        bars = ax.bar(names, [summary[n][key] for n in names], width=0.45,
                      color=[COLORS[n] for n in names])
        ax.bar_label(bars, fmt=fmt, padding=4, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=12)
        ax.margins(y=0.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)

    ax = axes.flat[3]
    for name in names:
        points = [r for r in rows if r["model"] == name]
        ax.scatter([r["duration_s"] for r in points], [r["process_s"] for r in points],
                   s=22, color=COLORS[name], edgecolors="white", linewidths=0.5, label=name)
    ax.set_title("Kayıt uzunluğuna göre işlem süresi", loc="left", fontsize=12)
    ax.set_xlabel("Kayıt uzunluğu (sn)")
    ax.set_ylabel("İşlem süresi (sn)")
    ax.set_ylim(bottom=0)
    ax.grid(color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(frameon=False)

    count = summary[names[0]]["Kayıt sayısı"]
    fig.suptitle(f"FLEURS tr_tr, aynı {count} kayıt, large-v3 float16 (düşük daha iyi)",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, help="Kaç kayıt (varsayılan: hepsi)")
    parser.add_argument("--beam", type=int, default=5)
    args = parser.parse_args()

    import torch
    from datasets import Audio, load_dataset

    if not torch.cuda.is_available():
        raise SystemExit("CUDA bulunamadı. PyTorch'un CUDA sürümünü kurun: https://pytorch.org")

    split = f"test[:{args.samples}]" if args.samples else "test"
    dataset = load_dataset("google/fleurs", "tr_tr", split=split,
                           cache_dir="./benchmark_cache", trust_remote_code=True)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SR))

    rows = []
    for name, load in ((OURS, load_ours), (VANILLA, load_vanilla)):
        rows += measure(name, load, dataset, args.beam)
        gc.collect()  # sıradaki model için belleği boşalt
        torch.cuda.empty_cache()
        with open("benchmark_raw_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)

    summary = {n: summarize([r for r in rows if r["model"] == n]) for n in (OURS, VANILLA)}
    write_table(summary)
    draw_charts(rows, summary)


if __name__ == "__main__":
    main()
