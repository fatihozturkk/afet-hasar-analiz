# Afet Sonrası Uydu ve İHA Görüntülerinden Yapı Hasarı ve Yol Kapanma Analizi

Afet sonrası alınan uydu ve İHA görüntülerinde yol sürekliliğinin bozulduğu (enkaz/molozla kapanan) bölgeleri ve yüksek frekanslı yapısal doku bozulması gösteren alanları klasik görüntü işleme yöntemleriyle tespit edip `0–100` arası öncelik skorlaması üreten modüler analiz projesi.

## Proje Amacı

- Dış veri setine bağımlı kalmadan sentetik bir afet bölgesi test görüntüsü üretmek,
- Görüntü ön işleme, koyu yol şeridi çıkarımı ve yol kesintisi tespiti yapmak,
- Grid tabanlı doku düzensizliği ile yol kapanma yoğunluğunu birleştirerek müdahale önceliği haritası oluşturmak.

## Klasör Yapısı

```text
afet-hasar-analiz/
├── data/
│   └── samples/
│       └── test_bolge.png      # Sentetik 800x600 test görüntüsü
├── outputs/                    # Üretilen risk haritası çıktıları (Git hariç)
├── scripts/
│   └── generate_sample.py      # Sentetik afet bölgesi görüntü üreticisi
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Yükleme, ölçekleme, gri dönüşüm, CLAHE, bilateral filtre
│   ├── road_analysis.py        # Koyu yol maskesi ve yatay yol kesintisi tespiti
│   ├── damage_metrics.py       # Grid doku/kesinti skorlama ve görsel risk haritası
│   └── pipeline.py             # Uçtan uca analiz hattı (run_analysis)
├── main.py                     # Komut satırı çalıştırma noktası
├── requirements.txt            # Proje bağımlılıkları
└── README.md
```

## Kurulum

Python 3.10+ önerilir. Depoyu klonlayıp sanal ortam oluşturarak bağımlılıkları yükleyin:

```powershell
git clone https://github.com/fatihozturkk/afet-hasar-analiz.git
cd afet-hasar-analiz
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Analiz Mimarisi

1. **Ön İşleme (`src/preprocessing.py`)**:
   - `load_and_resize`: Görüntüyü en-boy oranını koruyarak hedef genişliğe (`800 px`) ölçekler.
   - `preprocess_image`: Gri tonlamaya dönüştürür, `CLAHE` ile yerel kontrastı dengeler ve kenar koruyucu `bilateralFilter` ile yüzey gürültüsünü azaltır.
2. **Yol Sürekliliği ve Kapanma Tespiti (`src/road_analysis.py`)**:
   - `extract_road_mask`: Ters ikili eşikleme (`dark_thresh`), `MORPH_OPEN` ve `MORPH_CLOSE` morfolojik adımlarıyla koyu yol şeridini çıkarır.
   - `detect_road_disruptions`: Yatay yol koridorlarında sütun bazlı süreklilik düşüşünü analiz ederek kapanan/kesintiye uğrayan bölgeleri `uint8` (`0`/`255`) maske olarak işaretler.
3. **Grid Bazlı Öncelik Skorlaması (`src/damage_metrics.py`)**:
   - `compute_grid_risk`: Görüntüyü `grid_rows x grid_cols` (varsayılan `8x10`) hücrelere ayırır. Her hücrede `cv2.Laplacian` varyansı ve Sobel gradyan büyüklüğü ortalamasını görüntü genelinde `[0, 1]` aralığına normalize ederek `texture_score` (`0–100`), yol kesintisi maskesi yoğunluğundan `disruption_score` (`0–100`) hesaplar ve ağırlıklı (`0.55` doku + `0.45` kesinti) `priority_score` üretir.
   - `render_risk_overlay`: Hücreleri risk düzeyine göre (`>=60` kırmızı, `35–59` turuncu, `<35` yeşil) yarı saydam olarak boyar, yol kesintisi konturlarını ve yüksek riskli hücre skorlarını görüntü üzerine işler.
4. **Uçtan Uca Analiz Hattı (`src/pipeline.py`)**:
   - `run_analysis`: Tüm adımları sırayla çalıştırıp ara görüntüleri, hücre skorlarını, en riskli ilk 5 bölgeyi (`top_risks`) ve özet istatistikleri (`summary`) döndürür.

## Risk Seviyeleri ve Görsel Renk Kodları

| Öncelik Skoru | Risk Seviyesi | Harita Rengi | Açıklama |
| :--- | :--- | :--- | :--- |
| `>= 60` | Yüksek Risk | Kırmızı | Belirgin doku bozulması ve/veya yol kapanması |
| `35 – 59` | Orta Risk | Turuncu | Kısmi doku düzensizliği veya sınırda kesinti |
| `< 35` | Düşük Risk | Yeşil | Düzenli yapı/zemin dokusu ve açık yol |
| — | Yol Kesintisi Konturu | Sarı Çerçeve | Sürekliliği bozulan yol koridoru sınırı |

## Kullanım

Sentetik test görüntüsünü tek başına üretmek için:

```powershell
python scripts/generate_sample.py
```

Uçtan uca analizi komut satırından çalıştırmak için:

```powershell
python main.py
```

Bu komut varsayılan olarak `data/samples/test_bolge.png` üzerinde çalışır (dosya yoksa otomatik üretir), konsola özet istatistikler ile en riskli 5 grid hücresini yazar ve görsel risk haritasını `outputs/test_bolge_risk_haritasi.png` konumuna kaydeder. Farklı bir girdi veya çıktı yolu vermek için `--image` ve `--output` parametreleri kullanılabilir.

## Örnek Çıktı

Varsayılan sentetik test görüntüsü (`data/samples/test_bolge.png`) üzerinde `python main.py` çalıştırıldığında elde edilen örnek özet:

```text
=== Afet Hasar ve Yol Kapanma Analiz Özeti ===
Ortalama Öncelik Skoru    : 8.69
Maksimum Öncelik Skoru    : 70.06
Yüksek Riskli Hücre (>=60): 4

En Riskli 5 Grid Hücresi:
  1. Hücre (3, 6) [480:560, 225:300] -> Öncelik: 70.06 (Doku: 97.51, Yol Kesintisi: 36.50)
  2. Hücre (4, 7) [560:640, 300:375] -> Öncelik: 66.44 (Doku: 92.13, Yol Kesintisi: 35.05)
  3. Hücre (3, 7) [560:640, 225:300] -> Öncelik: 64.95 (Doku: 89.09, Yol Kesintisi: 35.45)
  4. Hücre (4, 6) [480:560, 300:375] -> Öncelik: 60.62 (Doku: 81.59, Yol Kesintisi: 35.00)
  5. Hücre (2, 1) [80:160, 150:225]  -> Öncelik: 13.68 (Doku: 24.87, Yol Kesintisi: 0.00)
```
