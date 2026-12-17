# Afet Sonrası Uydu ve İHA Görüntülerinden Yapı Hasarı ve Yol Kapanma Analizi

Afet sonrası alınan uydu ve İHA görüntülerinde enkaz/moloz nedeniyle sürekliliği bozulan yol koridorlarını ve yüksek frekanslı yapısal doku bozulması gösteren alanları klasik görüntü işleme yöntemleriyle tespit edip `0–100` arası müdahale öncelik skoru üreten modüler karar destek projesi.

## Proje Amacı ve Problem Bağlamı

Büyük ölçekli deprem, heyelan veya sel gibi afetlerin ardından arama-kurtarma ve lojistik ekiplerinin sahaya hızla ulaşabilmesi için iki kritik sorunun yanıtlanması gerekir:

1. **Hangi bölgelerde yapısal yıkım/moloz yoğunluğu yüksektir?**
2. **Hangi ulaşım koridorları enkaz nedeniyle kesintiye uğramış veya kapanmıştır?**

Bu proje, harici derin öğrenme modeli ağırlıklarına veya büyük etiketli veri setlerine bağımlı kalmadan, açıklanabilir klasik bilgisayarlı görü teknikleriyle bu iki sinyali birleştirir. Ayrıca dış veri seti olmadan da uçtan uca test edilebilmesi için sentetik bir afet bölgesi görüntü üreticisi içerir.

## Klasör Yapısı

```text
afet-hasar-analiz/
├── data/
│   └── samples/
│       └── test_bolge.png      # Sentetik 800x600 test görüntüsü
├── outputs/                    # Üretilen risk haritaları ve geçici yüklemeler (Git hariç)
├── scripts/
│   └── generate_sample.py      # Sentetik afet bölgesi görüntü üreticisi
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Yükleme, ölçekleme, gri dönüşüm, CLAHE, bilateral filtre
│   ├── road_analysis.py        # Koyu yol maskesi ve yatay yol kesintisi tespiti
│   ├── damage_metrics.py       # Grid doku/kesinti skorlama ve görsel risk haritası
│   └── pipeline.py             # Uçtan uca analiz hattı (run_analysis)
├── app.py                      # Etkileşimli Streamlit analiz arayüzü ve CSV dışa aktarma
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
python -m pip install -r requirements.txt
```

## Kullanım

### 1. Sentetik Test Görüntüsü Üretimi

`data/samples/test_bolge.png` (800x600) test görüntüsünü tek başına üretmek için:

```powershell
python scripts/generate_sample.py
```

### 2. Komut Satırı (CLI) Analizi

Uçtan uca analizi terminal üzerinden çalıştırmak için:

```powershell
python main.py
```

- Varsayılan olarak `data/samples/test_bolge.png` üzerinde çalışır (dosya yoksa otomatik üretir).
- Konsola özet metrikleri ve en riskli 5 grid hücresini yazdırır.
- Görsel risk haritasını `outputs/test_bolge_risk_haritasi.png` olarak kaydeder (`--image` ve `--output` parametreleriyle özelleştirilebilir).

### 3. Etkileşimli Streamlit Arayüzü

Web tabanlı görselleştirme ve raporlama panelini aktif Python ortamından başlatmak için:

```powershell
python -m streamlit run app.py
```

Arayüz üzerinden:
- `data/samples/` altındaki hazır örnekleri seçebilir veya bilgisayarınızdan `PNG`/`JPG`/`JPEG` görüntü yükleyebilirsiniz (yüklenen dosyalar geçici olarak `outputs/uploaded_<isim>` altına kaydedilir).
- Sol kenar çubuğundan `grid_rows`, `grid_cols` ve `target_width` değerlerini değiştirip analizi anlık olarak yeniden çalıştırabilirsiniz.
- Üst kartlarda **Ortalama Öncelik Skoru**, **Maksimum Hücre Skoru**, **Yüksek Riskli Hücre (`>=60`)** ve **Kesintili Yol Piksel Oranı (`%`)** metriklerini görebilirsiniz.
- Sekmelerde Orijinal + Risk Isı Haritası, Yol + Kesinti Maskesi ve Ön İşleme (`CLAHE` & Bilateral Filtreli) adımlarını yan yana inceleyebilirsiniz.
- Alt bölümde **En Riskli İlk 5 Bölge** ile tüm grid hücrelerinin tablosunu inceleyip `CSV` olarak indirebilirsiniz.

## Kritik Görüntü İşleme Kararları

1. **Ön İşleme (`CLAHE` + Bilateral Filtre — `src/preprocessing.py`)**:
   - Sabit global eşikleme farklı ışık koşullarında başarısız olabildiği için önce `CLAHE` ile yerel kontrast dengelenir.
   - Ardından `bilateralFilter` uygulanarak bina ve moloz kenarları korunurken zemindeki yüksek frekanslı rastgele sensör gürültüsü bastırılır.
2. **Yol Çıkarımı ve Kesinti Tespiti (`MORPH_OPEN` / `MORPH_CLOSE` — `src/road_analysis.py`)**:
   - Asfalt benzeri koyu yol pikselleri ters ikili eşikleme (`dark_thresh=85`) ile ayrılır.
   - `MORPH_OPEN` (`5x5`) küçük izole koyu noktaları temizler; `MORPH_CLOSE` (`15x15`) ise şerit çizgilerinden kaynaklanan küçük kopuklukları birleştirerek yol bütünlüğünü korur.
   - `detect_road_disruptions`, yatay yol koridorlarında sütun bazlı sürekliliğin düştüğü enkaz kesintisi aralıklarını `uint8` (`0`/`255`) maske olarak çıkarır.
3. **Grid Bazlı `0–100` Öncelik Skorlaması (`src/damage_metrics.py`)**:
   - Görüntü `grid_rows x grid_cols` (varsayılan `8x10`) hücrelere bölünür.
   - Her hücrede `cv2.Laplacian` varyansı ve Sobel gradyan büyüklüğü ortalaması görüntü genelinde `[0, 1]` aralığına normalize edilerek yapısal doku düzensizliği skoru (`texture_score`, `0–100`) elde edilir.
   - Yol kesintisi maskesi yoğunluğu (`disruption_score`, `0–100`) ile ağırlıklı (`0.55` doku + `0.45` yol kesintisi) birleştirilerek nihai `priority_score` hesaplanır.

| Öncelik Skoru | Risk Seviyesi | Harita Rengi | Açıklama |
| :--- | :--- | :--- | :--- |
| `>= 60` | Yüksek Risk | Kırmızı | Belirgin doku bozulması ve/veya yol kapanması |
| `35 – 59` | Orta Risk | Turuncu | Kısmi doku düzensizliği veya sınırda kesinti |
| `< 35` | Düşük Risk | Yeşil | Düzenli yapı/zemin dokusu ve açık yol |
| — | Yol Kesintisi Konturu | Sarı Çerçeve | Sürekliliği bozulan yol koridoru sınırı |

## Örnek CLI Çıktısı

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

## Sunumda Dikkat Edilmesi Gereken Kısa Notlar

- **Canlı Demo Akışı**: Sunumda önce `python main.py` çıktısını veya `python -m streamlit run app.py` panelini açıp `test_bolge.png` üzerinde moloz bölgesinin nasıl en yüksek öncelik skorunu aldığını gösterin; ardından sol panelden grid boyutunu (`8x10` -> `12x16`) değiştirerek çözünürlük etkisini ve CSV indirme akışını sergileyin.
- **Yöntem Sınırları**: Mevcut yol kesintisi tespiti ağırlıklı olarak yatay koridor sürekliliğini ve koyu asfalt tonunu esas alır; dikey/eğik yollar, yoğun bina gölgeleri veya ıslak zemin yansımaları gerçek İHA görüntülerinde eşik (`dark_thresh`) ve çekirdek boyutu ayarı gerektirebilir.
- **Geliştirme Yönü**: İlerleyen aşamalarda çok açılı (Hough/skeleton) yol yönelim analizi veya afet öncesi–sonrası görüntü farkı (change detection) eklenerek model doğruluğu artırılabilir.

## Sorun Giderme (`ModuleNotFoundError: No module named 'cv2'`)

Windows sistemlerde birden fazla Python sürümü veya sanal ortam yüklüyse doğrudan `streamlit run app.py` yazmak, `opencv-python` kurulu olmayan başka bir Python ortamındaki `streamlit.exe` dosyasını çalıştırabilir. Bu durumda uygulama ekranı hangi Python yorumlayıcısının aktif olduğunu (`sys.executable`) gösterir.

Sorunu kalıcı olarak gidermek için kurulumu ve başlatmayı aynı aktif Python yorumlayıcısı üzerinden yapın:

```powershell
python -c "import sys, cv2; print(sys.executable, cv2.__version__)"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
