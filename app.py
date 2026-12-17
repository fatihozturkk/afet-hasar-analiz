"""Afet sonrası uydu/İHA görüntülerinden yapı hasarı ve yol kapanma analizi için Streamlit paneli."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Proje kök dizinini sys.path'e ekleyerek farklı çalışma dizinlerinden import hatasını önlüyoruz.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMPORT_ERROR: ImportError | None = None
try:
    import cv2
    from scripts.generate_sample import generate_sample_image
    from src.pipeline import run_analysis
except ImportError as exc:
    cv2 = None  # type: ignore[assignment]
    generate_sample_image = None  # type: ignore[assignment]
    run_analysis = None  # type: ignore[assignment]
    IMPORT_ERROR = exc


def render_import_error(exc: ImportError) -> None:
    """Eksik bağımlılık (ör. cv2) durumunda aktif ortam bilgisini ve çözüm komutlarını gösterir."""
    st.error(f"Gerekli Python modülü yüklenemedi: {exc}")
    st.markdown(
        "Bu hata genellikle `streamlit` komutunun farklı bir Python yorumlayıcısı "
        "(ör. `opencv-python` kurulu olmayan başka bir Python sürümü veya sanal ortam) "
        "altından çalışmasından kaynaklanır."
    )
    st.code(
        f"Aktif Python Yorumlayıcısı : {sys.executable}\n"
        f"Python Sürümü                : {sys.version.split()[0]}\n"
        f"Çalışma Dizini               : {Path.cwd()}\n"
        f"Proje Kök Dizini             : {PROJECT_ROOT}",
        language="text",
    )
    st.info("Çözüm için aktif Python ortamında şu komutları sırayla çalıştırın:")
    st.code(
        "python -m pip install -r requirements.txt\n"
        "python -m streamlit run app.py",
        language="powershell",
    )


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """OpenCV BGR görüntüsünü Streamlit gösterimi için RGB formatına çevirir."""
    if image.ndim == 2:
        return image
    if cv2 is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image[..., ::-1]


def list_sample_images(samples_dir: Path) -> list[Path]:
    """Örnek klasöründeki görselleri listeler; boşsa sentetik test görüntüsünü üretir."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    extensions = {".png", ".jpg", ".jpeg"}
    files = sorted(
        p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )
    if not files:
        generated = generate_sample_image(samples_dir / "test_bolge.png")
        files = [generated]
    return files


def save_uploaded_image(uploaded_file, outputs_dir: Path) -> Path:
    """Yüklenen dosyayı outputs/uploaded_<isim> yoluna kaydedip dosya yolunu döndürür."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    target_path = outputs_dir / f"uploaded_{safe_name}"
    target_path.write_bytes(uploaded_file.getvalue())
    return target_path


def compute_disrupted_road_ratio(
    road_mask: np.ndarray, disruption_mask: np.ndarray
) -> float:
    """Yol koridoru içinde kesintiye uğramış piksellerin yüzdesini (%) hesaplar."""
    road_pixels = int(np.count_nonzero(road_mask > 0))
    disrupted_pixels = int(np.count_nonzero(disruption_mask > 0))
    total_corridor = road_pixels + disrupted_pixels
    if total_corridor == 0:
        return 0.0
    return round((disrupted_pixels / float(total_corridor)) * 100.0, 2)


def _classify_risk_level(priority_score: float) -> str:
    """Öncelik skoruna göre Türkçe risk seviyesi etiketi döndürür."""
    if priority_score >= 60.0:
        return "Yüksek"
    if priority_score >= 35.0:
        return "Orta"
    return "Düşük"


def cells_to_dataframe(cells: list[dict]) -> pd.DataFrame:
    """Grid hücre skorlarını okunaklı bir pandas DataFrame tablosuna dönüştürür."""
    rows = []
    for cell in cells:
        rows.append(
            {
                "row": int(cell["row"]),
                "col": int(cell["col"]),
                "x1": int(cell["x1"]),
                "y1": int(cell["y1"]),
                "x2": int(cell["x2"]),
                "y2": int(cell["y2"]),
                "texture_score": float(cell["texture_score"]),
                "disruption_score": float(cell["disruption_score"]),
                "priority_score": float(cell["priority_score"]),
                "risk_level": _classify_risk_level(float(cell["priority_score"])),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Streamlit analiz arayüzünü kurar ve kullanıcı seçimine göre analizi çalıştırır."""
    st.set_page_config(
        page_title="Afet Hasar ve Yol Kapanma Analizi",
        layout="wide",
    )

    if IMPORT_ERROR is not None:
        render_import_error(IMPORT_ERROR)
        return

    st.title("Afet Sonrası Yapı Hasarı ve Yol Kapanma Analizi")
    st.caption(
        "Uydu ve İHA görüntülerinde yol sürekliliği kesintilerini ve yüksek frekanslı "
        "doku bozulmalarını 0–100 arası öncelik skoruyla haritalar."
    )

    # Kenar çubuğu: veri kaynağı seçimi ve grid/ölçek parametreleri.
    st.sidebar.header("Veri Kaynağı ve Parametreler")
    source_mode = st.sidebar.radio(
        "Görüntü Kaynağı",
        options=["Hazır Örnekler (data/samples/)", "Görüntü Yükle (PNG/JPG/JPEG)"],
    )

    selected_path: Path | None = None
    if source_mode == "Hazır Örnekler (data/samples/)":
        sample_files = list_sample_images(SAMPLES_DIR)
        default_index = next(
            (i for i, p in enumerate(sample_files) if p.name == "test_bolge.png"),
            0,
        )
        selected_path = st.sidebar.selectbox(
            "Örnek Görüntü Seçin",
            options=sample_files,
            index=default_index,
            format_func=lambda p: p.name,
        )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Analiz Edilecek Görüntüyü Yükleyin",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded_file is None:
            st.info(
                "Analizi başlatmak için sol panelden bir PNG, JPG veya JPEG görüntüsü yükleyin "
                "ya da hazır örneklerden birini seçin."
            )
            return
        selected_path = save_uploaded_image(uploaded_file, OUTPUTS_DIR)

    st.sidebar.subheader("Analiz Ayarları")
    grid_rows = st.sidebar.slider("Grid Satır Sayısı", min_value=4, max_value=16, value=8, step=1)
    grid_cols = st.sidebar.slider("Grid Sütun Sayısı", min_value=4, max_value=20, value=10, step=1)
    target_width = st.sidebar.slider(
        "Hedef Genişlik (px)", min_value=400, max_value=1200, value=800, step=50
    )

    # Seçilen görüntü ve parametrelerle uçtan uca analiz hattını çalıştırıyoruz.
    result = run_analysis(
        str(selected_path),
        target_width=target_width,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )

    summary = result["summary"]
    disrupted_ratio = compute_disrupted_road_ratio(
        result["road_mask"], result["disruption_mask"]
    )

    # Üst bölüm: 4 temel özet metrik kartı.
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ortalama Öncelik Skoru", f"{summary['mean_priority']:.2f} / 100")
    m2.metric("Maksimum Hücre Skoru", f"{summary['max_priority']:.2f} / 100")
    m3.metric("Yüksek Riskli Hücre (>=60)", str(summary["high_risk_cell_count"]))
    m4.metric("Kesintili Yol Piksel Oranı", f"%{disrupted_ratio:.2f}")

    # Ana görsel alanı: sekmeler halinde ara ve sonuç görüntüleri.
    tab_overlay, tab_masks, tab_pre = st.tabs(
        [
            "Orijinal & Risk Isı Haritası",
            "Yol & Kesinti Maskesi",
            "Ön İşleme (CLAHE & Filtreli)",
        ]
    )

    with tab_overlay:
        col_orig, col_over = st.columns(2)
        with col_orig:
            st.image(
                bgr_to_rgb(result["original"]),
                caption=f"Orijinal Görüntü ({selected_path.name})",
                width="stretch",
            )
        with col_over:
            st.image(
                bgr_to_rgb(result["overlay"]),
                caption="Risk Isı Haritası (Kırmızı >=60, Turuncu 35–59, Yeşil <35, Sarı = Yol Kesintisi)",
                width="stretch",
            )

    with tab_masks:
        col_road, col_disr = st.columns(2)
        with col_road:
            st.image(
                result["road_mask"],
                caption="Çıkarılan Koyu Yol Maskesi",
                width="stretch",
            )
        with col_disr:
            st.image(
                result["disruption_mask"],
                caption="Tespit Edilen Yol Kesintisi Maskesi",
                width="stretch",
            )

    with tab_pre:
        col_clahe, col_filt = st.columns(2)
        with col_clahe:
            st.image(
                result["clahe"],
                caption="CLAHE Kontrast Dengeleme",
                width="stretch",
            )
        with col_filt:
            st.image(
                result["filtered"],
                caption="Bilateral Filtre Sonrası",
                width="stretch",
            )

    # Alt bölüm: en riskli ilk 5 bölge, tüm hücreler ve CSV indirme.
    st.subheader("En Riskli İlk 5 Bölge")
    top_df = cells_to_dataframe(result["top_risks"])
    st.dataframe(top_df, width="stretch", hide_index=True)

    st.subheader("Tüm Grid Hücreleri ve CSV Dışa Aktarma")
    all_df = cells_to_dataframe(result["cells"]).sort_values(
        by="priority_score", ascending=False
    )
    csv_bytes = all_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Grid Risk Tablosunu CSV Olarak İndir",
        data=csv_bytes,
        file_name=f"{selected_path.stem}_grid_risk_raporu.csv",
        mime="text/csv",
    )
    st.dataframe(all_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
