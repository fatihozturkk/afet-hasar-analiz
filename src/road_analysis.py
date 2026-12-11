"""Koyu yol şeridi çıkarımı ve yol kesintisi/kapanma tespiti fonksiyonları."""

import cv2
import numpy as np


def extract_road_mask(
    filtered_gray: np.ndarray,
    dark_thresh: int = 85,
    open_kernel_size: int = 5,
    close_kernel_size: int = 15,
) -> dict[str, np.ndarray]:
    """Ön işlenmiş gri görüntüden morfolojik adımlarla yol şeridi maskesini çıkarır."""
    if filtered_gray is None or filtered_gray.size == 0:
        raise ValueError("Giriş gri görüntüsü boş olamaz.")
    if filtered_gray.ndim != 2:
        raise ValueError("filtered_gray tek kanallı (2B) gri görüntü olmalıdır.")
    if open_kernel_size < 1 or close_kernel_size < 1:
        raise ValueError("Morfolojik çekirdek boyutları en az 1 olmalıdır.")

    # Asfalt gibi koyu yol piksellerini ters ikili eşikleme ile ayırıyoruz.
    _, raw_mask = cv2.threshold(filtered_gray, dark_thresh, 255, cv2.THRESH_BINARY_INV)

    # Küçük gürültü ve izole noktaları temizlemek için açma (opening) işlemi uygulanır.
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (open_kernel_size, open_kernel_size)
    )
    opened_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_kernel)

    # Şerit çizgileri veya küçük boşluklardan kaynaklı kopuklukları birleştirmek için kapama (closing) uygulanır.
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size)
    )
    road_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, close_kernel)

    return {
        "raw_mask": raw_mask,
        "opened_mask": opened_mask,
        "road_mask": road_mask,
    }


def detect_road_disruptions(
    road_mask: np.ndarray,
    min_line_coverage: float = 0.35,
    band_height: int = 24,
) -> np.ndarray:
    """Yatay yol koridorlarında sürekliliğin kesintiye uğradığı bölgeleri maske olarak döndürür."""
    if road_mask is None or road_mask.size == 0:
        raise ValueError("road_mask boş olamaz.")
    if road_mask.ndim != 2:
        raise ValueError("road_mask tek kanallı (2B) olmalıdır.")

    height, width = road_mask.shape
    disruption_mask = np.zeros((height, width), dtype=np.uint8)

    binary = road_mask > 0
    if band_height <= 0 or not np.any(binary):
        return disruption_mask

    effective_band = min(band_height, height)
    step = max(1, effective_band // 2)
    min_active_rows = max(3, effective_band // 4)

    # Alt kenardaki son şeridi de kaçırmamak için pencere başlangıç noktalarını hesaplıyoruz.
    y_starts = list(range(0, max(1, height - effective_band + 1), step))
    last_start = max(0, height - effective_band)
    if y_starts[-1] != last_start:
        y_starts.append(last_start)

    for y0 in y_starts:
        y1 = min(height, y0 + effective_band)
        band_slice = binary[y0:y1, :]

        # Yatay satırlardaki yol doluluk oranına göre aktif yol koridoru satırlarını seçiyoruz.
        row_coverage = band_slice.mean(axis=1)
        active_rows = row_coverage >= min_line_coverage
        if int(active_rows.sum()) < min_active_rows:
            continue

        # Aktif yol satırları boyunca her sütunun yol sürekliliğini ölçüyoruz.
        corridor = band_slice[active_rows, :]
        col_continuity = corridor.mean(axis=0)
        intact_cols = col_continuity >= 0.5

        if float(intact_cols.mean()) < min_line_coverage:
            continue

        intact_indices = np.flatnonzero(intact_cols)
        if intact_indices.size == 0:
            continue

        # Kesinti aramasını koridordaki sağlam yolun yatay aralığıyla sınırlıyoruz.
        first_x = int(intact_indices[0])
        last_x = int(intact_indices[-1])
        gap_cols = ~intact_cols[first_x : last_x + 1]
        if not np.any(gap_cols):
            continue

        band_out = disruption_mask[y0:y1, first_x : last_x + 1]
        band_out[np.ix_(active_rows, gap_cols)] = 255

    # Kenarlarda oluşabilecek 1-2 piksellik ince artıkları temizlemek için hafif açma uygulanır.
    if np.any(disruption_mask):
        clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        disruption_mask = cv2.morphologyEx(disruption_mask, cv2.MORPH_OPEN, clean_kernel)
        disruption_mask = np.where(disruption_mask > 0, np.uint8(255), np.uint8(0))

    return disruption_mask
