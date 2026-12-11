"""Görüntü yükleme, yeniden boyutlandırma ve ön işleme fonksiyonları."""

from pathlib import Path
import cv2
import numpy as np


def load_and_resize(image_path: str, target_width: int = 800) -> np.ndarray:
    """Görüntüyü diskten okur ve en-boy oranını koruyarak hedef genişliğe ölçekler."""
    if target_width <= 0:
        raise ValueError("target_width pozitif bir tam sayı olmalıdır.")

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {image_path}")

    # Windows ortamında Türkçe/özel karakterli yolları da sorunsuz okumak için fromfile + imdecode kullanıyoruz.
    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Görüntü dosyası okunamadı veya geçersiz: {image_path}")

    height, width = image.shape[:2]
    if width == target_width:
        return image

    scale = target_width / float(width)
    target_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if target_width < width else cv2.INTER_LINEAR
    return cv2.resize(image, (target_width, target_height), interpolation=interpolation)


def preprocess_image(
    bgr_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    denoise_d: int = 7,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> dict[str, np.ndarray]:
    """Görüntüyü gri tonlamaya çevirir, CLAHE ile kontrast dengeler ve bilateral filtre uygular."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Giriş görüntüsü boş olamaz.")

    if bgr_image.ndim == 3:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    elif bgr_image.ndim == 2:
        gray = bgr_image.copy()
    else:
        raise ValueError("Görüntü 2 veya 3 boyutlu olmalıdır.")

    # Yerel kontrastı artırmak için CLAHE uygulanır.
    clahe_filter = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    clahe = clahe_filter.apply(gray)

    # Kenarları koruyarak yüzey gürültüsünü azaltmak için bilateral filtre uygulanır.
    filtered = cv2.bilateralFilter(
        clahe,
        d=denoise_d,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space,
    )

    return {
        "gray": gray,
        "clahe": clahe,
        "filtered": filtered,
    }
