"""Dış veri seti olmadan test amaçlı sentetik afet bölgesi görüntüsü üretir."""

from pathlib import Path
import cv2
import numpy as np


def generate_sample_image(output_path: Path | str | None = None) -> Path:
    """800x600 boyutunda binalar, yatay yol ve moloz bölgesi içeren sentetik görüntü üretir."""
    if output_path is None:
        project_root = Path(__file__).resolve().parent.parent
        target_path = project_root / "data" / "samples" / "test_bolge.png"
    else:
        target_path = Path(output_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 800, 600
    rng = np.random.default_rng(42)

    # 1. Hafif gürültülü toprak/bitki örtüsü zemin dokusu (BGR).
    base_ground = np.full((height, width, 3), (145, 160, 150), dtype=np.float32)
    ground_noise = rng.normal(0.0, 8.0, size=(height, width, 3)).astype(np.float32)
    image = np.clip(base_ground + ground_noise, 0, 255).astype(np.uint8)

    # 2. Yol koridorunun üstünde ve altında düzgün dikdörtgen bina/çatı blokları.
    buildings = [
        # (x1, y1, x2, y2, BGR çatı rengi)
        (45, 45, 165, 130, (115, 130, 185)),
        (210, 55, 325, 145, (180, 185, 190)),
        (385, 40, 515, 135, (140, 175, 200)),
        (575, 60, 735, 155, (155, 160, 165)),
        (85, 165, 195, 235, (175, 180, 185)),
        (430, 160, 545, 235, (120, 138, 190)),
        (55, 375, 185, 465, (180, 185, 190)),
        (240, 385, 360, 485, (125, 140, 190)),
        (430, 390, 560, 505, (150, 175, 195)),
        (615, 375, 745, 480, (165, 170, 175)),
        (110, 500, 225, 570, (160, 165, 170)),
    ]

    for x1, y1, x2, y2, color in buildings:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=-1)
        # Çatı konturu ve orta mahya çizgisi ile düzenli yapı görünümü verilir.
        cv2.rectangle(image, (x1, y1), (x2, y2), (115, 115, 115), thickness=2)
        mid_y = (y1 + y2) // 2
        cv2.line(image, (x1 + 6, mid_y), (x2 - 6, mid_y), (130, 130, 130), thickness=2)

    # 3. Ortada yatay koyu asfalt yol şeridi (y=265..335, merkez y=300).
    road_y1, road_y2 = 265, 335
    road_patch = np.full(
        (road_y2 - road_y1, width, 3), (48, 50, 52), dtype=np.float32
    )
    asphalt_noise = rng.normal(0.0, 4.0, size=road_patch.shape).astype(np.float32)
    image[road_y1:road_y2, :] = np.clip(road_patch + asphalt_noise, 0, 255).astype(
        np.uint8
    )

    # Yol kenar çizgileri ve morfolojik kapama ile birleşebilen ince kesik orta şerit.
    cv2.line(image, (0, road_y1), (width - 1, road_y1), (135, 135, 135), thickness=2)
    cv2.line(image, (0, road_y2 - 1), (width - 1, road_y2 - 1), (135, 135, 135), thickness=2)
    for x_start in range(15, width - 20, 50):
        cv2.rectangle(
            image,
            (x_start, 299),
            (x_start + 22, 301),
            (135, 135, 135),
            thickness=-1,
        )

    # 4. Yolun sağ-orta kısmını kesen yüksek frekanslı düzensiz moloz/hasar bölgesi.
    debris_mask = np.zeros((height, width), dtype=np.uint8)
    poly1 = np.array(
        [
            [495, 260],
            [535, 248],
            [590, 254],
            [622, 275],
            [626, 315],
            [608, 345],
            [560, 352],
            [515, 344],
            [492, 318],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(debris_mask, [poly1], 255)
    cv2.ellipse(debris_mask, (558, 300), (62, 42), 12, 0, 360, 255, -1)

    # Moloz alanı içinde yüksek frekanslı doku ve düzensiz enkaz parçaları oluşturuyoruz.
    debris_texture = np.full((height, width, 3), (175, 180, 185), dtype=np.float32)
    debris_noise = rng.normal(0.0, 28.0, size=(height, width, 3)).astype(np.float32)
    debris_layer = np.clip(debris_texture + debris_noise, 95, 250).astype(np.uint8)

    for _ in range(95):
        cx = int(rng.integers(495, 622))
        cy = int(rng.integers(252, 348))
        pts = cx + rng.integers(-12, 13, size=(5, 1))
        pts_y = cy + rng.integers(-10, 11, size=(5, 1))
        frag = np.hstack([pts, pts_y]).astype(np.int32)
        tone = int(rng.integers(105, 235))
        color = (
            max(95, min(245, tone + int(rng.integers(-15, 16)))),
            max(95, min(245, tone + int(rng.integers(-15, 16)))),
            max(95, min(245, tone + int(rng.integers(-15, 16)))),
        )
        cv2.fillPoly(debris_layer, [frag], color)

    for _ in range(35):
        p1 = (int(rng.integers(495, 620)), int(rng.integers(255, 345)))
        p2 = (
            p1[0] + int(rng.integers(-18, 19)),
            p1[1] + int(rng.integers(-14, 15)),
        )
        cv2.line(debris_layer, p1, p2, (95, 98, 102), thickness=1)

    mask_bool = debris_mask > 0
    image[mask_bool] = debris_layer[mask_bool]

    # Türkçe karakterli yolları da desteklemek için imencode + write_bytes kullanıyoruz.
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Sentetik görüntü PNG olarak kodlanamadı.")
    target_path.write_bytes(encoded.tobytes())

    print(f"Sentetik test görüntüsü oluşturuldu: {target_path} ({width}x{height})")
    return target_path


if __name__ == "__main__":
    generate_sample_image()
