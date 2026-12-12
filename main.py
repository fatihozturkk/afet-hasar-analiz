"""Afet sonrası yapı hasarı ve yol kapanma analizini komut satırından çalıştırır."""

import argparse
from pathlib import Path
import cv2

from scripts.generate_sample import generate_sample_image
from src.pipeline import run_analysis


def parse_args() -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır."""
    project_root = Path(__file__).resolve().parent
    default_image = project_root / "data" / "samples" / "test_bolge.png"
    default_output = project_root / "outputs" / "test_bolge_risk_haritasi.png"

    parser = argparse.ArgumentParser(
        description="Afet sonrası görüntü üzerinde grid bazlı hasar ve yol kapanma analizi."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=default_image,
        help="Analiz edilecek görüntü dosyası yolu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Oluşturulacak risk haritası çıktı dosyası yolu.",
    )
    return parser.parse_args()


def main() -> None:
    """Analiz hattını çalıştırır, özet metrikleri yazdırır ve risk haritasını kaydeder."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    default_sample = project_root / "data" / "samples" / "test_bolge.png"

    image_path = args.image
    # Varsayılan sentetik örnek yoksa analiz öncesi otomatik üretilir.
    if image_path.resolve() == default_sample.resolve() and not image_path.is_file():
        generate_sample_image(image_path)

    result = run_analysis(str(image_path))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", result["overlay"])
    if not ok:
        raise RuntimeError("Risk haritası PNG olarak kodlanamadı.")
    args.output.write_bytes(encoded.tobytes())

    summary = result["summary"]
    print("=== Afet Hasar ve Yol Kapanma Analiz Özeti ===")
    print(f"Girdi Görüntüsü         : {image_path}")
    print(f"Çıktı Risk Haritası     : {args.output}")
    print(f"Ortalama Öncelik Skoru  : {summary['mean_priority']:.2f}")
    print(f"Maksimum Öncelik Skoru  : {summary['max_priority']:.2f}")
    print(f"Yüksek Riskli Hücre (>=60): {summary['high_risk_cell_count']}")
    print("\nEn Riskli 5 Grid Hücresi:")
    for rank, cell in enumerate(result["top_risks"], start=1):
        print(
            f"  {rank}. Hücre ({cell['row']}, {cell['col']}) "
            f"[{cell['x1']}:{cell['x2']}, {cell['y1']}:{cell['y2']}] -> "
            f"Öncelik: {cell['priority_score']:.2f} "
            f"(Doku: {cell['texture_score']:.2f}, Yol Kesintisi: {cell['disruption_score']:.2f})"
        )


if __name__ == "__main__":
    main()
