"""Ön işleme, yol analizi ve grid risk skorlamasını birleştiren uçtan uca analiz hattı."""

from src.damage_metrics import compute_grid_risk, render_risk_overlay
from src.preprocessing import load_and_resize, preprocess_image
from src.road_analysis import detect_road_disruptions, extract_road_mask


def run_analysis(
    image_path: str,
    target_width: int = 800,
    grid_rows: int = 8,
    grid_cols: int = 10,
) -> dict:
    """Verilen görüntü üzerinde tüm hasar ve yol kapanma analizi adımlarını çalıştırır."""
    # 1. Görüntüyü yükle ve hedef genişliğe ölçekle.
    original = load_and_resize(image_path, target_width=target_width)

    # 2. Gri tonlama, CLAHE kontrast dengeleme ve bilateral filtreleme uygula.
    preprocessed = preprocess_image(original)

    # 3. Koyu yol şeridi maskesini çıkar ve yatay koridor kesintilerini tespit et.
    road_masks = extract_road_mask(preprocessed["filtered"])
    disruption_mask = detect_road_disruptions(road_masks["road_mask"])

    # 4. Grid bazlı doku bozulması + yol kesintisi öncelik skorlarını hesapla.
    risk_result = compute_grid_risk(
        preprocessed["filtered"],
        disruption_mask,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )

    # 5. Risk katmanını orijinal görüntü üzerine çiz.
    overlay = render_risk_overlay(original, risk_result["cells"], disruption_mask)

    return {
        "original": original,
        "gray": preprocessed["gray"],
        "clahe": preprocessed["clahe"],
        "filtered": preprocessed["filtered"],
        "road_mask": road_masks["road_mask"],
        "disruption_mask": disruption_mask,
        "overlay": overlay,
        "cells": risk_result["cells"],
        "top_risks": risk_result["top_risks"],
        "summary": risk_result["summary"],
    }
