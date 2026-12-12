"""Grid bazlı yapısal doku bozulması analizi, öncelik skorlama ve risk haritası çizimi."""

import cv2
import numpy as np


def _normalize_0_1(values: np.ndarray) -> np.ndarray:
    """Değer dizisini görüntü genelinde [0, 1] aralığına min-max normalize eder."""
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin
    if span <= 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - vmin) / span


def compute_grid_risk(
    filtered_gray: np.ndarray,
    disruption_mask: np.ndarray,
    grid_rows: int = 8,
    grid_cols: int = 10,
    texture_weight: float = 0.55,
    disruption_weight: float = 0.45,
) -> dict:
    """Görüntüyü grid hücrelerine böler; doku düzensizliği ve yol kesintisini 0-100 arası skorlar."""
    if filtered_gray is None or filtered_gray.size == 0:
        raise ValueError("filtered_gray boş olamaz.")
    if disruption_mask is None or disruption_mask.size == 0:
        raise ValueError("disruption_mask boş olamaz.")
    if filtered_gray.ndim != 2 or disruption_mask.ndim != 2:
        raise ValueError("filtered_gray ve disruption_mask 2B olmalıdır.")
    if filtered_gray.shape != disruption_mask.shape:
        raise ValueError("filtered_gray ve disruption_mask aynı boyutlarda olmalıdır.")
    if grid_rows < 1 or grid_cols < 1:
        raise ValueError("grid_rows ve grid_cols en az 1 olmalıdır.")
    if texture_weight < 0 or disruption_weight < 0 or (texture_weight + disruption_weight) <= 0:
        raise ValueError("Ağırlıklar negatif olamaz ve toplamları pozitif olmalıdır.")

    weight_sum = float(texture_weight + disruption_weight)
    w_tex = float(texture_weight) / weight_sum
    w_dis = float(disruption_weight) / weight_sum

    height, width = filtered_gray.shape

    # Yüksek frekanslı doku düzensizliğini ölçmek için Laplacian ve Sobel gradyanı hesaplıyoruz.
    laplacian = cv2.Laplacian(filtered_gray, cv2.CV_64F)
    sobel_x = cv2.Sobel(filtered_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(filtered_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(sobel_x, sobel_y)

    disruption_binary = disruption_mask > 0
    y_edges = np.linspace(0, height, grid_rows + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_cols + 1, dtype=int)

    raw_cells: list[dict] = []
    lap_vars: list[float] = []
    sobel_means: list[float] = []

    for row in range(grid_rows):
        y1, y2 = int(y_edges[row]), int(y_edges[row + 1])
        for col in range(grid_cols):
            x1, x2 = int(x_edges[col]), int(x_edges[col + 1])
            lap_var = float(np.var(laplacian[y1:y2, x1:x2]))
            sobel_mean = float(np.mean(grad_mag[y1:y2, x1:x2]))
            disruption_ratio = float(np.mean(disruption_binary[y1:y2, x1:x2]))

            lap_vars.append(lap_var)
            sobel_means.append(sobel_mean)
            raw_cells.append(
                {
                    "row": row,
                    "col": col,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "disruption_score": round(disruption_ratio * 100.0, 2),
                }
            )

    # Hücre doku metriklerini görüntü genelinde [0, 1] aralığına normalize ediyoruz.
    norm_lap = _normalize_0_1(np.array(lap_vars, dtype=np.float64))
    norm_sobel = _normalize_0_1(np.array(sobel_means, dtype=np.float64))

    cells: list[dict] = []
    priorities: list[float] = []
    for idx, base_cell in enumerate(raw_cells):
        tex_01 = 0.5 * float(norm_lap[idx]) + 0.5 * float(norm_sobel[idx])
        texture_score = round(float(np.clip(tex_01 * 100.0, 0.0, 100.0)), 2)
        disruption_score = base_cell["disruption_score"]
        priority_score = round(
            float(np.clip(w_tex * texture_score + w_dis * disruption_score, 0.0, 100.0)),
            2,
        )

        cell = {
            **base_cell,
            "texture_score": texture_score,
            "priority_score": priority_score,
        }
        cells.append(cell)
        priorities.append(priority_score)

    top_risks = sorted(cells, key=lambda c: c["priority_score"], reverse=True)[:5]
    summary = {
        "mean_priority": round(float(np.mean(priorities)), 2),
        "max_priority": round(float(np.max(priorities)), 2),
        "high_risk_cell_count": int(sum(1 for c in cells if c["priority_score"] >= 60.0)),
    }

    return {
        "cells": cells,
        "top_risks": top_risks,
        "summary": summary,
        **summary,
    }


def render_risk_overlay(
    bgr_image: np.ndarray,
    cells: list[dict],
    disruption_mask: np.ndarray,
    alpha: float = 0.38,
) -> np.ndarray:
    """Grid renk kodlarını, yol kesintisi konturlarını ve yüksek risk etiketlerini çizer."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("bgr_image boş olamaz.")

    if bgr_image.ndim == 2:
        base = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
    else:
        base = bgr_image.copy()

    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    color_layer = base.copy()

    # Risk düzeyine göre hücreleri BGR renkleriyle dolduruyoruz.
    for cell in cells:
        score = float(cell["priority_score"])
        if score >= 60.0:
            fill_color = (0, 0, 220)  # Yüksek risk: kırmızı
        elif score >= 35.0:
            fill_color = (0, 140, 255)  # Orta risk: turuncu
        else:
            fill_color = (60, 180, 60)  # Düşük risk: yeşil

        cv2.rectangle(
            color_layer,
            (int(cell["x1"]), int(cell["y1"])),
            (int(cell["x2"]), int(cell["y2"])),
            fill_color,
            thickness=-1,
        )

    overlay = cv2.addWeighted(color_layer, blend_alpha, base, 1.0 - blend_alpha, 0.0)

    # Hücre sınırlarını belirginleştirmek için ince grid çizgileri çiziyoruz.
    for cell in cells:
        cv2.rectangle(
            overlay,
            (int(cell["x1"]), int(cell["y1"])),
            (int(cell["x2"]), int(cell["y2"])),
            (220, 220, 220),
            thickness=1,
        )

    # Yol kesintisi maskesinin dış konturlarını parlak sarı ile işaretliyoruz.
    if disruption_mask is not None and np.any(disruption_mask > 0):
        contour_input = np.where(disruption_mask > 0, np.uint8(255), np.uint8(0))
        contours, _ = cv2.findContours(
            contour_input, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), thickness=2)

    # Yüksek riskli hücrelerin (skor >= 60) merkezine okunaklı öncelik skoru yazdırıyoruz.
    for cell in cells:
        score = float(cell["priority_score"])
        if score < 60.0:
            continue

        label = f"{score:.0f}"
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cx = (int(cell["x1"]) + int(cell["x2"])) // 2
        cy = (int(cell["y1"]) + int(cell["y2"])) // 2
        tx = max(int(cell["x1"]) + 4, cx - text_size[0] // 2)
        ty = min(int(cell["y2"]) - 6, cy + text_size[1] // 2)

        cv2.putText(
            overlay,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            thickness=3,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return overlay
