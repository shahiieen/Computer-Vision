import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def segment_colored_regions(image, min_area=1500):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Mask out bright low-saturation specular highlights
    specular_glare = (val > 225) & (sat < 65)
    colored_mask = ((sat > 55) & (val > 40) & (~specular_glare)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned = cv2.morphologyEx(colored_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
    regions.sort(key=lambda c: cv2.boundingRect(c)[0])
    return regions, cleaned


def analyze_surface_finish(bgr_roi, hsv_roi, mask_roi):
    gray_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    val_roi = hsv_roi[:, :, 2]
    sat_roi = hsv_roi[:, :, 1]

    active = mask_roi > 0
    mean_hue = float(np.mean(hsv_roi[:, :, 0][active])) if np.any(active) else float(np.mean(hsv_roi[:, :, 0]))
    mean_sat = float(np.mean(sat_roi[active])) if np.any(active) else float(np.mean(sat_roi))
    highlight_ratio = float(np.mean((val_roi > 215) & (sat_roi < 80)))

    # Glossy surfaces tend to show stronger highlight contrast or smoother/sharper specular gradients
    is_glossy = (highlight_ratio >= 0.03) or (lap_var < 45.0 and mean_sat > 110.0)
    finish_type = "Glossy/Specular" if is_glossy else "Matte"

    if mean_hue < 12 or mean_hue > 168:
        color_name = "Red"
    elif 95 <= mean_hue <= 135:
        color_name = "Blue"
    elif 35 <= mean_hue < 95:
        color_name = "Green"
    elif 12 <= mean_hue < 35:
        color_name = "Yellow/Orange"
    else:
        color_name = "Colored"

    return {
        "color": color_name,
        "finish": finish_type,
        "laplacian_var": round(lap_var, 2),
        "highlight_ratio": round(highlight_ratio, 4),
    }


def classify_and_annotate(image, min_area=1500):
    regions, _ = segment_colored_regions(image, min_area=min_area)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    annotated = image.copy()
    records = []

    for idx, cnt in enumerate(regions, start=1):
        x, y, w, h = cv2.boundingRect(cnt)
        bgr_roi = image[y : y + h, x : x + w]
        hsv_roi = hsv[y : y + h, x : x + w]

        local_mask = np.zeros((h, w), dtype=np.uint8)
        shifted_cnt = cnt - np.array([x, y])
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, -1)

        info = analyze_surface_finish(bgr_roi, hsv_roi, local_mask)
        label = f"#{idx} {info['color']} ({info['finish']})"
        box_color = (255, 160, 0) if info["finish"] == "Glossy/Specular" else (0, 210, 90)

        record = {
            "id": idx,
            "box": [int(x), int(y), int(w), int(h)],
            **info,
        }
        records.append(record)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            annotated,
            label,
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
        )

    summary = f"Regions Classified: {len(records)}"
    cv2.rectangle(annotated, (10, 10), (300, 44), (25, 25, 25), -1)
    cv2.putText(
        annotated,
        summary,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return annotated, records


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
