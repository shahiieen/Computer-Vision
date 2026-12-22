import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def segment_red_produce(image, min_area=400):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 70, 50], dtype=np.uint8)
    upper1 = np.array([12, 255, 255], dtype=np.uint8)
    lower2 = np.array([168, 70, 50], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
    return items, cleaned


def measure_and_annotate_produce(image, items, pixels_per_cm=None):
    annotated = image.copy()
    records = []
    for idx, cnt in enumerate(items, start=1):
        x, y, w, h = cv2.boundingRect(cnt)
        area_px = float(cv2.contourArea(cnt))
        if pixels_per_cm and pixels_per_cm > 0:
            w_label = f"{w / pixels_per_cm:.1f}cm"
            h_label = f"{h / pixels_per_cm:.1f}cm"
            size_text = f"#{idx} {w_label}x{h_label}"
        else:
            size_text = f"#{idx} {w}x{h}px"
        records.append(
            {
                "id": idx,
                "box": [int(x), int(y), int(w), int(h)],
                "area_px": round(area_px, 1),
            }
        )
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 90), 2)
        cv2.putText(
            annotated,
            size_text,
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            2,
        )
    summary = f"Items Segmented: {len(records)}"
    cv2.rectangle(annotated, (10, 10), (290, 44), (25, 25, 25), -1)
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
