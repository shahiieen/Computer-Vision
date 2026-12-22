import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def preprocess_for_coins(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    return gray, blurred


def detect_coins(blurred, min_radius=15, max_radius=160):
    height, width = blurred.shape
    min_dist = max(20, int(min(height, width) * 0.05))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=110,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return np.empty((0, 3), dtype=int)
    return np.round(circles[0, :]).astype(int)


def sample_coin_saturation(image, cx, cy, r):
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    inner_r = max(4, int(r * 0.55))
    cv2.circle(mask, (int(cx), int(cy)), inner_r, 255, -1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat_values = hsv[:, :, 1][mask == 255]
    return float(np.mean(sat_values)) if sat_values.size > 0 else 0.0


def classify_coin(radius, max_radius, mean_sat):
    ratio = radius / max_radius if max_radius > 0 else 1.0
    if ratio >= 0.90:
        return "1.00 EGP", 1.0
    if ratio >= 0.76:
        return "0.50 EGP", 0.5
    return "0.25 EGP", 0.25


def sort_and_annotate_coins(image, circles):
    annotated = image.copy()
    if len(circles) == 0:
        cv2.putText(
            annotated,
            "No coins detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        return annotated, [], 0.0

    max_radius = int(np.max(circles[:, 2]))
    sorted_circles = sorted(circles, key=lambda c: (int(c[1]) // 70, int(c[0])))

    records = []
    total_value = 0.0

    for idx, (cx, cy, r) in enumerate(sorted_circles, start=1):
        sat = sample_coin_saturation(image, cx, cy, r)
        label, value = classify_coin(int(r), max_radius, sat)
        total_value += value

        records.append(
            {
                "id": idx,
                "x": int(cx),
                "y": int(cy),
                "radius": int(r),
                "label": label,
                "value": value,
            }
        )

        cv2.circle(annotated, (int(cx), int(cy)), int(r), (0, 255, 0), 2)
        cv2.circle(annotated, (int(cx), int(cy)), 3, (0, 0, 255), -1)
        cv2.putText(
            annotated,
            f"#{idx} {label}",
            (max(5, int(cx) - int(r)), max(22, int(cy) - int(r) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2,
        )

    summary = f"Detected: {len(records)} | Total Est.: {total_value:.2f} EGP"
    cv2.rectangle(annotated, (10, 10), (470, 48), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        summary,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return annotated, records, total_value
