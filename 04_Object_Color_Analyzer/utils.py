import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def detect_coins(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(int(min_dim * 0.08), 25),
        param1=100,
        param2=32,
        minRadius=max(int(min_dim * 0.03), 12),
        maxRadius=max(int(min_dim * 0.22), 40),
    )
    if circles is None:
        return []
    return np.round(circles[0, :]).astype(int)


def classify_and_annotate_coins(image, coins):
    if len(coins) == 0:
        return image.copy(), 0, 0.0
    radii = coins[:, 2].astype(np.float32)
    median_r = float(np.median(radii))
    result = image.copy()
    total_value = 0.0
    for (x, y, r) in coins:
        ratio = r / median_r if median_r > 0 else 1.0
        if ratio >= 1.12:
            label = "1 EGP"
            value = 1.0
            color = (0, 220, 120)
        elif ratio >= 0.92:
            label = "0.50 EGP"
            value = 0.5
            color = (255, 180, 30)
        else:
            label = "0.25 EGP"
            value = 0.25
            color = (80, 170, 255)
        total_value += value
        cv2.circle(result, (x, y), r, color, 3)
        cv2.circle(result, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(
            result,
            label,
            (max(x - r, 5), max(y - r - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return result, len(coins), total_value


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
