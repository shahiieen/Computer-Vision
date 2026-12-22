import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    return image


def compute_edges_and_contours(image, min_area=1200):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = [c for c in contours if cv2.contourArea(c) >= min_area]
    return edges, filtered


def draw_segmented_objects(image, contours):
    result = image.copy()
    for idx, cnt in enumerate(contours, start=1):
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)
        cv2.rectangle(result, (x, y), (x + w, y + h), (255, 140, 0), 2)
        cv2.putText(
            result,
            f"Obj {idx}",
            (x, max(y - 6, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 140, 0),
            2,
        )
    return result


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
