import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    return image


def detect_pedestrian_regions(image, min_area=1500):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 55, 165)
    vertical_kernel = np.ones((9, 3), np.uint8)
    dilated = cv2.dilate(edges, vertical_kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = h / float(w) if w > 0 else 0
        if area >= min_area and 1.15 <= aspect_ratio <= 4.5 and y > int(h_img * 0.2):
            boxes.append((x, y, w, h))
    return boxes


def draw_detections(image, boxes):
    output = image.copy()
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 220, 120), 2)
        cv2.putText(
            output,
            f"Person {idx}",
            (x, max(y - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 120),
            2,
        )
    return output


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
