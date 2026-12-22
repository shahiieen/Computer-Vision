import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    return image


def detect_pedestrian_regions(image, min_area=1800):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, _ = hog.detectMultiScale(blurred, winStride=(8, 8), padding=(8, 8), scale=1.05)
    valid_rects = []
    for (x, y, w, h) in rects:
        if w * h >= min_area:
            valid_rects.append((x, y, w, h))
    if not valid_rects:
        edges = cv2.Canny(blurred, 60, 160)
        kernel = np.ones((7, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = gray.shape
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h >= min_area and h > w * 1.2 and y > int(h_img * 0.25):
                valid_rects.append((x, y, w, h))
    return valid_rects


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
