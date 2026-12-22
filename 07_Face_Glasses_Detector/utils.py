import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    return image


def detect_face_and_glasses(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    edge_map = np.uint8(np.clip(magnitude, 0, 255))
    _, thresh = cv2.threshold(edge_map, 85, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
    detections = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        ratio = h / float(w) if w > 0 else 0
        if area >= 4000 and 0.85 <= ratio <= 1.65 and y < int(h_img * 0.65):
            eye_band = edge_map[
                y + int(h * 0.25) : y + int(h * 0.52),
                x + int(w * 0.15) : x + int(w * 0.85),
            ]
            glasses_detected = bool(eye_band.size > 0 and np.mean(eye_band > 70) > 0.12)
            detections.append(
                {
                    "face": (x, y, w, h),
                    "eyes": [],
                    "glasses": glasses_detected,
                }
            )
    return detections


def draw_face_annotations(image, detections):
    output = image.copy()
    for idx, det in enumerate(detections, start=1):
        x, y, w, h = det["face"]
        status_label = "Glasses Detected" if det["glasses"] else "No Glasses"
        color = (0, 200, 100) if det["glasses"] else (255, 160, 0)
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            output,
            f"Face {idx}: {status_label}",
            (x, max(y - 10, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return output


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
