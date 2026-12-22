import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    return image


def detect_face_and_glasses(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )
    faces = face_cascade.detectMultiScale(
        equalized, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
    detections = []
    for (x, y, w, h) in faces:
        roi_gray = equalized[y : y + int(h * 0.65), x : x + w]
        eyes = eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)
        )
        eye_band = equalized[y + int(h * 0.25) : y + int(h * 0.52), x + int(w * 0.15) : x + int(w * 0.85)]
        glasses_detected = False
        if eye_band.size > 0:
            edges = cv2.Canny(cv2.GaussianBlur(eye_band, (3, 3), 0), 60, 150)
            edge_density = np.mean(edges > 0)
            if len(eyes) >= 1 and edge_density > 0.09:
                glasses_detected = True
        detections.append(
            {
                "face": (x, y, w, h),
                "eyes": [(x + ex, y + ey, ew, eh) for (ex, ey, ew, eh) in eyes],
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
        for (ex, ey, ew, eh) in det["eyes"]:
            cv2.rectangle(output, (ex, ey), (ex + ew, ey + eh), (255, 220, 0), 1)
    return output


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
