import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def load_image(image_path):
    return np.array(Image.open(image_path).convert("RGB"))


def detect_face_and_glasses(image):
    gray = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)
    smoothed = ndimage.gaussian_filter(gray, sigma=1.5)
    gx = ndimage.sobel(smoothed, axis=1)
    gy = ndimage.sobel(smoothed, axis=0)
    magnitude = np.hypot(gx, gy)
    mask = magnitude > np.percentile(magnitude, 78)
    closed = ndimage.binary_closing(mask, structure=np.ones((9, 9)))
    labeled, num_features = ndimage.label(closed)
    h_img, w_img = gray.shape
    detections = []
    for label_id in range(1, num_features + 1):
        ys, xs = np.where(labeled == label_id)
        if len(xs) == 0 or len(ys) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        w = x2 - x1
        h = y2 - y1
        area = w * h
        ratio = h / float(w) if w > 0 else 0
        if area >= 4000 and 0.85 <= ratio <= 1.65 and y1 < int(h_img * 0.65):
            eye_patch = magnitude[
                y1 + int(h * 0.25) : y1 + int(h * 0.52),
                x1 + int(w * 0.15) : x1 + int(w * 0.85),
            ]
            glasses_detected = bool(
                eye_patch.size > 0
                and np.mean(eye_patch > np.percentile(magnitude, 75)) > 0.14
            )
            detections.append(
                {
                    "face": (x1, y1, w, h),
                    "glasses": glasses_detected,
                }
            )
    return detections


def draw_face_annotations(image, detections):
    pil_img = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(pil_img)
    for idx, det in enumerate(detections, start=1):
        x, y, w, h = det["face"]
        status_label = "Glasses Detected" if det["glasses"] else "No Glasses"
        color = (0, 200, 100) if det["glasses"] else (255, 160, 0)
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        draw.text((x, max(y - 16, 4)), f"Face {idx}: {status_label}", fill=color)
    return np.array(pil_img)


def save_result(image, output_path):
    Image.fromarray(image).save(output_path)
