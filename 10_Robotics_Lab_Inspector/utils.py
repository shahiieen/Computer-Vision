import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def load_image(image_path):
    return np.array(Image.open(image_path).convert("RGB"))


def inspect_lab_components(image, min_area=2500):
    gray = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)
    smoothed = ndimage.gaussian_filter(gray, sigma=1.5)
    gx = ndimage.sobel(smoothed, axis=1)
    gy = ndimage.sobel(smoothed, axis=0)
    magnitude = np.hypot(gx, gy)
    edge_mask = magnitude > np.percentile(magnitude, 80)
    closed = ndimage.binary_closing(edge_mask, structure=np.ones((11, 11)), iterations=2)
    opened = ndimage.binary_opening(closed, structure=np.ones((7, 7)), iterations=1)
    labeled, count = ndimage.label(opened)
    h_img, w_img = gray.shape
    detections = []
    for idx in range(1, count + 1):
        ys, xs = np.where(labeled == idx)
        if len(xs) == 0 or len(ys) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        area = (x2 - x1) * (y2 - y1)
        if area >= min_area and y1 > int(h_img * 0.12):
            region_patch = gray[y1:y2, x1:x2]
            contrast_score = float(np.std(region_patch)) if region_patch.size > 0 else 0.0
            tag = "Marker/Sensor Grid" if contrast_score > 45.0 else "Lab Unit"
            detections.append((tag, (x1, y1, x2, y2)))
    return detections


def draw_lab_annotations(image, detections):
    pil_img = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(pil_img)
    for idx, (tag, (x1, y1, x2, y2)) in enumerate(detections, start=1):
        color = (0, 210, 140) if "Marker" in tag else (255, 165, 30)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, max(y1 - 15, 4)), f"{idx}. {tag}", fill=color)
    return np.array(pil_img)


def save_result(image, output_path):
    Image.fromarray(image).save(output_path)
