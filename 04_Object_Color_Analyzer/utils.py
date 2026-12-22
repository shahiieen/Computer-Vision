import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")
    return image


def extract_color_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    warm_wood_mask = cv2.inRange(hsv, np.array([8, 40, 40]), np.array([28, 220, 230]))
    light_paper_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 55, 255]))
    dark_object_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 75]))
    kernel = np.ones((5, 5), np.uint8)
    warm_wood_mask = cv2.morphologyEx(warm_wood_mask, cv2.MORPH_OPEN, kernel)
    light_paper_mask = cv2.morphologyEx(light_paper_mask, cv2.MORPH_OPEN, kernel)
    dark_object_mask = cv2.morphologyEx(dark_object_mask, cv2.MORPH_OPEN, kernel)
    return {
        "warm_wood": warm_wood_mask,
        "light_paper": light_paper_mask,
        "dark_objects": dark_object_mask,
    }


def analyze_regions(image, masks, min_area=1500):
    annotated = image.copy()
    total_pixels = image.shape[0] * image.shape[1]
    summary = {}
    colors = {
        "warm_wood": (42, 165, 212),
        "light_paper": (255, 190, 60),
        "dark_objects": (60, 220, 120),
    }
    for name, mask in masks.items():
        pixel_count = int(np.count_nonzero(mask))
        summary[name] = round((pixel_count / total_pixels) * 100, 2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box_color = colors.get(name, (0, 255, 255))
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)
                cv2.putText(
                    annotated,
                    name,
                    (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_color,
                    2,
                )
    return annotated, summary


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
