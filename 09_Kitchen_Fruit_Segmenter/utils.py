import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def load_image(image_path):
    return np.array(Image.open(image_path).convert("RGB"))


def segment_fruit_color_zones(image, min_area=1400):
    arr = image.astype(np.float32)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    red_mask = (r - g > 45) & (r - b > 45) & (r > 110)
    green_mask = (g - r > 22) & (g - b > 20) & (g > 75) & (r < 150)
    yellow_mask = (r > 155) & (g > 135) & (b < 110) & (np.abs(r - g) < 55)
    zones = {
        "Red Zone": red_mask,
        "Green Zone": green_mask,
        "Yellow Zone": yellow_mask,
    }
    structure = np.ones((7, 7))
    detections = []
    for label, mask in zones.items():
        cleaned = ndimage.binary_closing(mask, structure=structure, iterations=2)
        cleaned = ndimage.binary_opening(cleaned, structure=np.ones((5, 5)), iterations=1)
        labeled, count = ndimage.label(cleaned)
        for idx in range(1, count + 1):
            ys, xs = np.where(labeled == idx)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            area = (x2 - x1) * (y2 - y1)
            if area >= min_area:
                detections.append((label, (x1, y1, x2, y2)))
    return detections


def draw_fruit_zones(image, detections):
    pil_img = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(pil_img)
    palette = {
        "Red Zone": (235, 65, 65),
        "Green Zone": (55, 195, 95),
        "Yellow Zone": (245, 200, 45),
    }
    for label, (x1, y1, x2, y2) in detections:
        color = palette.get(label, (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, max(y1 - 15, 4)), label, fill=color)
    return np.array(pil_img)


def save_result(image, output_path):
    Image.fromarray(image).save(output_path)
