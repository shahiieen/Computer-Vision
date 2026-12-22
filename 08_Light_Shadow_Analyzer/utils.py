import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def load_image(image_path):
    return np.array(Image.open(image_path).convert("RGB"))


def analyze_light_and_shadow(image):
    luminance = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)
    smooth_lum = ndimage.gaussian_filter(luminance, sigma=12.0)
    high_thresh = np.percentile(smooth_lum, 68)
    low_thresh = np.percentile(smooth_lum, 32)
    lit_mask = smooth_lum >= high_thresh
    shadow_mask = smooth_lum <= low_thresh
    overlay = image.copy().astype(np.float32)
    overlay[lit_mask] = overlay[lit_mask] * 0.7 + np.array([255.0, 215.0, 90.0]) * 0.3
    overlay[shadow_mask] = overlay[shadow_mask] * 0.7 + np.array([70.0, 120.0, 220.0]) * 0.3
    lit_ratio = float(np.mean(lit_mask) * 100.0)
    shadow_ratio = float(np.mean(shadow_mask) * 100.0)
    return np.clip(overlay, 0, 255).astype(np.uint8), lit_ratio, shadow_ratio


def draw_light_summary(image, lit_ratio, shadow_ratio):
    pil_img = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([16, 16, 360, 68], fill=(20, 20, 25))
    draw.text(
        (26, 24),
        f"Lit Area: {lit_ratio:.1f}% | Shadow Area: {shadow_ratio:.1f}%",
        fill=(255, 235, 160),
    )
    draw.text(
        (26, 44),
        "Yellow: Directional Light | Blue: Shadow Region",
        fill=(220, 235, 255),
    )
    return np.array(pil_img)


def save_result(image, output_path):
    Image.fromarray(image).save(output_path)
