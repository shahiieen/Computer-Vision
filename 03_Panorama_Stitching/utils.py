import cv2
import numpy as np


def load_images(image_paths):
    images = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is not None:
            images.append(img)
    return images


def stitch_panorama(images):
    if len(images) < 2:
        raise ValueError("At least two images are required to stitch a panorama.")
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(images)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"Panorama stitching failed with status code: {status}")
    return crop_black_borders(panorama)


def crop_black_borders(image, threshold=1):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > threshold
    coords = np.argwhere(mask)
    if coords.size == 0:
        return image
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return image[y0:y1, x0:x1]


def save_image(image, output_path):
    cv2.imwrite(output_path, image)
