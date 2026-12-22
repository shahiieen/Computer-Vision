import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def detect_court_lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=50,
        maxLineGap=20,
    )
    annotated = image.copy()
    line_count = 0
    if lines is not None:
        for item in lines:
            coords = np.asarray(item).flatten()
            if coords.size >= 4:
                x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 120), 2)
                line_count += 1
    return annotated, edges, line_count


def warp_top_down_view(image, out_w=600, out_h=400):
    h, w = image.shape[:2]
    src = np.float32(
        [
            [int(w * 0.25), int(h * 0.26)],
            [int(w * 0.72), int(h * 0.26)],
            [int(w * 0.84), int(h * 0.88)],
            [int(w * 0.03), int(h * 0.88)],
        ]
    )
    dst = np.float32(
        [
            [0, 0],
            [out_w - 1, 0],
            [out_w - 1, out_h - 1],
            [0, out_h - 1],
        ]
    )
    homography = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, homography, (out_w, out_h))
    return warped, homography


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
