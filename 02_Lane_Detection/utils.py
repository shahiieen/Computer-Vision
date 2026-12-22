import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def region_of_interest(edges):
    h, w = edges.shape[:2]
    polygon = np.array(
        [
            [
                (int(w * 0.05), h),
                (int(w * 0.35), int(h * 0.50)),
                (int(w * 0.65), int(h * 0.50)),
                (int(w * 0.95), h),
            ]
        ],
        dtype=np.int32,
    )
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def separate_lane_lines(lines):
    left_lines = []
    right_lines = []
    if lines is None:
        return left_lines, right_lines
    for item in lines:
        coords = np.asarray(item).flatten()
        if coords.size < 4:
            continue
        x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.25 or abs(slope) > 4.0:
            continue
        if slope < 0:
            left_lines.append((x1, y1, x2, y2))
        else:
            right_lines.append((x1, y1, x2, y2))
    return left_lines, right_lines


def detect_lanes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 120)
    roi_edges = region_of_interest(edges)
    lines = cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=20,
        minLineLength=20,
        maxLineGap=30,
    )
    left_lines, right_lines = separate_lane_lines(lines)
    result = image.copy()
    for x1, y1, x2, y2 in left_lines:
        cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 4)
    for x1, y1, x2, y2 in right_lines:
        cv2.line(result, (x1, y1), (x2, y2), (255, 140, 0), 4)
    return result, len(left_lines), len(right_lines)


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
