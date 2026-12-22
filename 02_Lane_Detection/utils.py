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
                (int(w * 0.10), h),
                (int(w * 0.43), int(h * 0.58)),
                (int(w * 0.57), int(h * 0.58)),
                (int(w * 0.90), h),
            ]
        ],
        dtype=np.int32,
    )
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def separate_lane_lines(lines, y_min, y_max):
    left_lines = []
    right_lines = []
    if lines is None:
        return left_lines, right_lines
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.35 or abs(slope) > 2.5:
            continue
        if slope < 0:
            left_lines.append((x1, y1, x2, y2))
        else:
            right_lines.append((x1, y1, x2, y2))
    return left_lines, right_lines


def detect_lanes(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    roi_edges = region_of_interest(edges)
    lines = cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=35,
        maxLineGap=25,
    )
    left_lines, right_lines = separate_lane_lines(lines, int(h * 0.58), h)
    result = image.copy()
    for x1, y1, x2, y2 in left_lines:
        cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 4)
    for x1, y1, x2, y2 in right_lines:
        cv2.line(result, (x1, y1), (x2, y2), (255, 140, 0), 4)
    return result, len(left_lines), len(right_lines)


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
