import cv2
import numpy as np
import matplotlib.pyplot as plt
from utils import region_of_interest


def draw_lanes(frame, lines):
    line_img = np.zeros_like(frame)
    if lines is None:
        return frame
    left_fit = []
    right_fit = []
    for line in lines:
        coords = np.asarray(line).reshape(-1)
        if coords.size < 4:
            continue
        x1, y1, x2, y2 = coords[:4]
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        if slope < -0.5:
            left_fit.append((slope, intercept))
        elif slope > 0.5:
            right_fit.append((slope, intercept))
    h, w, _ = frame.shape
    y1 = h
    y2 = int(h * 0.6)
    for group in (left_fit, right_fit):
        if len(group) == 0:
            continue
        slope_avg, intercept_avg = np.mean(group, axis=0)
        if abs(slope_avg) < 1e-5:
            continue
        x1_line = int((y1 - intercept_avg) / slope_avg)
        x2_line = int((y2 - intercept_avg) / slope_avg)
        x1_line = int(np.clip(x1_line, -w, 2 * w))
        x2_line = int(np.clip(x2_line, -w, 2 * w))
        cv2.line(line_img, (x1_line, y1), (x2_line, y2), (0, 255, 0), 8)
    return cv2.addWeighted(frame, 0.8, line_img, 1.0, 1.0)


img = cv2.imread("road.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)
roi = region_of_interest(edges)
lines = cv2.HoughLinesP(roi, 1, np.pi / 180, 50, minLineLength=40, maxLineGap=100)
result = draw_lanes(img, lines)

cv2.imwrite("detected_lanes.jpg", result)
plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
