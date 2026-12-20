import cv2
import numpy as np


def region_of_interest(edges):
  h, w = edges.shape
  mask = np.zeros_like(edges)
  polygon = np.array(
      [[
          (int(0.1 * w), h),
          (int(0.42 * w), int(0.6 * h)),
          (int(0.58 * w), int(0.6 * h)),
          (int(0.9 * w), h),
      ]],
      dtype=np.int32,
  )
  cv2.fillPoly(mask, polygon, 255)
  return cv2.bitwise_and(edges, mask)


def separate_and_draw_lanes(frame, lines):
  line_img = np.zeros_like(frame)
  if lines is None:
    return line_img

  left_lines = []
  right_lines = []

  for line in lines:
    x1, y1, x2, y2 = line[0]
    if x2 == x1:
      continue
    slope = (y2 - y1) / (x2 - x1)
    if abs(slope) < 0.3:
      continue
    if slope < 0:
      left_lines.append((x1, y1, x2, y2))
    else:
      right_lines.append((x1, y1, x2, y2))

  for x1, y1, x2, y2 in left_lines:
    cv2.line(line_img, (x1, y1), (x2, y2), (255, 0, 0), 3)

  for x1, y1, x2, y2 in right_lines:
    cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 0), 3)

  return cv2.addWeighted(frame, 0.8, line_img, 1.0, 0.0)
