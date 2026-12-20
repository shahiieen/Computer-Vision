import cv2
import numpy as np


def order_points(pts):
  rect = np.zeros((4, 2), dtype="float32")
  s = pts.sum(axis=1)
  rect[0] = pts[np.argmin(s)]
  rect[2] = pts[np.argmax(s)]

  diff = np.diff(pts, axis=1)
  rect[1] = pts[np.argmin(diff)]
  rect[3] = pts[np.argmax(diff)]
  return rect


def get_document_contour(edges, fallback_shape):
  contours, _ = cv2.findContours(
      edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  contours = sorted(contours, key=cv2.contourArea, reverse=True)

  for c in contours:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
      return approx.reshape(4, 2)

  h, w = fallback_shape
  return np.array(
      [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32"
  )


def warp_document(orig, rect):
  (tl, tr, br, bl) = rect

  width_a = np.linalg.norm(br - bl)
  width_b = np.linalg.norm(tr - tl)
  max_width = max(int(width_a), int(width_b))

  height_a = np.linalg.norm(tr - br)
  height_b = np.linalg.norm(tl - bl)
  max_height = max(int(height_a), int(height_b))

  dst = np.array(
      [
          [0, 0],
          [max_width - 1, 0],
          [max_width - 1, max_height - 1],
          [0, max_height - 1],
      ],
      dtype="float32",
  )

  M = cv2.getPerspectiveTransform(rect, dst)
  return cv2.warpPerspective(orig, M, (max_width, max_height))
