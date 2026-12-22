import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def rectify_sheet(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > (h * w * 0.20):
            rect = order_points(approx.reshape(4, 2))
            dst = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                dtype="float32",
            )
            matrix = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(image, matrix, (w, h))
    return image.copy()


def grade_bubble_sheet(image, answer_key=None, num_questions=5, choices_per_q=4):
    if answer_key is None:
        answer_key = [0] * num_questions
    rectified = rectify_sheet(image)
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        8,
    )
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h) if h > 0 else 0.0
        area = cv2.contourArea(cnt)
        if 12 <= w <= 90 and 12 <= h <= 90 and 0.75 <= aspect <= 1.35 and area >= 100:
            roi = thresh[y : y + h, x : x + w]
            fill_ratio = float(np.count_nonzero(roi)) / float(w * h)
            bubbles.append((x, y, w, h, fill_ratio))
    bubbles.sort(key=lambda b: (b[1] // 30, b[0]))
    annotated = rectified.copy()
    correct_count = 0
    total_q = min(num_questions, max(1, len(bubbles) // choices_per_q))
    for q_idx in range(total_q):
        group = bubbles[q_idx * choices_per_q : (q_idx + 1) * choices_per_q]
        if len(group) < choices_per_q:
            continue
        best_choice = max(range(len(group)), key=lambda idx: group[idx][4])
        best_fill = group[best_choice][4]
        is_marked = best_fill > 0.35
        is_correct = is_marked and (best_choice == answer_key[q_idx])
        if is_correct:
            correct_count += 1
        for c_idx, (x, y, w, h, _) in enumerate(group):
            if c_idx == best_choice and is_marked:
                color = (0, 220, 0) if is_correct else (0, 0, 255)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
            elif c_idx == answer_key[q_idx]:
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 180, 0), 2)
    return annotated, correct_count, total_q


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
