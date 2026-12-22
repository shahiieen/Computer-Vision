import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def preprocess_sheet(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        8,
    )
    return gray, blurred, thresh


def find_bubble_candidates(thresh, min_size=12, max_size=90, min_area=80):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect = w / float(h) if h > 0 else 0.0
        if min_size <= w <= max_size and min_size <= h <= max_size and 0.7 <= aspect <= 1.4 and area >= min_area:
            roi = thresh[y : y + h, x : x + w]
            fill_ratio = float(np.count_nonzero(roi)) / float(w * h)
            candidates.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "w": int(w),
                    "h": int(h),
                    "cx": int(x + w / 2),
                    "cy": int(y + h / 2),
                    "fill_ratio": fill_ratio,
                }
            )
    candidates.sort(key=lambda b: (b["cy"] // 25, b["cx"]))
    return candidates


def grade_sheet(image, answer_key=None, choices_per_question=5, fill_threshold=0.35):
    _, _, thresh = preprocess_sheet(image)
    candidates = find_bubble_candidates(thresh)
    annotated = image.copy()

    num_questions = len(candidates) // choices_per_question
    if num_questions == 0:
        cv2.putText(
            annotated,
            "No complete question rows detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
        )
        return annotated, 0, 0, []

    if answer_key is None or len(answer_key) < num_questions:
        base_key = answer_key if answer_key else []
        answer_key = list(base_key) + [0] * (num_questions - len(base_key))

    correct = 0
    results = []

    for q_idx in range(num_questions):
        row = candidates[q_idx * choices_per_question : (q_idx + 1) * choices_per_question]
        row = sorted(row, key=lambda b: b["cx"])
        best_idx = max(range(len(row)), key=lambda i: row[i]["fill_ratio"])
        best_fill = row[best_idx]["fill_ratio"]
        marked = best_idx if best_fill >= fill_threshold else -1
        expected = answer_key[q_idx]
        is_correct = marked == expected
        if is_correct:
            correct += 1

        results.append(
            {
                "question": q_idx + 1,
                "marked": marked,
                "expected": expected,
                "correct": is_correct,
            }
        )

        for c_idx, b in enumerate(row):
            pt1 = (b["x"], b["y"])
            pt2 = (b["x"] + b["w"], b["y"] + b["h"])
            if c_idx == marked and is_correct:
                cv2.rectangle(annotated, pt1, pt2, (0, 200, 0), 2)
            elif c_idx == marked and not is_correct:
                cv2.rectangle(annotated, pt1, pt2, (0, 0, 255), 2)
            elif c_idx == expected:
                cv2.rectangle(annotated, pt1, pt2, (255, 160, 0), 2)

    score_text = f"Score: {correct}/{num_questions}"
    cv2.rectangle(annotated, (10, 10), (260, 46), (25, 25, 25), -1)
    cv2.putText(
        annotated,
        score_text,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return annotated, correct, num_questions, results


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
