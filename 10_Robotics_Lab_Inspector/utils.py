import math
import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def compute_quad_metrics(pts):
    pts_2d = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(pts_2d.astype(np.int32))
    dx = float(pts_2d[1][0] - pts_2d[0][0]) if len(pts_2d) >= 2 else 0.0
    dy = float(pts_2d[1][1] - pts_2d[0][1]) if len(pts_2d) >= 2 else 0.0
    angle_deg = math.degrees(math.atan2(dy, dx))
    return {
        "box": [int(x), int(y), int(w), int(h)],
        "angle_deg": round(angle_deg, 2),
    }


def detect_and_inspect_qr(image):
    detector = cv2.QRCodeDetector()
    annotated = image.copy()
    records = []

    retval, decoded_info, points, _ = detector.detectAndDecodeMulti(image)
    if retval and points is not None and len(points) > 0:
        for idx, pts in enumerate(points, start=1):
            payload = decoded_info[idx - 1] if decoded_info is not None and idx - 1 < len(decoded_info) else ""
            metrics = compute_quad_metrics(pts)
            poly = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(annotated, [poly], isClosed=True, color=(0, 220, 90), thickness=3)

            x, y, _, _ = metrics["box"]
            status_text = f"#{idx} {payload if payload else 'Unreadable'}"
            cv2.putText(
                annotated,
                status_text,
                (max(10, x), max(24, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 70),
                2,
            )
            records.append(
                {
                    "id": idx,
                    "decoded": bool(payload),
                    "payload": payload,
                    **metrics,
                }
            )
    else:
        single_data, single_pts, _ = detector.detectAndDecode(image)
        if single_pts is not None and len(single_pts) > 0:
            metrics = compute_quad_metrics(single_pts)
            poly = np.asarray(single_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(annotated, [poly], isClosed=True, color=(0, 220, 90), thickness=3)
            x, y, _, _ = metrics["box"]
            status_text = single_data if single_data else "QR Detected"
            cv2.putText(
                annotated,
                status_text,
                (max(10, x), max(24, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 70),
                2,
            )
            records.append(
                {
                    "id": 1,
                    "decoded": bool(single_data),
                    "payload": single_data,
                    **metrics,
                }
            )

    summary = f"QR Codes Inspected: {len(records)}"
    cv2.rectangle(annotated, (10, 10), (310, 44), (25, 25, 25), -1)
    cv2.putText(
        annotated,
        summary,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return annotated, records


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
