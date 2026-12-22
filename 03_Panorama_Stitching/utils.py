import cv2
import numpy as np


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")
    return image


def detect_and_match_features(img1, img2, ratio=0.75):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create()
        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        detector = cv2.ORB_create(nfeatures=2000)
        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return kp1, kp2, []
    knn_matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for pair in knn_matches:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good_matches.append(pair[0])
    return kp1, kp2, good_matches


def stitch_two_images(left_img, right_img, ratio=0.75, ransac_thresh=4.0):
    kp_left, kp_right, good_matches = detect_and_match_features(left_img, right_img, ratio=ratio)
    if len(good_matches) < 4:
        h = max(left_img.shape[0], right_img.shape[0])
        l_pad = cv2.resize(left_img, (int(left_img.shape[1] * h / left_img.shape[0]), h))
        r_pad = cv2.resize(right_img, (int(right_img.shape[1] * h / right_img.shape[0]), h))
        return np.hstack([l_pad, r_pad]), 0, len(good_matches)
    src_pts = np.float32([kp_right[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_left[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if homography is None:
        h = max(left_img.shape[0], right_img.shape[0])
        l_pad = cv2.resize(left_img, (int(left_img.shape[1] * h / left_img.shape[0]), h))
        r_pad = cv2.resize(right_img, (int(right_img.shape[1] * h / right_img.shape[0]), h))
        return np.hstack([l_pad, r_pad]), 0, len(good_matches)
    inliers = int(mask.ravel().sum()) if mask is not None else 0
    h_l, w_l = left_img.shape[:2]
    h_r, w_r = right_img.shape[:2]
    corners_r = np.float32([[0, 0], [0, h_r], [w_r, h_r], [w_r, 0]]).reshape(-1, 1, 2)
    warped_corners_r = cv2.perspectiveTransform(corners_r, homography)
    corners_l = np.float32([[0, 0], [0, h_l], [w_l, h_l], [w_l, 0]]).reshape(-1, 1, 2)
    all_corners = np.concatenate((corners_l, warped_corners_r), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    x_min = min(x_min, 0)
    y_min = min(y_min, 0)
    trans_dist = [-x_min, -y_min]
    trans_mat = np.array([[1, 0, trans_dist[0]], [0, 1, trans_dist[1]], [0, 0, 1]], dtype=np.float64)
    out_w = max(x_max - x_min, 100)
    out_h = max(y_max - y_min, 100)
    panorama = cv2.warpPerspective(right_img, trans_mat @ homography, (out_w, out_h))
    y_start, y_end = trans_dist[1], trans_dist[1] + h_l
    x_start, x_end = trans_dist[0], trans_dist[0] + w_l
    overlap = panorama[y_start:y_end, x_start:x_end]
    mask_right = (overlap > 0).astype(np.float32)
    blended = np.where(mask_right > 0, (0.5 * overlap + 0.5 * left_img).astype(np.uint8), left_img)
    panorama[y_start:y_end, x_start:x_end] = blended
    return panorama, inliers, len(good_matches)


def save_result(image, output_path):
    cv2.imwrite(output_path, image)
