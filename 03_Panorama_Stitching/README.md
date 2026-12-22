# Landmark & Campus Panorama Stitcher

Stitches overlapping images into a wide panorama using feature detection and matching, Lowe's ratio test, RANSAC homography estimation, perspective warping, and overlap blending.

![result](panorama_result%20(1).jpg)

## Result
Aligns overlapping views via RANSAC homography and inverse/perspective warping to generate `panorama_result (1).jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/03_Panorama_Stitching
pip install -r requirements.txt
jupyter notebook

## What I learned
Filtering descriptor matches with a ratio test and estimating homography with RANSAC prevents outlier matches from distorting the stitched panorama.

## Built with
Python OpenCV NumPy Matplotlib
