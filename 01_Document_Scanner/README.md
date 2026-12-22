# Automatic Document & ID Scanner

Rectifies angled document or ID photos into a clean flat scan using Canny edge detection, quadrilateral contour approximation, perspective homography warping, and adaptive thresholding.

![result](scanned_document.jpg)

## Result
Processes `input1.jpg` through edge detection, four-point perspective warping, and adaptive thresholding to produce a rectified scan saved as `scanned_document.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/01_Document_Scanner
pip install -r requirements.txt
jupyter notebook

## What I learned
Ordering four detected corners consistently and applying adaptive thresholding after perspective warping produces clean, readable scans even under uneven lighting.

## Built with
Python OpenCV NumPy Matplotlib
