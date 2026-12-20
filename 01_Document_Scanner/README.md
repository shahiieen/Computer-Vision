# Automatic Document & ID Scanner

Turns an angled photo of a document or ID card into a flat, rectified scan using Canny edge detection, four-corner contour approximation, homography perspective warping, and adaptive thresholding.

![demo](demo.gif)

## Result
Rectifies angled page photos into flat scans with adaptive threshold binarization.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/01_Document_Scanner
pip install -r requirements.txt
python main.py

## What I learned
Finding the four corners of a skewed document and applying a perspective transform flattens angled views into a clean scan. Adaptive thresholding helps keep text and borders readable under uneven lighting.

## Built with
Python OpenCV NumPy Matplotlib
```[cite: 21, 22, 31]

اعمله وقول لي عشان أديك اللي بعده (`requirements.txt`).
