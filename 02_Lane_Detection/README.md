# Ring-Road Lane & Vehicle-Edge Detector

Detects road lane markings from dashcam-style highway imagery using grayscale conversion, Gaussian blur, Canny edge detection, a trapezoidal region-of-interest mask, and Hough line detection with slope-based left and right lane separation.

![result](detected_lanes.jpg)

## Result
Separates and overlays detected left and right lane lines on highway road frames using Canny edges and Hough lines.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/02_Lane_Detection
pip install -r requirements.txt
python main.py

## What I learned
Filtering detected Hough lines by slope and restricting processing to a trapezoidal road region removes background edges and isolates left and right lane boundaries.

## Built with
Python OpenCV NumPy Matplotlib
