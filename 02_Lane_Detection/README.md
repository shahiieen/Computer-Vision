# Ring-Road Lane & Vehicle-Edge Detector

Detects left and right road lane markings from highway or dashcam images using grayscale conversion, Gaussian blur, Canny edges, trapezoidal ROI masking, Hough line transform, and slope-based separation[cite: 11].

![result](detected_lanes.jpg)

## Result
Processes the road image through Canny edge detection, trapezoidal ROI filtering, and Hough line separation to highlight left and right lane segments in `detected_lanes.jpg`[cite: 11].

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/02_Lane_Detection
pip install -r requirements.txt
jupyter notebook

## What I learned
Restricting Hough line detection to a trapezoidal road region and filtering slopes separates left and right lane markings from background noise[cite: 11].

## Built with
Python OpenCV NumPy Matplotlib
