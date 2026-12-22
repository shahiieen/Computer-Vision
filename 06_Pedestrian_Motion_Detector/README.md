# Campus Pedestrian & Motion-Region Detector

Detects candidate pedestrian and motion-active regions across a campus walkway scene using grayscale conversion, Gaussian smoothing, edge detection, vertical morphological dilation, and area and aspect-ratio contour filtering.

![result](detected_pedestrians.jpg)

## Result
Analyzes `input2.jpg` to highlight candidate pedestrian regions with bounding boxes and labels, saving the output as `detected_pedestrians.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/06_Pedestrian_Motion_Detector
pip install -r requirements.txt
python main.py

## What I learned
Combining vertical morphological dilation with area and aspect-ratio filtering helps isolate upright human-like regions while reducing background noise.

## Built with
Python OpenCV NumPy Matplotlib
