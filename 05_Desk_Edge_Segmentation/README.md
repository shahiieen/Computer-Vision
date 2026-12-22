# Office-Desk Edge & Contour Segmentation

Segments objects and structural boundaries on an office desk scene using grayscale conversion, Gaussian blur, Canny edge detection, morphological dilation, and area-filtered contour extraction.

![result](segmented_desk.jpg)

## Result
Detects edges and outlines segmented regions on `input1.jpg` with bounding boxes and labels, saving the output as `segmented_desk.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/05_Desk_Edge_Segmentation
pip install -r requirements.txt
python main.py

## What I learned
Combining Canny edge detection with morphological dilation and minimum contour area filtering connects broken edges and highlights main desk objects cleanly.

## Built with
Python OpenCV NumPy Matplotlib
