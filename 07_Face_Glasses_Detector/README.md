# Student Portrait Face & Glasses Detector

Detects candidate face regions and evaluates glasses presence around the eye region on a portrait image using grayscale conversion, Gaussian smoothing, Sobel gradient magnitude, morphological closing, contour filtering, and eye-region edge density analysis.

![result](detected_face_glasses.jpg)

## Result
Analyzes `input3.jpg` to localize candidate face regions and annotate glasses detection status, saving the output as `detected_face_glasses.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/07_Face_Glasses_Detector
pip install -r requirements.txt
python main.py

## What I learned
Combining gradient magnitude morphology with localized eye-band edge density provides a lightweight way to inspect facial regions and glasses cues.

## Built with
Python OpenCV NumPy Matplotlib
