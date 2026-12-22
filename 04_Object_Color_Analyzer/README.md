# Study-Table Object & Color-Region Analyzer

Analyzes indoor study-table scenes by converting images to HSV color space, isolating warm wood, light paper, and dark object regions with morphological filtering, and drawing bounding boxes with percentage coverage metrics.

![result](output_analysis.jpg)

## Result
Detects and labels color-based regions on the library study table and saves the annotated output as `output_analysis.jpg` along with pixel coverage percentages.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/04_Object_Color_Analyzer
pip install -r requirements.txt
python main.py

## What I learned
HSV color thresholding combined with morphological opening and contour filtering isolates distinct surface and object regions while reducing small noise.

## Built with
Python OpenCV NumPy Matplotlib
