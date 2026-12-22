# Robotics Lab Component & Marker Inspector

Inspects a robotics workbench scene by applying Gaussian smoothing, Sobel gradient magnitude computation, morphological closing and opening, connected-component labeling, and contrast-based region tagging.

![result](inspected_robotics_lab.jpg)

## Result
Processes `input6.jpg` to detect prominent workbench and marker regions with bounding boxes and labels, saving the output as `inspected_robotics_lab.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/10_Robotics_Lab_Inspector
pip install -r requirements.txt
python main.py

## What I learned
Combining edge magnitude masks with morphological filtering and local contrast evaluation helps isolate structured regions across complex lab scenes.

## Built with
Python NumPy SciPy Pillow Matplotlib
