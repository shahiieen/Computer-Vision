# Directional Light & Shadow Region Analyzer

Analyzes directional lighting and shadow regions across an architectural brick surface using luminance conversion, Gaussian smoothing, percentile thresholding, and color-coded region overlays.

![result](analyzed_light_shadow.jpg)

## Result
Evaluates `input4.jpg` to highlight high-luminance lit areas and low-luminance shadow regions with percentage statistics, saving the output as `analyzed_light_shadow.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/08_Light_Shadow_Analyzer
pip install -r requirements.txt
python main.py

## What I learned
Smoothing luminance before percentile thresholding helps separate broad directional light and shadow zones from fine surface brick texture.

## Built with
Python NumPy SciPy Pillow Matplotlib
