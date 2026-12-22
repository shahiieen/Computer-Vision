# Egyptian Currency Coin Counter & Sorter

Detects and bins scattered coins from an overhead photo using Gaussian blur, Hough circle detection, relative radius calibration, and total value estimation[cite: 12].

![result](counted_coins.jpg)

## Result
Detects circular coin candidates with `HoughCircles` and estimates coin counts and total value in `counted_coins.jpg`[cite: 12].

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/04_Object_Color_Analyzer
pip install -r requirements.txt
jupyter notebook

## What I learned
Smoothing noise before `HoughCircles` and normalizing detected radii against reference scale improves circular coin localization and denomination sorting[cite: 12].

## Built with
Python OpenCV NumPy Matplotlib
