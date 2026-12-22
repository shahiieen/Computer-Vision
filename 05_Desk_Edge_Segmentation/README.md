# Automated Bubble-Sheet Exam Grader

Rectifies photographed multiple-choice bubble sheets using perspective homography, applies adaptive thresholding, measures bubble fill ratios, and scores responses against an answer key[cite: 12].

![result](graded_sheet.jpg)

## Result
Processes a bubble-sheet image through rectification, adaptive thresholding, and bubble fill-ratio evaluation to produce `graded_sheet.jpg`[cite: 12].

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/05_Desk_Edge_Segmentation
pip install -r requirements.txt
jupyter notebook

## What I learned
Combining perspective rectification with adaptive thresholding and fill-ratio checks makes bubble detection more consistent across lighting variations[cite: 12].

## Built with
Python OpenCV NumPy Matplotlib
