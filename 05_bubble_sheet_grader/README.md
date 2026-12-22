# 05 — Automated Bubble-Sheet Exam Grader

Detects multiple-choice answer bubbles on an exam sheet using adaptive thresholding and contour analysis, measures fill ratios to identify marked choices, grades against an answer key, and saves an annotated output image.

## Output Preview
![Graded Bubble Sheet](bubble_output.jpg)

## How to Run
1. Save the input bubble-sheet image inside this folder as `bubble_input.jpg`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
