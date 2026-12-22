# 06 — Sports Court Line Detector & Top-Down Tactical View

Detects court boundary and line markings using edge detection and probabilistic Hough lines, then transforms the angled court view into a top-down tactical projection via homography.

## Output Preview
![Top-Down Tactical Court View](court_output.jpg)

## How to Run
1. Save the input court image inside this folder as `court_input.jpg`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
