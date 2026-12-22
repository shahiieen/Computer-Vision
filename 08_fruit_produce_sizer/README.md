# 08 — Photogrammetric Fruit & Produce Sizer

Segments ripe red produce items on a flat surface using HSV color thresholding and morphological cleanup, extracts bounding boxes and pixel dimensions, and exports an annotated image with item counts and relative size metrics.

## Output Preview
![Segmented and Sized Produce](produce_output.jpg)

## How to Run
1. Save the input produce image inside this folder as `produce_input.jpg`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
