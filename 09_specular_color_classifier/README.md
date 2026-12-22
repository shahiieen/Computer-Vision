# 09 — Specular vs. Matte Color & Texture Classifier

Segments distinct colored regions in HSV space, suppresses specular highlights, extracts color saturation/value and local texture/edge cues, and classifies matte versus glossy/specular regions with an annotated output image.

## Output Preview
![Classified Matte and Specular Regions](specular_output.jpg)

## How to Run
1. Save the input image inside this folder as `specular_input.jpg`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
