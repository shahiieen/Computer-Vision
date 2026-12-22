# 10 — QR Code & Label Inspector

Detects and decodes QR codes in an input image using OpenCV's `QRCodeDetector`, computes bounding-box dimensions and orientation angle, and exports an annotated image with decoded payloads and inspection status.

## Output Preview
![Inspected QR Code Output](qr_output.jpg)

## How to Run
1. Save the input image inside this folder as `qr_input.jpg`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
