# Kitchen Fruit Color-Zone Segmenter

Segments red, green, and yellow color zones across a kitchen fruit scene using RGB channel thresholding, morphological opening and closing, connected-component labeling, and area-filtered bounding boxes.

![result](segmented_kitchen_fruits.jpg)

## Result
Analyzes `input5.jpg` to localize major red, green, and yellow fruit regions with color-coded bounding boxes and labels, saving the output as `segmented_kitchen_fruits.jpg`.

## How to run
git clone https://github.com/shahiieen/Computer-Vision.git
cd Computer-Vision/09_Kitchen_Fruit_Segmenter
pip install -r requirements.txt
python main.py

## What I learned
Combining channel-difference color masks with morphological closing and opening cleans noisy speckles and groups adjacent pixels into clear regions.

## Built with
Python NumPy SciPy Pillow Matplotlib
