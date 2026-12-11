# Interactive Document Scanner and Perspective Corrector

COSC4373 Computer Vision project, Prince Mohammad Bin Fahd University.
Team: Jana Khazal (202200359), Ghade Almutairi (202200151).

The program takes a photo of a document, finds the four corners of the page, makes the page flat with a perspective transform, and saves a colour scan and a black-and-white scan. If it cannot find the page, it says so and the user clicks the four corners by hand.

## Where the code comes from
We started from the open-source scanner by **jo-he-cityzen**:
https://github.com/jo-he-cityzen/document-scanner (`main.py`).
We kept its main idea (blur, Canny, biggest four-corner contour, perspective warp) and added:

| Added by us | Why |
| --- | --- |
| Open any image (file dialog or command line) and webcam capture | the original reads one fixed file name |
| Detection on a 1000 px copy of the photo | big phone photos have too much detail (wood grain) |
| Lower Canny thresholds (50, 150) + dilation and erosion | the original Canny(190, 190) misses weak page borders |
| Two edge maps (plain Canny first, then dilated) | busy desks need the plain map, broken borders need the dilated one |
| Checks: 4 corners, convex, at least 5 % of the image | stops wrong crops |
| "No page found" message + manual corners | the original silently returns the photo |
| App with buttons, photo and scan side by side, Download as PNG / JPG / PDF | the original only opens OpenCV windows |
| Output size from the real side lengths, thin border trimmed | the original always makes 480 × 640 |
| Scan turned to portrait + Rotate button | photos taken sideways give a sideways page |
| Black-and-white scan (adaptive threshold), save to PNG | the original only shows windows |
| Unit tests and an evaluation script | to measure the results in the report |

## Folder structure
```text
document-scanner/
├── main.py                      # the scanner and the app
├── requirements.txt
├── input_images/                # real phone photos (one sideways) + 4 test photos
├── output/                      # saved scans
├── tests/test_scanner.py        # 7 unit tests
├── evaluation/
│   ├── make_test_photos.py      # makes tilted photos from the Kaggle receipts
│   ├── evaluate.py              # runs the test and makes the results + figures
│   └── kaggle_receipts.txt      # the 20 receipts we used
└── results/                     # summary.md, per_photo.csv and the figures
```

## Setup
Python 3.10 or newer (with Tkinter, included in the python.org installer).
```bash
pip install -r requirements.txt
```

## Run the scanner
```bash
python main.py                                         # open the app
python main.py input_images/real_photo1.jpg            # open the app with this photo
python main.py input_images/real_photo1.jpg --steps    # show every processing step
```
The app shows the photo with the detected page on the left and the flat scan (no background) on the right.

| Button | Action |
| --- | --- |
| Open Image | choose a photo |
| Camera | webcam preview with the outline; Space takes the photo |
| Manual Corners | click the 4 corners of the page on the left picture |
| Rotate | turn the scan 90° (the scan is already turned to portrait automatically) |
| Colour / B&W | switch the scan between colour and black-and-white |
| Download Scan | save the scan as PNG, JPG or PDF |

## Dataset
We use the Kaggle invoice and receipt images dataset given in the course:
<KAGGLE-DATASET-LINK>

Download the images into `data/kaggle`. The 20 receipts we tested are listed in `evaluation/kaggle_receipts.txt`.

## Reproduce the results in the report
The Kaggle images are flat scans, so `evaluation/make_test_photos.py` puts each receipt on a desk and photographs it with a virtual tilted camera (5 photos per receipt, fixed seeds 8000–8099). We know the real corners, so we can check each detection with IoU (correct if IoU ≥ 0.9).
```bash
python evaluation/evaluate.py --kaggle data/kaggle
```
This tests both our scanner and the original repo, prints the table and saves `results/summary.md`, `results/per_photo.csv` and the report figures. Expected: original repo 33 / 100 correct (11 wrong crops), ours 74 / 100 correct (0 wrong crops).

## Tests
```bash
python -m unittest discover -s tests -v
```

## References
- jo-he-cityzen, *document-scanner*, GitHub: https://github.com/jo-he-cityzen/document-scanner (our starting point)
- OpenCV documentation: Canny, morphological operations, contours, geometric transformations, thresholding, video capture — https://docs.opencv.org/4.x/
- Python `tkinter` documentation — https://docs.python.org/3/library/tkinter.html
- Pillow documentation — https://pillow.readthedocs.io/
- Kaggle invoice and receipt images dataset (see Dataset above)
- Parts of the code were written with help from Claude (Anthropic AI assistant).

Each function in `main.py` has a comment saying which reference it comes from and what we changed.

## Limitations
- The whole page and its four corners must be inside the photo.
- A white page on a white desk, a busy desk, or a finger on the edge can stop the detection; use `m` to click the corners.
- The page must be flat: a curled page stays curved after the warp.
