# Face Mask Segmentation using Digital Image Processing

Digital Image Processing Mini Project — segmenting face-mask regions
from face images using classical (non-deep-learning) Digital Image
Processing techniques, implemented in Python with OpenCV in Google
Colab.

## Overview

This project implements and compares three segmentation approaches for
locating the face-mask region in an image:

1. **Otsu Thresholding** — automatic global thresholding on the
   grayscale image.
2. **HSV-based Segmentation** — Otsu thresholding on the Saturation
   channel after converting to HSV color space.
3. **GrabCut Segmentation** — iterative foreground/background
   graph-cut segmentation.

Each predicted mask is compared against a manually-labelled
ground-truth mask using **Intersection over Union (IoU)**, the **Dice
coefficient**, and **Pixel Accuracy**.

**Workflow:**

```
Input Image → Preprocessing → Noise Removal → Segmentation
→ Morphological Processing → Predicted Mask
→ Ground Truth Comparison → Evaluation
```

## Dataset

- 222 original face images
- 222 corresponding ground-truth masks
- 222 matched image-mask pairs

See [`dataset/README.md`](dataset/README.md) for the expected folder
layout (the images themselves are not included in this repository).

## Methodology

| Step | Technique |
| --- | --- |
| Preprocessing | Resize to 256×256, BGR→RGB, 5×5 Gaussian blur |
| Ground truth prep | Grayscale read, resize, binarize at threshold 127 |
| Otsu thresholding | Automatic histogram-based threshold (example value: 117.0) |
| Canny edge detection | Thresholds 50 (low) / 150 (high) |
| Morphological processing | 5×5 kernel, opening then closing |
| HSV segmentation | Otsu threshold on the Saturation channel |
| GrabCut | Rectangle-initialized, 5 iterations |

## Results

| Metric | Otsu | HSV | GrabCut |
| --- | --- | --- | --- |
| IoU | 0.0396 | 0.0107 | 0.0747 |
| Dice Coefficient | 0.0704 | 0.0182 | 0.1251 |
| Pixel Accuracy | 0.4645 | 0.7277 | 0.7643 |

**GrabCut** achieved the best overall performance across all three
metrics. See [`results/result_analysis.md`](results/result_analysis.md)
for a detailed discussion.

## Visual Comparison

| Original & Ground Truth | Otsu | HSV | GrabCut |
| --- | --- | --- | --- |
| ![original](images/original_image.png) | ![otsu](images/otsu_result.png) | ![hsv](images/hsv_result.png) | ![grabcut](images/grabcut_result.png) |

Full side-by-side comparison across multiple samples:
[`images/segmentation_comparison.png`](images/segmentation_comparison.png)

## Project Structure

```
Face-Mask-Segmentation-DIP/
│
├── README.md
├── requirements.txt
│
├── source_code/
│   └── face_mask_segmentation.py
│
├── dataset/
│   └── README.md
│
├── images/
│   ├── original_image.png
│   ├── ground_truth_mask.png
│   ├── otsu_result.png
│   ├── hsv_result.png
│   ├── grabcut_result.png
│   └── segmentation_comparison.png
│
├── results/
│   ├── metrics.txt
│   └── result_analysis.md
│
├── report/
│   └── Face_Mask_Segmentation_Project_Report.pdf
│
└── presentation/
    └── Face_Mask_Segmentation_Presentation.pptx
```

## Software & Libraries

- Python 3
- Google Colab
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- scikit-image

## Usage

```bash
pip install -r requirements.txt

python source_code/face_mask_segmentation.py --dataset dataset/
```

The dataset folder must contain `images/` and `masks/` sub-folders (see
[`dataset/README.md`](dataset/README.md)).

## Limitations

- Images vary in lighting, background, face position, and orientation.
- Traditional thresholding methods may not accurately separate the
  face mask from the background.
- HSV segmentation can be affected by changes in illumination and
  color.
- GrabCut may include additional foreground regions along with the
  face mask.
- Segmentation performance varies between different images.
- Classical Digital Image Processing techniques have limitations when
  dealing with complex real-world images.

## Future Scope

- Use deep-learning-based segmentation methods (e.g. U-Net, Mask R-CNN)
  for improved accuracy.
- Increase the size and diversity of the dataset.
- Apply advanced preprocessing and illumination correction.
- Use data augmentation to improve robustness.
- Develop a real-time face-mask segmentation application.

## Conclusion

This project implemented and compared three Digital Image Processing
techniques for face-mask segmentation: Otsu thresholding, HSV-based
segmentation, and GrabCut. The methods were evaluated using IoU, Dice
coefficient, and Pixel Accuracy. The project provided practical
experience in image preprocessing, image segmentation, morphological
processing, visualization, and quantitative evaluation using Python and
OpenCV.
