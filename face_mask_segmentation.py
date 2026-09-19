"""
Face Mask Segmentation Using Digital Image Processing Techniques
==================================================================

Digital Image Processing Mini Project.

This script consolidates the Google Colab notebook
(DIPMINIPROJECTipynb) into a single, runnable Python source file.

It segments face-mask regions from face images using three classical
Digital Image Processing techniques:

    1. Otsu Thresholding
    2. HSV-based Segmentation
    3. GrabCut Segmentation

Each method's predicted mask is compared against a ground-truth mask
using three evaluation metrics: Intersection over Union (IoU), Dice
Coefficient, and Pixel Accuracy.

Workflow:
    Input Image -> Preprocessing -> Noise Removal -> Segmentation
    -> Morphological Processing -> Predicted Mask
    -> Ground Truth Comparison -> Evaluation

Dataset:
    Expects a folder with two sub-folders:
        images/  -> original face images (jpg/jpeg/png)
        masks/   -> corresponding ground-truth masks (png), each
                    sharing the same base filename as its image.

Usage:
    python face_mask_segmentation.py --dataset /path/to/dataset

    /path/to/dataset must contain "images/" and "masks/" sub-folders.
"""

import os
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt


IMG_SIZE = (256, 256)
KERNEL = np.ones((5, 5), np.uint8)


# ---------------------------------------------------------------------
# 1. Dataset loading and matching
# ---------------------------------------------------------------------

def load_dataset(dataset_root):
    """Locate images/masks folders and match image-mask pairs."""
    images_dir = os.path.join(dataset_root, "images")
    masks_dir = os.path.join(dataset_root, "masks")

    image_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    mask_files = sorted([
        f for f in os.listdir(masks_dir)
        if f.lower().endswith(".png")
    ])

    print("Number of images:", len(image_files))
    print("Number of masks:", len(mask_files))

    image_mask_pairs = []
    for image_file in image_files:
        base_name = os.path.splitext(image_file)[0]
        mask_file = base_name + ".png"
        mask_path = os.path.join(masks_dir, mask_file)
        if os.path.exists(mask_path):
            image_mask_pairs.append((image_file, mask_file))

    print("Matched image-mask pairs:", len(image_mask_pairs))

    return images_dir, masks_dir, image_mask_pairs


# ---------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------

def preprocess_image(image_path):
    """Resize to IMG_SIZE, convert BGR->RGB, apply Gaussian filtering."""
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMG_SIZE)

    filtered = cv2.GaussianBlur(image, (5, 5), 0)

    return image, filtered


def load_ground_truth(mask_path):
    """Read a ground-truth mask, resize it, and binarize at threshold 127."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, IMG_SIZE)

    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return binary_mask


# ---------------------------------------------------------------------
# 3. Segmentation methods
# ---------------------------------------------------------------------

def otsu_segmentation(filtered_rgb_image):
    """Classical Otsu thresholding on the grayscale image."""
    gray = cv2.cvtColor(filtered_rgb_image, cv2.COLOR_RGB2GRAY)

    _, mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)

    return mask


def canny_edges(gray_image, low=50, high=150):
    """Canny edge detection for boundary visualization."""
    return cv2.Canny(gray_image, low, high)


def hsv_segmentation(image_bgr):
    """HSV-based segmentation: Otsu-threshold the Saturation channel."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    _, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)

    return mask


def grabcut_segmentation(image_bgr):
    """GrabCut foreground/background segmentation, rectangle-initialized."""
    mask = np.zeros(image_bgr.shape[:2], np.uint8)

    h, w = image_bgr.shape[:2]
    margin_x = int(w * 0.05)
    margin_y = int(h * 0.05)

    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        image_bgr, mask, rect, bgd_model, fgd_model, 5,
        cv2.GC_INIT_WITH_RECT
    )

    result = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, KERNEL)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, KERNEL)

    return result


# ---------------------------------------------------------------------
# 4. Evaluation metrics
# ---------------------------------------------------------------------

def calculate_metrics(predicted, ground_truth):
    """Compute IoU, Dice coefficient and Pixel Accuracy for one pair."""
    predicted = predicted > 127
    ground_truth = ground_truth > 127

    intersection = np.logical_and(predicted, ground_truth).sum()
    union = np.logical_or(predicted, ground_truth).sum()

    predicted_pixels = predicted.sum()
    ground_truth_pixels = ground_truth.sum()
    total_pixels = ground_truth.size

    correct_pixels = (predicted == ground_truth).sum()

    iou = intersection / union if union != 0 else 0
    dice = (
        2 * intersection / (predicted_pixels + ground_truth_pixels)
        if (predicted_pixels + ground_truth_pixels) != 0 else 0
    )
    accuracy = correct_pixels / total_pixels

    return iou, dice, accuracy


def evaluate_method(segment_fn, images_dir, masks_dir, image_mask_pairs,
                     uses_bgr=True):
    """Run a segmentation function over the whole dataset and average metrics."""
    ious, dices, accuracies = [], [], []

    for image_file, mask_file in image_mask_pairs:
        image_path = os.path.join(images_dir, image_file)
        mask_path = os.path.join(masks_dir, mask_file)

        if uses_bgr:
            image = cv2.imread(image_path)
            image = cv2.resize(image, IMG_SIZE)
            predicted = segment_fn(image)
        else:
            _, filtered = preprocess_image(image_path)
            predicted = segment_fn(filtered)

        ground_truth = load_ground_truth(mask_path)

        iou, dice, accuracy = calculate_metrics(predicted, ground_truth)

        ious.append(iou)
        dices.append(dice)
        accuracies.append(accuracy)

    return {
        "iou": float(np.mean(ious)),
        "dice": float(np.mean(dices)),
        "accuracy": float(np.mean(accuracies)),
    }


# ---------------------------------------------------------------------
# 5. Visualization
# ---------------------------------------------------------------------

def visual_comparison(images_dir, masks_dir, image_mask_pairs, num_samples=5,
                       save_path=None):
    """Display Original / Ground Truth / Otsu / HSV / GrabCut side by side."""
    num_samples = min(num_samples, len(image_mask_pairs))

    fig = plt.figure(figsize=(20, 4 * num_samples))

    for i in range(num_samples):
        image_file, mask_file = image_mask_pairs[i]
        image_path = os.path.join(images_dir, image_file)
        mask_path = os.path.join(masks_dir, mask_file)

        image = cv2.imread(image_path)
        image = cv2.resize(image, IMG_SIZE)

        gt = cv2.imread(mask_path, 0)
        gt = cv2.resize(gt, IMG_SIZE)

        _, filtered = preprocess_image(image_path)
        otsu_mask = otsu_segmentation(filtered)
        hsv_mask = hsv_segmentation(image)
        grabcut_mask = grabcut_segmentation(image)

        titles = ["Original", "Ground Truth", "Otsu", "HSV", "GrabCut"]
        panels = [
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB), gt, otsu_mask,
            hsv_mask, grabcut_mask,
        ]

        for j, (title, panel) in enumerate(zip(titles, panels)):
            ax = fig.add_subplot(num_samples, 5, i * 5 + j + 1)
            cmap = "gray" if j > 0 else None
            ax.imshow(panel, cmap=cmap)
            ax.set_title(title)
            ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print("Saved comparison figure to:", save_path)
    else:
        plt.show()


# ---------------------------------------------------------------------
# 6. Main pipeline
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Face Mask Segmentation using Digital Image Processing"
    )
    parser.add_argument(
        "--dataset", required=True,
        help="Path to dataset root containing 'images/' and 'masks/' folders",
    )
    parser.add_argument(
        "--num_visual_samples", type=int, default=5,
        help="Number of samples to show in the visual comparison figure",
    )
    parser.add_argument(
        "--save_figure", default=None,
        help="If set, saves the visual comparison figure to this path "
             "instead of displaying it interactively",
    )
    args = parser.parse_args()

    images_dir, masks_dir, image_mask_pairs = load_dataset(args.dataset)

    if not image_mask_pairs:
        print("No matched image-mask pairs found. Check dataset path.")
        return

    print("\nEvaluating Otsu thresholding...")
    otsu_results = evaluate_method(
        otsu_segmentation, images_dir, masks_dir, image_mask_pairs,
        uses_bgr=False,
    )

    print("Evaluating HSV-based segmentation...")
    hsv_results = evaluate_method(
        hsv_segmentation, images_dir, masks_dir, image_mask_pairs,
        uses_bgr=True,
    )

    print("Evaluating GrabCut segmentation...")
    grabcut_results = evaluate_method(
        grabcut_segmentation, images_dir, masks_dir, image_mask_pairs,
        uses_bgr=True,
    )

    print("\n" + "=" * 60)
    print("          FINAL SEGMENTATION COMPARISON")
    print("=" * 60)
    print(f"{'Metric':<25}{'Otsu':<15}{'HSV':<15}{'GrabCut':<15}")
    print("-" * 70)
    print(
        f"{'IoU':<25}{otsu_results['iou']:<15.4f}"
        f"{hsv_results['iou']:<15.4f}{grabcut_results['iou']:<15.4f}"
    )
    print(
        f"{'Dice':<25}{otsu_results['dice']:<15.4f}"
        f"{hsv_results['dice']:<15.4f}{grabcut_results['dice']:<15.4f}"
    )
    print(
        f"{'Pixel Accuracy':<25}{otsu_results['accuracy']:<15.4f}"
        f"{hsv_results['accuracy']:<15.4f}{grabcut_results['accuracy']:<15.4f}"
    )
    print("=" * 60)

    visual_comparison(
        images_dir, masks_dir, image_mask_pairs,
        num_samples=args.num_visual_samples, save_path=args.save_figure,
    )


if __name__ == "__main__":
    main()
