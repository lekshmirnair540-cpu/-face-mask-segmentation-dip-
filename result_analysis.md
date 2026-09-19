# Result Analysis

## Summary Table

| Metric          | Otsu   | HSV    | GrabCut |
| ---------------- | ------ | ------ | ------- |
| IoU              | 0.0396 | 0.0107 | 0.0747  |
| Dice Coefficient | 0.0704 | 0.0182 | 0.1251  |
| Pixel Accuracy   | 0.4645 | 0.7277 | 0.7643  |

## Observations

- **GrabCut** produced the best results across all three metrics
  (IoU 0.0747, Dice 0.1251, Pixel Accuracy 0.7643), because it uses
  iterative foreground/background modeling rather than a single global
  threshold, which better isolates the mask region from a varied
  background.
- **Otsu thresholding** performed the weakest on Pixel Accuracy
  (0.4645) since a single global grayscale threshold is easily thrown
  off by background clutter, lighting, and skin-tone contrast — it
  frequently segments large background regions along with (or instead
  of) the mask.
- **HSV-based segmentation** achieved a much higher Pixel Accuracy
  (0.7277) than Otsu but the lowest IoU/Dice (0.0107 / 0.0182) of the
  three methods. This suggests HSV tends to predict a mask region that
  is small or poorly localized relative to the ground truth — accurate
  on background pixels (which dominate the image) but with weak overlap
  on the actual mask region.
- All three methods report **low absolute IoU/Dice values**, showing
  the inherent difficulty of classical, non-learning-based segmentation
  on real-world images with varied lighting, pose, and background.
- Despite low overlap scores, the qualitative comparisons (see
  `images/segmentation_comparison.png`) show that GrabCut generally
  produces the most visually coherent, blob-like mask region, while
  Otsu and HSV masks are frequently fragmented or bleed into the
  background/hair/clothing.

## Interpretation

The gap between Pixel Accuracy (relatively high for HSV/GrabCut) and
IoU/Dice (low for all methods) is expected: the mask region is a small
part of a 256×256 image, so a method that predicts "mostly background"
can still score well on pixel accuracy while performing poorly on
overlap-based metrics like IoU and Dice. IoU and Dice are therefore the
more informative metrics for judging true segmentation quality here.

## Takeaway

Among the three classical techniques tested, **GrabCut is the most
reliable general-purpose method** for this dataset, though its overlap
scores are still far from ideal. This motivates the future-scope
direction of moving to deep-learning-based segmentation (e.g. U-Net,
Mask R-CNN) for substantially higher accuracy.
