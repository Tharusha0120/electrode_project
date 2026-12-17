"""
Combine several images of the SAME spot taken under different lighting / exposure.

Two outputs:
  1. fused_display.png  - exposure fusion (Mertens): one evenly lit image to look at
  2. fused_evidence.png - defect evidence combined from all images:
       each image is background-corrected and divided by its own noise level,
       then the normalised images are averaged (noise drops, real defects stay).
     This image can be fed straight into pipeline.py.

Usage:
  python combine.py data/s2 --out results_combined
"""

import argparse
import glob
import os

import cv2
import numpy as np

BACKGROUND_WINDOW_PX = 80   # ~10 mm at 8.2 px/mm (scale with PX_PER_MM)
VALID_MIN, VALID_MAX = 10, 240   # ignore near-black and near-saturated pixels


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img


def align_to(ref, img):
    """Translation-only alignment with phase correlation."""
    (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float32), img.astype(np.float32))
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def background(gray):
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = BACKGROUND_WINDOW_PX // 4 | 1
    return cv2.resize(cv2.medianBlur(small, k), (gray.shape[1], gray.shape[0]),
                      interpolation=cv2.INTER_LINEAR).astype(np.float32)


def normalised_residual(gray):
    """(image - background) / noise sigma, plus a mask of usable pixels."""
    valid = ((gray > VALID_MIN) & (gray < VALID_MAX)).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((15, 15), np.uint8))
    res = gray.astype(np.float32) - background(gray)
    v = res[valid > 0]
    sigma = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else 1.0
    return res / max(sigma, 1e-3), valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="results_combined")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.folder, "*.png")))
    grays = [load_gray(f) for f in files]
    ref = grays[0]
    grays = [ref] + [align_to(ref, g) for g in grays[1:]]
    print(f"{len(grays)} images aligned")

    # 1) Exposure fusion for display
    bgr = [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) for g in grays]
    fused = cv2.createMergeMertens().process(bgr)
    fused = np.clip(fused * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(args.out, "fused_display.png"), fused)

    # 2) Combined defect evidence: average of normalised residuals
    total = np.zeros(ref.shape, np.float32)
    count = np.zeros(ref.shape, np.float32)
    for g in grays:
        z, valid = normalised_residual(g)
        total += z * valid
        count += valid
    mean_z = np.where(count > 0, total / np.maximum(count, 1), 0)
    # average of N independent unit-noise images has sigma 1/sqrt(N):
    # rescale back to unit noise so thresholds stay comparable
    z_combined = mean_z * np.sqrt(np.maximum(count, 1))
    evidence = np.clip(128 + 12 * z_combined, 0, 255).astype(np.uint8)
    evidence[count == 0] = 128
    cv2.imwrite(os.path.join(args.out, "fused_evidence.png"), evidence)
    cv2.imwrite(os.path.join(args.out, "coverage.png"),
                (255 * count / len(grays)).astype(np.uint8))
    print(f"pixels covered by >=1 image: {100 * (count > 0).mean():.0f}% | "
          f"median images per pixel: {np.median(count[count > 0]):.0f}")


if __name__ == "__main__":
    main()
