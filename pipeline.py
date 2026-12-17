"""
Electrode surface defect detection - first pipeline (development version).

Steps:
  1. Load image, convert to grayscale
  2. Region of interest (exclude sample edge and scale-bar overlay)
  3. Background estimation (large median filter) and subtraction
  4. Segmentation, four methods compared:
       a) global Otsu on the raw grayscale image
       b) global Otsu on the background-corrected image
       c) locally adaptive thresholding
       d) k-sigma threshold on the smoothed background-corrected image (main)
  5. Morphological clean-up + minimum-area filter
  6. Features per defect + rule-based class after Kux et al. 2026 (Table 3)
  7. Save step images, overlay and a CSV table

All sizes are given in millimetres and converted with PX_PER_MM,
so only that one number changes when new (zoomed-in) images arrive.

Usage:
  python pipeline.py path/to/image.png --out results
"""

import argparse
import csv
import os

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuration (change PX_PER_MM after calibrating with a ruler image)
# ---------------------------------------------------------------------------
PX_PER_MM = 8.2            # current development image: 20 mm = ~163 px

BACKGROUND_WINDOW_MM = 10  # median window for background estimation
ADAPTIVE_BLOCK_MM = 5      # neighbourhood size for adaptive threshold
ADAPTIVE_K_SIGMA = 3.0     # adaptive offset = K * noise sigma
K_SIGMA = 4.0              # k-sigma threshold on smoothed residual
SMOOTH_MM = 0.25           # Gaussian smoothing of residual before k-sigma
TEXTURE_WINDOW_MM = 2      # window for local standard deviation map
BORDER_MM = 1.5            # ignore a margin around the image border
CLOSE_MM = 0.4             # morphological closing (joins broken pieces)
MIN_AREA_MM2 = 0.5         # smaller blobs are treated as noise
LINE_ASPECT = 4.0          # aspect ratio above this = line-shaped defect

# Region of interest in pixels (image-specific; set per capture setup)
ROI_TOP_PX = 110                    # exclude sample edge band at the top
SCALEBAR_BOX = (0, 1140, 200, 1200)  # x0, y0, x1, y1 of burned-in scale bar


def mm_to_px(mm, odd=False):
    px = max(1, int(round(mm * PX_PER_MM)))
    if odd and px % 2 == 0:
        px += 1
    return px


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------
def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = img[..., :3]                      # drop alpha channel if present
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return gray


ROI_BOX = None   # optional (x0, y0, x1, y1): only analyse inside this box


def make_roi(shape):
    roi = np.full(shape, 255, np.uint8)
    if ROI_BOX is not None:
        x0, y0, x1, y1 = ROI_BOX
        box = np.zeros(shape, np.uint8)
        box[y0:y1, x0:x1] = 255
        roi = cv2.bitwise_and(roi, box)
    roi[:ROI_TOP_PX, :] = 0
    x0, y0, x1, y1 = SCALEBAR_BOX
    roi[y0:y1, x0:x1] = 0
    b = mm_to_px(BORDER_MM)
    roi[:b, :] = 0
    roi[-b:, :] = 0
    roi[:, :b] = 0
    roi[:, -b:] = 0
    return roi


def estimate_background(gray):
    """Large median filter, computed at quarter size for speed."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(3, mm_to_px(BACKGROUND_WINDOW_MM) // 4)
    k += (k % 2 == 0)
    bg_small = cv2.medianBlur(small, k)
    return cv2.resize(bg_small, (gray.shape[1], gray.shape[0]),
                      interpolation=cv2.INTER_LINEAR)


def robust_sigma(values):
    med = np.median(values)
    return 1.4826 * np.median(np.abs(values - med))


def segment_otsu_raw(gray, roi):
    """Global Otsu on the raw image: splits by brightness incl. lighting gradient."""
    t, _ = cv2.threshold(gray[roi > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray < t).astype(np.uint8) * 255
    return cv2.bitwise_and(dark, roi), t


def segment_otsu_bgsub(residual, roi, sigma):
    """Global Otsu on |residual| after background subtraction."""
    scaled = np.clip(np.abs(residual) / (8 * sigma) * 255, 0, 255).astype(np.uint8)
    t, mask = cv2.threshold(scaled[roi > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (scaled > t).astype(np.uint8) * 255
    return cv2.bitwise_and(mask, roi), t * 8 * sigma / 255


def segment_adaptive(gray, roi, sigma):
    """Local mean threshold: bright and dark deviations from the neighbourhood."""
    block = mm_to_px(ADAPTIVE_BLOCK_MM, odd=True)
    c = ADAPTIVE_K_SIGMA * sigma
    bright = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, block, -c)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, block, c)
    return cv2.bitwise_and(cv2.bitwise_or(bright, dark), roi)


def segment_ksigma(residual, roi):
    """Smooth the residual, then flag pixels more than K sigma from zero."""
    s = SMOOTH_MM * PX_PER_MM
    smooth = cv2.GaussianBlur(residual, (0, 0), s)
    sigma_s = robust_sigma(smooth[roi > 0])
    t = K_SIGMA * sigma_s
    mask = (np.abs(smooth) > t).astype(np.uint8) * 255
    return cv2.bitwise_and(mask, roi), t


def local_std(gray):
    """Local standard deviation as a texture measure."""
    k = mm_to_px(TEXTURE_WINDOW_MM, odd=True)
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (k, k))
    mean_sq = cv2.blur(g * g, (k, k))
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0))


def clean_mask(mask):
    k = mm_to_px(CLOSE_MM)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def classify_kux(contrast, length_mm, width_mm, area_mm2, aspect,
                 circularity, triangularity):
    """
    Rule-based classification following the defect catalog of
    Kux et al., Batteries & Supercaps 2026, 9:e70481, Table 3 (level 4).
    Bright = exposed current collector (Cu); dark = darker than the coating.
    Size ranges are taken from the paper; anything outside every class
    is reported as 'Unclassified'.
    """
    if contrast == "bright":
        # Stripe: long, linear, exposed Cu, length > 5 mm, width 0.07-1.5 mm
        if length_mm > 5 and aspect >= LINE_ASPECT and width_mm <= 1.5:
            return "Stripe"
        # Pinhole: small, round, long axis 0.14-0.6 mm, area 0.09-0.20 mm2
        if 0.14 <= length_mm <= 0.6 and area_mm2 <= 0.20 and circularity >= 0.6:
            return "Pinhole"
        # Bubble: triangular with tip, 0.5-6 mm, area 0.2-13 mm2
        if (0.5 <= length_mm <= 6 and 0.2 <= area_mm2 <= 13
                and triangularity >= 0.6 and aspect >= 1.3):
            return "Bubble"
    else:
        # Divot: small, round, dark, long axis 0.15-0.24 mm, area < 0.10 mm2
        if 0.15 <= length_mm <= 0.24 and area_mm2 < 0.10:
            return "Divot"
        # Agglomerate: dark, elliptical, 0.5-1.5 mm long, 0.25-0.8 mm wide
        if 0.5 <= length_mm <= 1.5 and 0.25 <= width_mm <= 0.8 and area_mm2 <= 0.9:
            return "Agglomerate"
        # Blister: very circular, dark ring, 0.9-5 mm diameter
        if 0.9 <= length_mm <= 5 and circularity >= 0.75:
            return "Blister"
    return "Unclassified"


def extract_defects(mask, residual):
    min_area_px = MIN_AREA_MM2 * PX_PER_MM ** 2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    defects = []
    for c in contours:
        area_px = cv2.contourArea(c)
        if area_px < min_area_px:
            continue
        (cx, cy), (w, h), _ = cv2.minAreaRect(c)
        long_ax, short_ax = max(w, h), max(min(w, h), 1)
        aspect = long_ax / short_ax
        region = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(region, [c], -1, 255, -1)
        mean_res = float(residual[region > 0].mean())
        contrast = "bright" if mean_res > 0 else "dark"
        perim = cv2.arcLength(c, True)
        circularity = 4 * np.pi * area_px / perim ** 2 if perim > 0 else 0
        tri_area, _ = cv2.minEnclosingTriangle(c.astype(np.float32))
        triangularity = area_px / tri_area if tri_area > 0 else 0
        label = classify_kux(contrast,
                             long_ax / PX_PER_MM, short_ax / PX_PER_MM,
                             area_px / PX_PER_MM ** 2, aspect,
                             circularity, triangularity)
        defects.append({
            "id": len(defects) + 1,
            "x_mm": round(cx / PX_PER_MM, 1),
            "y_mm": round(cy / PX_PER_MM, 1),
            "area_mm2": round(area_px / PX_PER_MM ** 2, 2),
            "length_mm": round(long_ax / PX_PER_MM, 2),
            "aspect_ratio": round(aspect, 1),
            "contrast": contrast,
            "mean_residual": round(mean_res, 1),
            "width_mm": round(short_ax / PX_PER_MM, 2),
            "circularity": round(circularity, 2),
            "triangularity": round(triangularity, 2),
            "label": label,
            "contour": c,
        })
    return defects


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def to_u8(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def titled(img, title):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 60), (255, 255, 255), -1)
    cv2.putText(img, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def draw_overlay(gray, defects):
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for d in defects:
        colour = CLASS_STYLE[d["label"]][0]
        cv2.drawContours(out, [d["contour"]], -1, colour, 2, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(d["contour"])
        cv2.putText(out, str(d["id"]), (x, max(y - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return out


YELLOW = (0, 255, 255)   # BGR
GRID_MM = 10             # tile size for the OK / defect map


def draw_yellow_outlines(gray, defects, boxes=False):
    """Defects outlined in yellow (contours) or as yellow bounding boxes."""
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for d in defects:
        if boxes:
            x, y, w, h = cv2.boundingRect(d["contour"])
            pad = 4
            cv2.rectangle(out, (x - pad, y - pad), (x + w + pad, y + h + pad),
                          YELLOW, 2, cv2.LINE_AA)
        else:
            cv2.drawContours(out, [d["contour"]], -1, YELLOW, 2, cv2.LINE_AA)
    verdict = f"DEFECTS FOUND: {len(defects)}" if defects else "DEFECT-FREE"
    colour = (0, 0, 255) if defects else (0, 160, 0)
    cv2.rectangle(out, (0, 0), (520, 56), (255, 255, 255), -1)
    cv2.putText(out, verdict, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                colour, 3, cv2.LINE_AA)
    return out


def draw_grid_map(gray, mask, roi):
    """Split the image into tiles: green = defect-free, red = contains a defect."""
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tint = out.copy()
    t = mm_to_px(GRID_MM)
    n_ok = n_bad = 0
    for y in range(0, gray.shape[0], t):
        for x in range(0, gray.shape[1], t):
            if roi[y:y + t, x:x + t].mean() < 128:     # mostly outside ROI
                continue
            bad = mask[y:y + t, x:x + t].any()
            colour = (0, 0, 255) if bad else (0, 180, 0)
            cv2.rectangle(tint, (x, y), (x + t - 1, y + t - 1), colour, -1)
            cv2.rectangle(out, (x, y), (x + t - 1, y + t - 1), colour, 1)
            n_bad += bad
            n_ok += not bad
    out = cv2.addWeighted(tint, 0.25, out, 0.75, 0)
    cv2.rectangle(out, (0, 0), (760, 56), (255, 255, 255), -1)
    cv2.putText(out, f"tiles {GRID_MM} mm: {n_ok} OK, {n_bad} defective",
                (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    return out


CLASS_STYLE = {   # label -> (BGR colour, legend text); classes after Kux et al. 2026
    "Agglomerate": ((255, 0, 255), "Agglomerate"),
    "Stripe": ((0, 255, 255), "Stripe"),
    "Bubble": ((0, 165, 255), "Bubble"),
    "Blister": ((255, 128, 0), "Blister"),
    "Pinhole": ((255, 255, 0), "Pinhole"),
    "Divot": ((0, 255, 0), "Divot"),
    "Unclassified": ((200, 200, 200), "Unclassified"),
}
LABEL_MIN_AREA_MM2 = 3.0   # only defects at least this big get a text label


def draw_labelled(gray, defects):
    """Colour per defect type, text labels on larger defects, legend with counts."""
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    font = cv2.FONT_HERSHEY_SIMPLEX
    placed = []

    def free(r):
        x0, y0, x1, y1 = r
        return all(x1 < a or x0 > c or y1 < b or y0 > d for a, b, c, d in placed)

    for d in defects:
        colour, _ = CLASS_STYLE[d["label"]]
        cv2.drawContours(out, [d["contour"]], -1, colour, 2, cv2.LINE_AA)

    for d in sorted(defects, key=lambda d: (d["label"] == "Unclassified", -d["area_mm2"])):
        if d["label"] == "Unclassified" and d["area_mm2"] < LABEL_MIN_AREA_MM2:
            continue
        colour, short = CLASS_STYLE[d["label"]]
        size = (f"{d['length_mm']:.1f} mm" if d["label"] == "Stripe"
                else f"{d['area_mm2']:.1f} mm2")
        text = f"#{d['id']} {short} {size}"
        (tw, th), _ = cv2.getTextSize(text, font, 0.6, 2)
        x, y, w, h = cv2.boundingRect(d["contour"])
        for tx, ty in [(x + w + 6, y + th), (x, y - 8), (x, y + h + th + 6),
                       (x - tw - 6, y + th)]:
            tx = int(np.clip(tx, 0, out.shape[1] - tw - 4))
            ty = int(np.clip(ty, th + 4, out.shape[0] - 4))
            rect = (tx - 3, ty - th - 4, tx + tw + 3, ty + 5)
            if free(rect):
                break
        else:
            continue
        placed.append(rect)
        cv2.rectangle(out, rect[:2], rect[2:], (30, 30, 30), -1)
        cv2.putText(out, text, (tx, ty), font, 0.6, colour, 2, cv2.LINE_AA)

    # Legend with counts
    counts = {k: sum(d["label"] == k for d in defects) for k in CLASS_STYLE}
    lines = [f"Detected defects: {len(defects)}"] + [
        f"{CLASS_STYLE[k][1]}: {counts[k]}" for k in CLASS_STYLE]
    lx, ly, lh = 1500, 20, 36
    cv2.rectangle(out, (lx - 14, ly - 6), (out.shape[1] - 10, ly + lh * len(lines) + 8),
                  (30, 30, 30), -1)
    for i, line in enumerate(lines):
        y = ly + lh * (i + 1) - 8
        if i == 0:
            cv2.putText(out, line, (lx, y), font, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            colour = CLASS_STYLE[list(CLASS_STYLE)[i - 1]][0]
            cv2.rectangle(out, (lx, y - 18), (lx + 22, y + 2), colour, -1)
            cv2.putText(out, line, (lx + 34, y), font, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="results")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="only analyse inside this pixel box (e.g. the coated area)")
    args = ap.parse_args()
    global ROI_BOX
    if args.roi:
        ROI_BOX = tuple(args.roi)
    os.makedirs(args.out, exist_ok=True)

    gray = load_gray(args.image)
    roi = make_roi(gray.shape)

    background = estimate_background(gray)
    residual = gray.astype(np.float32) - background.astype(np.float32)
    sigma = robust_sigma(residual[roi > 0])

    m_otsu_raw, t_raw = segment_otsu_raw(gray, roi)
    m_otsu_bg, t_bg = segment_otsu_bgsub(residual, roi, sigma)
    m_adapt = segment_adaptive(gray, roi, sigma)
    m_ksig, t_k = segment_ksigma(residual, roi)
    texture = local_std(gray)

    masks = {"otsu_raw": m_otsu_raw, "otsu_bgsub": m_otsu_bg,
             "adaptive": m_adapt, "k_sigma": m_ksig}
    print(f"noise sigma = {sigma:.2f} gray levels | Otsu raw t = {t_raw:.0f} | "
          f"Otsu bg-sub t = {t_bg:.1f} | k-sigma t = {t_k:.1f}")

    # Defects from the k-sigma result (main method for now)
    defects = extract_defects(clean_mask(m_ksig), residual)
    for name, m in masks.items():
        n = len(extract_defects(clean_mask(m), residual))
        print(f"{name:11s}: {n} regions after clean-up")

    # Save step montage
    row1 = np.hstack([titled(gray, "1 grayscale"),
                      titled(background, "2 background"),
                      titled(to_u8(np.clip(residual, -6 * sigma, 6 * sigma)), "3 residual")])
    row2 = np.hstack([titled(m_otsu_raw, "4a Otsu raw"),
                      titled(m_otsu_bg, "4b Otsu bg-sub"),
                      titled(m_adapt, "4c adaptive")])
    row3 = np.hstack([titled(m_ksig, "4d k-sigma (main)"),
                      titled(to_u8(texture), "local std (texture)"),
                      titled(draw_overlay(gray, defects), "5 detected defects")])
    montage = np.vstack([row1, row2, row3])
    montage = cv2.resize(montage, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(args.out, "steps.png"), montage)
    cv2.imwrite(os.path.join(args.out, "texture_local_std.png"), to_u8(texture))
    cv2.imwrite(os.path.join(args.out, "overlay.png"), draw_overlay(gray, defects))
    cv2.imwrite(os.path.join(args.out, "defects_yellow_outline.png"),
                draw_yellow_outlines(gray, defects))
    cv2.imwrite(os.path.join(args.out, "defects_yellow_boxes.png"),
                draw_yellow_outlines(gray, defects, boxes=True))
    cv2.imwrite(os.path.join(args.out, "defects_labelled.png"),
                draw_labelled(gray, defects))
    final_mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(final_mask, [d["contour"] for d in defects], -1, 255, -1)
    cv2.imwrite(os.path.join(args.out, "defect_mask.png"), final_mask)
    cv2.imwrite(os.path.join(args.out, "grid_map.png"),
                draw_grid_map(gray, final_mask, roi))

    with open(os.path.join(args.out, "defects.csv"), "w", newline="") as f:
        fields = [k for k in defects[0] if k != "contour"] if defects else ["id"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(defects)
    print(f"{len(defects)} defects written to {args.out}/defects.csv")


if __name__ == "__main__":
    main()