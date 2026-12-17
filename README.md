# Electrode Surface Defect Detection

Image Processing group project · FH Münster · MSc Photonics · WS 2026/27

Detection and classification of surface defects on coated battery electrodes
(graphite anode on copper foil) using **classical image processing** in Python.

**Research question:** How reliably can visible surface defects on coated battery
electrodes be detected with classical image processing, and how do illumination,
background correction and threshold method affect the result?



## Folder structure

```
electrode_project/
├── clear images/      higher-resolution region images of the sample
├── data/              overview images (different lighting setups)
├── results/           pipeline output for a single overview image
├── results_combined/  fused image of all lighting setups + its results
├── combine.py         fuses several lighting images of the same spot
└── pipeline.py        detection, measurement and classification
```

## Setup

Python 3.9 or newer:

```
pip install opencv-python numpy
```

## How to run

Detect defects in one image:

```
python pipeline.py data/sample_2_1.png --out results
```

Combine several lighting images of the same spot, then detect on the result:

```
python combine.py data/s2 --out results_combined
python pipeline.py results_combined/fused_evidence.png --out results_combined/pipe --roi 110 140 1860 1090
```

Region images (paths with spaces need quotes):

```
python pipeline.py "clear images/r1.png" --out results_regions/r1 --px-per-mm 14 --min-area 0.2
```

Options:

- `--roi x0 y0 x1 y1` analyse only this pixel box (the coated area)
- `--px-per-mm` calibration value from a ruler photo
- `--min-area` smallest defect kept, in mm²

Close `defects.csv` in Excel before re-running, otherwise Windows blocks the file.

## Method

1. Grayscale conversion and region of interest
2. Background estimation (large median filter) and subtraction
3. Segmentation, four methods compared: global Otsu, Otsu after background
   subtraction, adaptive threshold, k-sigma threshold (our main method)
4. Morphological clean-up and minimum-area filter (mm²)
5. Features per defect: area, length, width, aspect ratio, contrast sign,
   circularity, triangularity
6. Rule-based classification after Kux et al. (2026), Table 3: Agglomerate,
   Stripe, Bubble, Blister, Pinhole, Divot, plus Fold/deformation for
   handling damage
7. Optional multi-illumination fusion of several lighting setups

Imaging: The Imaging Source camera (IC Capture 4.0) on a copy stand, white LED
bars for bright-field (angled from above) and dark-field (grazing light).

## Outputs

| File | Content |
| --- | --- |
| `steps.png` | All processing steps and the four threshold methods side by side |
| `defects_labelled.png` | Defects coloured by class, with labels and a legend |
| `defects_yellow_outline.png` | Defect contours |
| `defects_yellow_boxes.png` | Defect bounding boxes |
| `grid_map.png` | 10 mm tiles: green = defect-free, red = defective |
| `defect_mask.png` | Binary defect mask (for Dice/IoU) |
| `defects.csv` | One row per defect: position, size, features, class |

## Key findings so far

- Global Otsu fails on uneven lighting; Otsu after background subtraction is noisy.
- Adaptive and k-sigma thresholding give clean results; k-sigma is the cleanest.
- Grazing (dark-field) light reveals scratches and bumps that bright-field misses.
- Fusing several lighting setups shows far more surface features than one image.
- Small defects (pinholes, divots, 0.1–0.25 mm) are near the resolution limit.

## Status

Work in progress: calibration, ground-truth evaluation (microscope reference)
and the live demo script are being finalised.

## Reference

Kux et al., "Toward a Standardized Classification of Surface Defects in the
Coating and Drying of Battery Electrodes", *Batteries & Supercaps* 2026,
9:e70481, doi:10.1002/batt.70481
