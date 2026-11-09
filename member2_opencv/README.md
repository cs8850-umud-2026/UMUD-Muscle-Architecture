# Member 2: OpenCV Baseline

## Overview

This folder contains a traditional computer vision baseline for the UMUD muscle ultrasound project. The goal is to detect muscle fascicles and aponeuroses using OpenCV-based methods and provide a baseline for comparison with deep learning approaches.

## Methods

The pipeline uses image preprocessing, contrast enhancement, filtering, edge detection, and line detection to identify muscle structures.

Two versions of the baseline are included:
- **v1:** Initial OpenCV implementation.
- **v2:** Improved detection pipeline with additional preprocessing and parameter tuning.

## Project Structure

- `umud_cv/` – Core OpenCV implementation
- `scripts/` – Experiment and evaluation scripts
- `configs/` – Configuration files
- `manifests/` – Dataset and sample manifests
- `results/` – Evaluation metrics and comparison results
- `tests/` – Testing scripts
- `versions/v1/` – Previous baseline version

## Results

The improved v2 pipeline generally performed better than v1 on the evaluated samples.

For the combined validation subsets:
- **Aponeurosis Dice:** 0.1648 → 0.2878
- **Fascicle Dice:** 0.0238 → 0.0957

These results are from local segmentation evaluations, not official Kaggle competition scores. Fascicle detection remains challenging, and further improvements are needed.

## Dependencies

Python dependencies are listed in `requirements.txt`.

## Notes

This baseline is intended as a reference for comparison with the team's deep learning methods and for further integration into the muscle architecture estimation pipeline.
