# Member 2 v2 — algorithm, evaluation and integration contract

## Scope and version

This is a classical image-to-structure baseline, implemented for the course handoff. It uses no pretrained network and no ground-truth mask at inference. The default configuration is `configs/selected.json`; source/config freeze evidence is `configs/V2_FROZEN.json`. The previous implementation is frozen under `versions/v1/`.

Schema v2 adds curved aponeurosis paths and viewport diagnostics. Existing fitted line arrays remain available for downstream compatibility. The pipeline is not an expert anatomical measurement system; candidate scores are not calibrated probabilities.

## Processing steps

1. Decode the original image using OpenCV unchanged mode, avoiding automatic EXIF orientation changes. Convert RGB/BGRA to grayscale. Non-uint8 images use 0.5–99.5 percentile normalization.
2. Estimate the ultrasound viewport from local texture variance, connected components and row/column support. Use a fixed configured ROI only if texture localization fails. No filenames, task labels or annotations influence this choice.
3. Crop and resize to a maximum working dimension of 768 pixels. Preserve actual independent x/y scale factors. Apply 5-pixel median filtering and CLAHE.
4. Propose aponeurosis lines from Canny edges of the enhanced and horizontally opened images. Refine proposals toward bright bands and deduplicate.
5. Score local ridge continuity and strength. Select a noncrossing pair using separation, support, angular agreement and a shallow-position preference. This can still confuse skin, neighboring fascia and target muscle.
6. Trace locally curved bright paths within narrow corridors around the selected lines using dynamic programming and smoothing. Reject a curve update that violates the safety separation; retain the original pair in that case.
7. Restrict fascicle detection to the band between the boundaries. Apply directional, zero-mean elongated ridge filters, choose a dominant response orientation, detect normal-direction local peaks, and extract/deduplicate Hough segments with support inside the band.
8. Restore all coordinates to original-image pixels. Render masks/overlays and compute optional reference straight-line geometry.

## Output contract

Each `predictions.jsonl` line corresponds to one manifest record. The unique key is `(dataset, filename)`; filenames alone are unsafe across the two training tasks.

| Field | Meaning |
|---|---|
| `schema_version` | 2 in the current pipeline |
| `algorithm_version` | `v2` for the delivered configuration |
| `sample_id` | Filename-safe output identifier, derived from dataset/name |
| `dataset`, `filename`, `split` | Manifest identity and data split |
| `original_shape` | `[height, width]` |
| `coordinate_system` | `original_image_pixels_xy_top_left` |
| `roi_original_xyxy` | `[left, top, right, bottom]`; right/bottom are exclusive |
| `roi_source` | `texture_component`, `fixed_roi_fallback`, or explicit `fixed_roi` |
| `working_shape` | `[height, width]` after crop/resize |
| `aponeuroses` | Zero or two fitted lines, each `[x1,y1,x2,y2]`; upper then lower |
| `aponeurosis_polylines` | Zero or two lists of `[x,y]` original-image vertices, upper then lower |
| `fascicles` | Detected observed segments `[x1,y1,x2,y2]`, not extrapolated full fascicles |
| `dominant_fascicle_angle_work_deg` | Filter-bank orientation in working pixels; not pennation angle |
| `status` | `ok_candidates`, `no_fascicle`, `no_aponeurosis_pair`, or `error` |
| `pair_selection_score` | Heuristic internal ranking; not confidence |
| `raster_line_width_original_px` | Requested aponeurosis drawing thickness after scaling |
| `fascicle_raster_width_original_px` | Requested fascicle drawing thickness after scaling |
| `pa_image_deg`, `fl_px`, `mt_px` | Reference image-angle and pixel lengths, or null |
| `fascicles_extrapolated_outside_width` | Count of extrapolated intersections leaving image width |
| `warnings` | Known interpretation caveats |

Origin is upper-left, x increases rightward, y downward. Do not rescale the exported coordinates a second time. Curves are used for raster masks and the fascicle band; fitted lines are retained for the existing reference geometry helper. An empty curve list with two lines means the line representation was retained.

`ok_candidates` does not imply correct anatomy. Missing measurements remain JSON null. No average-value imputation or physiological clipping is performed. Downstream code must explicitly choose any rejection or fallback policy.

## Reference geometry and calibration

The helper intersects each fascicle's infinite straight line with the two fitted aponeurosis lines. FL is the median resulting straight-line length. PA is the median acute angle to the lower fitted boundary. MT averages three deep-line-normal distances at 25%, 50% and 75% of the original image width. The calculation may extrapolate beyond the detected viewport.

**Curved paths are not yet used for local-normal physical measurements.** The exported curves allow Member 5 to implement a consistent curved-boundary measurement definition separately.

Optional calibration CSV columns:

```text
dataset,filename,verified,mm_per_pixel_x,mm_per_pixel_y,source
```

Only `verified=True`, a nonempty source, and positive finite spacings enable physical reference output. Coordinates are transformed before geometry, so anisotropic spacing affects angles as well as lengths. The physical fields appear in `physical_reference_geometry`, with PA/FL/MT also recorded in metrics where available. No automatic ruler recognition is claimed. Do not use the sample submission numbers as true calibration or target labels.

## Label and evaluation contract

`load_mask()` reads stored values through Pillow without converting palette indices to display colors. There are 474 palette TIFF masks whose foreground index is 0; OpenCV's expanded display colors reverse the interpretation if used naively. Labels are read after prediction.

The review CSV requires `dataset,filename,verified,foreground_value,alignment_mode,mask_to_image_affine,evidence`. Extra reviewer/scope fields document the limited inspection.

- `identity`: exact spatial dimensions required; size equality alone is not evidence of alignment.
- `resize`: nearest-neighbor resizing, permitted only under the explicitly reviewed full-field correspondence assumption.
- `affine`: JSON 2×3 matrix mapping mask coordinates to original image coordinates.
- Foreground is explicitly 0 or 255. Constant/empty targets require a separate negative-sample protocol and are not automatically scored.

The provided verified flags represent **limited Codex visual checks of approximate correspondence, not expert anatomical certification or exact registration**. Reviewed targets with three boundaries/multiple regions are retained in full. No favorable relabeling is applied to fit the model's two-boundary scope.

Dice/IoU use original-resolution raster masks. Tolerant precision/recall permit three original-image pixels, a resolution-dependent tolerance. Failure predictions with nonempty reviewed targets score zero rather than disappearing from the denominator. Unreviewed/unreadable labels are reported as excluded with explicit counts. Mean-by-hash summaries expose exact duplicate weighting, but do not establish subject independence.

## Comparison protocol

The training review set contains 12 aponeurosis and 12 fascicle records. Eleven train-only configurations were compared; two staged ablations separately assess viewport-only and viewport-plus-boundary changes. The final configuration was frozen before this round's validation/test inference.

Validation has 24 previously reviewed records plus 24 additional records selected without prediction scores, excluding historical reviewed hashes/groups. Additional labels were inspected after freeze. Historical validation had already informed the development hypothesis, so all validation results are a development comparison, not a pristine holdout or external generalization study.

`compare_versions.py` runs the frozen v1 pipeline on the same 72 reviewed train/validation records and compares with stored v2 outputs. It reports original/additional/combined validation separately. All figures are retained, including regressions. It also rerasterizes both versions at a common original-image width of three pixels. Historical v1 scored values reproduce with maximum absolute difference zero.

## Data, outputs and reproducibility

Official baseline records: train 3,083; validation 721; test 309. The test directory contains 251 TIFF and 58 PNG files. The official sample submission has only two illustrative rows. Use `manifests/test.csv` for full filename coverage.

Runs preserve configs, used manifests, source hashes, input hashes, environment versions, statuses, timings, and exclusions. Parallel workers use one OpenCV thread each; the parent consolidates images once, avoiding duplicate worker image copies. `wall_seconds` covers worker execution; `total_wall_seconds_including_merge` also covers aggregation up to summary construction.

Run `scripts/run_all.py` for a new full run, `scripts/compare_versions.py` for paired figures, and `scripts/validate_delivery.py` to verify the delivered source/config freeze, counts and coordinate bounds. Thirteen known-answer software tests pass. Synthetic results are software checks, not real-data evidence.

Old full prediction batches were removed after v2 coverage checks. The frozen v1 source/config/tests, aggregate summaries and 48 historical scored rows remain; the newly generated paired report supplies the necessary comparison evidence.

## References

- [Official competition data](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/data)
- [Organizer duplicate-data notice](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/discussion/740356)
- [OpenCV filtering API](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
- [OpenCV connected components / shape analysis](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)
- [OpenCV Hough tutorial](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)
- Member 1 commit: `9b295742eccd779e3b34dadfc1a56292a21cb9c1`; original files remain unchanged.

No changes were pushed to GitHub, no Kaggle submission was made, and no messages were sent to teammates as part of this iteration.
