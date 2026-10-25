# Exploratory aponeurosis alignment inspection

## Procedure

Generated 41 training examples across 11 combinations of image shape,
mask shape, and candidate foreground value, using random seed 42.
A subset of the generated overlays was visually reviewed.

## Observations

- Reviewed masks use either 0 or 255 as annotation foreground.
- Foreground-0 examples reviewed:
  image_0000, image_0103, image_0164, image_0207,
  image_0331, image_0370.
- Resizing mismatched masks to image dimensions with nearest-neighbor
  interpolation produced broadly plausible overlays in reviewed examples.
- Some masks contain three boundaries or partial additional boundaries.
- Annotation thickness and shape vary.

## Proposed baseline preprocessing

- Convert the manifest's candidate foreground value to 1, background to 0.
- Preserve all annotated boundaries.
- For mismatched dimensions, provisionally resize the mask to the original
  image dimensions using nearest-neighbor interpolation.
- Keep original files unchanged.
- Coordinate this proposal with the data and geometry owners.

## Limitations

This is an exploratory visual check, not confirmation of pixel-perfect
alignment across all 1,048 pairs. Original annotation transformations
have not been independently verified. No model results are reported.