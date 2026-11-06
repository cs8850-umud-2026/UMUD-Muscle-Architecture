# Aponeurosis segmentation

Related task: #6
Branch: member4/aponeurosis-unet

## Current progress

The inspection script:
- Reads Member 1's baseline manifest and training audit.
- Selects 1,048 aponeurosis pairs: 835 training and 213 validation.
- Checks that image and mask files exist.
- Selects one training pair with matching dimensions.
- Saves the ultrasound, original mask, and candidate foreground overlay.

Local check: all 1,048 pairs were found. The inspected example was
image_0428.tif. Its annotation appeared aligned on visual inspection.

Data inspection and baseline U-Net training are complete.
The baseline completed 20 epochs; epoch 18 achieved the best mean
validation Dice of 0.769175 and IoU of 0.640114.
Trained-model handoff and geometry integration remain pending.

## Inputs

Provide an external workspace folder containing:
- metadata/baseline_segmentation_manifest_v2.csv
- metadata/training_audit.csv
- The extracted Kaggle dataset, with apo_imgs_v1 and apo_masks_v1
  together inside its top-level folder.

Keep the original dataset folder structure.

## Run

Install requirements-inspection.txt into your Python environment.

From the repository root:

```powershell
python .\member4_aponeurosis\inspect_aponeurosis.py --workspace-root "PATH_TO_WORKSPACE"
```

Replace PATH_TO_WORKSPACE with the folder containing metadata and
the extracted dataset.

Output: WORKSPACE/outputs/first_pair_inspection.png

## Next steps and limitations

- Share the trained checkpoint with the integration owner.
- Independently reproduce validation using the shared trained checkpoint.
- Generate original-resolution predictions for geometry integration.
- Resolve provisional mask-resizing and annotation-alignment concerns
  with Member 1; see ALIGNMENT_NOTES.md.
- Continue documenting the limitations of the provisional shared split.
- Compare improvement experiments against the recorded baseline.

## Training data loader

Implemented in aponeurosis_data.py.

Preprocessing:
- Uses the shared provisional split: 835 training / 213 validation.
- Converts ultrasound images to grayscale.
- Maps the manifest's candidate foreground value to 1.
- Provisionally resizes mismatched masks to image dimensions.
- Preserves aspect ratio and pads to 512 × 512.
- Normalizes uint8 image intensity to 0–1.
- Returns a valid-region mask to exclude added padding from evaluation
  and loss calculations.
- Records original dimensions, resized dimensions, and padding.

The two-example batch check passed and transferred to CUDA.
Processed overlays were visually inspected. This does not validate
alignment for the entire dataset. Baseline training results are
documented in the Full baseline section below.

### Environment

Locally checked with Python 3.13 and PyTorch 2.11.0+cu128.

The current training and review scripts require CUDA.
The inference API supports CPU and CUDA. MPS support has not been
implemented or tested.

Install GPU-enabled PyTorch using:
```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Then install the recorded dependencies:
```powershell
python -m pip install -r member4_aponeurosis/requirements-training.txt
```

### Check a batch

From the repository root:
```powershell
python member4_aponeurosis/aponeurosis_data.py --workspace-root "PATH_TO_WORKSPACE"
```

Output: WORKSPACE/outputs/training_batch_check.png

## Four-image learning diagnostic

Run from the repository root:
```powershell
python member4_aponeurosis/overfit_check.py --workspace-root "PATH_TO_WORKSPACE" --steps 300
```

Configuration:
- Four training images, seed 42
- Small U-Net with 16 base channels
- 512 × 512 inputs; batch size 2
- Adam, learning rate 0.001
- BCE + soft Dice loss; added padding excluded
- Binary prediction threshold 0.5

After 300 updates:
- Mean training-subset Dice: 0.8699
- Mean training-subset IoU: 0.7706
- Training-subset loss: 0.1655

Predictions recover the main annotated boundaries, with some small
false-positive regions. This demonstrates learning on a tiny training
subset. It does not measure generalization or official UMUD performance.

Settings, filenames, scores, and predictions are stored in
results/overfit_check/. The diagnostic checkpoint remains outside Git.

## Full baseline: baseline_v1

Train from the repository root:
```powershell
python member4_aponeurosis/train_baseline.py --workspace-root "PATH_TO_WORKSPACE" --epochs 20 --run-name baseline_v1
```

Review the best checkpoint:
```powershell
python member4_aponeurosis/review_baseline.py --workspace-root "PATH_TO_WORKSPACE" --run-name baseline_v1
```

Configuration:
- Fresh SmallUNet, 16 base channels
- 835 training pairs and 213 validation pairs
- Shared provisional similarity-grouped split
- 512 × 512 inputs, batch size 2
- Adam, learning rate 0.001
- BCE + soft Dice loss
- No augmentation; prediction threshold 0.5
- Best checkpoint selected by mean validation Dice

Completed 20 epochs. Best checkpoint: epoch 18.
- Mean validation Dice: 0.769175
- Mean validation IoU: 0.640114
- Validation loss: 0.297585

Metrics are per-image foreground averages on the processed model grid,
excluding added padding. Validation was used for checkpoint selection;
these are not independent test results or an official UMUD Score.

Evidence is stored in results/baseline_v1/.
Model checkpoints remain outside Git and must be shared separately.

Visual review found missed boundaries, fragmented predictions, and
possible annotation-alignment issues in image_1044 and image_0925.
See ALIGNMENT_NOTES.md. All validation cases remain included, and
reported baseline scores are unchanged.

## Original-resolution inference

Load the model once, then predict multiple images:

```python
from member4_aponeurosis.predict_aponeurosis import (
    AponeurosisPredictor,
    read_image,
)

predictor = AponeurosisPredictor("PATH_TO/best_model.pth")
image = read_image("PATH_TO/ultrasound.tif")
probabilities, mask = predictor.predict(image)
```


Outputs:
- probabilities: float32 array, shape (original height, original width),
  with values between 0 and 1.
- mask: uint8 array of the same shape, with values 0 and 1.
- Foreground represents combined aponeurosis annotations.
- Coordinates use row=y, column=x, with origin at the top left.
- No anatomical boundary selection or pixel-to-mm conversion is performed.
- Input must be a uint8 grayscale or RGB image. RGB channel order is
  expected; OpenCV BGR inputs must be converted first.

Command-line usage from the repository root:

```powershell
python member4_aponeurosis/predict_aponeurosis.py --checkpoint "PATH_TO/best_model.pth" --image "PATH_TO/image.tif" --output-dir "PATH_TO/outputs"
```

The CLI saves probabilities as NPY, a viewable mask as PNG using 0/255,
an overlay, and metadata identifying the checkpoint and coordinates.

Verification:
- Original-resolution output checked on image_0000.
- Training/inference preprocessing matched exactly on image_0000,
  image_0428, image_0455, and image_1044.
- These checks verify implementation consistency, not geometry accuracy.

Baseline checkpoint: epoch 18.
SHA-256:
8eca70dfdcffc6a049db2f66985f0ac15e01c4bfa522554855125e37ab0b43bc

Checkpoint sharing location: to be agreed with the integration owner.
See ALIGNMENT_NOTES.md for unresolved annotation concerns.