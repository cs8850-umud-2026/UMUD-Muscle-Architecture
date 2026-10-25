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

This is data inspection only. No model has been trained.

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

- Verify both candidate foreground conventions visually.
- Investigate image/mask dimension mismatches before training.
- Continue using the provisional shared split, documenting its limitations.
- Build and evaluate a baseline U-Net.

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
alignment for the entire dataset. No model has been trained.

### Environment

Locally checked with Python 3.13 and PyTorch 2.11.0+cu128.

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