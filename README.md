# UMUD Fascicle Segmentation

This project uses a PyTorch U-Net to segment muscle fascicles in ultrasound images for the UMUD Muscle Architecture project. It exports binary masks at the original image dimensions for downstream measurements.

## Dataset and training

The dataset audit resolved 2,756 fascicle image–mask pairs. Of those, 1,045 had matching dimensions and were included in the experiments. The remaining 1,711 pairs were excluded pending alignment verification.

| Split | Image–mask pairs |
|---|---:|
| Training | 806 |
| Validation | 239 |

The selected model uses uncropped grayscale images resized to 512 × 512 and nearest-neighbor resizing for training masks. It was trained with `0.5 × BCEWithLogitsLoss + soft Dice loss`. The selected checkpoint is from **epoch 25**.

## Validation results

Both checkpoints were evaluated on the same 239 original-size validation masks. Dice and IoU are averaged across images. Foreground precision and recall pool pixel counts across images. Each model's threshold was selected by mean Dice on this validation set.

| Model | Checkpoint epoch | Threshold | Mean Dice | Mean IoU | Foreground precision | Foreground recall |
|---|---:|---:|---:|---:|---:|---:|
| U-Net with BCE + Dice | 22 | 0.40 | 0.2830 | 0.1672 | 19.67% | 48.87% |
| **U-Net with 0.5 × BCE + Dice (selected)** | **25** | **0.45** | **0.2838** | **0.1679** | **19.77%** | **48.63%** |

The half-BCE checkpoint was selected for its slightly higher validation Dice (+0.0008). Foreground recall was 0.24 percentage points lower. These results are from the validation set used for model and threshold selection.

## Other experiments

- **Cropping.** At a common threshold of 0.30, cropping changed overall Dice from 0.2801 to 0.2806. On the 13 images where cropping removed at least 20% of the frame, Dice increased from 0.1943 to 0.2221.
- **Thinning.** For the original BCE + Dice model at threshold 0.40, one thinning pass reduced mean Dice from 0.2830 to 0.2405. Full skeletonization reduced it to 0.2084.
- **Mask resizing.** Max pooling increased foreground coverage but lowered round-trip Dice on all five inspected masks. The selected model uses nearest-neighbor resizing for training masks.

## Run in Google Colab

1. Open `UMUD_UNet_Complete.ipynb` and enable a GPU runtime.
2. Mount Google Drive. Set `DATA_ROOT` to the extracted dataset and `MANIFEST` to the team's split CSV.
3. Install `imagecodecs` alongside `tifffile` to read LZW-compressed TIFFs.
4. Run the data audit and review the image–mask alignment overlays.
5. Set `SIZE = 512`, use the uncropped `FascicleDataset`, and set `RUN_TRAINING = False` to load the selected checkpoint.
6. Point `EXISTING_CHECKPOINT` to the path below and set the export threshold to **0.45**.

## Checkpoint and mask export

Selected checkpoint, relative to the `unet_runs` directory:

`unet512_half_bce_20261108_220830/best_fascicle_unet.pt`

Load each image as grayscale, normalize intensities using the 1st and 99th percentiles, and resize to 512 × 512 with bilinear interpolation. Apply sigmoid to the model logits, resize the probability map back to the original image dimensions with bilinear interpolation, and threshold at **0.45**. Export the binary mask with **0** for background and **255** for fascicle foreground.

The masks can miss entire fascicle segments or include pixels alongside annotated lines. For the handoff, share the checkpoint, split manifest, validation metrics, and prediction overlays that show both strong and weak cases.
