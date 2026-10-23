# Fascicle Segmentation Using U-Net

## Overview
This module implements a PyTorch U-Net for fascicle segmentation in muscle ultrasound images as part of the UMUD Muscle Architecture project.

## Current Implementation
- U-Net architecture for binary fascicle segmentation
- BCE + Dice loss
- Adam optimizer
- Validation using Dice and IoU
- Prediction visualization and threshold evaluation
- Google Colab GPU support

## Current Results
- Best validation Dice: 0.3147 at threshold 0.50
- Validation-tuned Dice: 0.3168 at threshold 0.20
- Final validation IoU: 0.1913
- Training samples: 327
- Validation samples: 75

These are preliminary results from the current dimension-matched dataset subset.

## Known Limitations
Many candidate image-mask pairs have different dimensions. Their alignment needs to be verified before they can be included in training.

## Next Steps
1. Coordinate with Member 1 to verify image-mask alignment.
2. Expand the verified training dataset.
3. Experiment with class-weighted loss and augmentation.
4. Improve segmentation quality and evaluate on a held-out test set.

## Model Checkpoint
The trained model checkpoint is currently stored in Google Drive and is not included in this repository.
