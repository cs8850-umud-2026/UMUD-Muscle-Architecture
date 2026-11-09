from pathlib import Path
import argparse
import hashlib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from aponeurosis_data import AponeurosisDataset
from unet import SmallUNet
from overfit_check import overlap_scores


def main(workspace_root, run_name):
    workspace = Path(workspace_root).resolve()
    run_dir = workspace / "outputs" / run_name

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")

    checkpoint = torch.load(
        run_dir / "best_model.pth",
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]

    # Make sure the metadata hasn't changed since training.
    manifest_path = (
        workspace / "metadata"
        / "baseline_segmentation_manifest_v2.csv"
    )
    current_hash = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()

    if current_hash != config["manifest_sha256"]:
        raise RuntimeError(
            "The manifest has changed since this model was trained."
        )

    dataset = AponeurosisDataset(
        workspace,
        split="validation",
        size=config["input_size"],
    )

    model = SmallUNet(
        base_channels=config["base_channels"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    scores = pd.read_csv(
        run_dir / "best_validation_per_image.csv"
    ).sort_values(
        ["dice", "filename"]
    ).reset_index(drop=True)

    if len(scores) != len(dataset):
        raise RuntimeError("Validation file counts do not match.")

    # Two lowest, two near the median, and two highest Dice scores.
    n = len(scores)
    selections = [
        ("lowest", 0),
        ("lowest", 1),
        ("middle", n // 2 - 1),
        ("middle", n // 2),
        ("highest", n - 2),
        ("highest", n - 1),
    ]

    lookup = {
        filename: index
        for index, filename in enumerate(dataset.rows["filename"])
    }

    output_dir = run_dir / "prediction_review"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation Dice distribution:")
    print(scores["dice"].describe().to_string())

    review_records = []

    for category, position in selections:
        row = scores.iloc[position]
        sample = dataset[lookup[row["filename"]]]

        image = sample["image"].unsqueeze(0).to(device)
        target = sample["mask"].unsqueeze(0).to(device)
        valid = sample["valid"].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(image)
            dice, iou = overlap_scores(logits, target, valid)

            predicted = (
                (
                    torch.sigmoid(logits)
                    >= config["threshold"]
                ).float()
                * valid
            )

        image_array = image[0, 0].cpu().numpy()
        target_array = target[0, 0].cpu().numpy()
        predicted_array = predicted[0, 0].cpu().numpy()

        overlay = np.zeros(
            (*predicted_array.shape, 4), dtype=np.float32
        )
        overlay[predicted_array.astype(bool)] = [1, 0, 0, 0.65]

        fig, axes = plt.subplots(1, 5, figsize=(20, 4))

        axes[0].imshow(
            image_array, cmap="gray", vmin=0, vmax=1
        )
        axes[0].set_title("Processed ultrasound")

        axes[1].imshow(
            target_array, cmap="gray", vmin=0, vmax=1
        )
        axes[1].set_title("Ground truth")

        axes[2].imshow(
            predicted_array, cmap="gray", vmin=0, vmax=1
        )
        axes[2].set_title("Predicted mask")

        axes[3].imshow(
            image_array, cmap="gray", vmin=0, vmax=1
        )
        axes[3].imshow(overlay)
        axes[3].set_title("Prediction in red")

        ground_truth_overlay = np.zeros(
            (*target_array.shape, 4), dtype=np.float32
        )
        ground_truth_overlay[
            target_array.astype(bool)
        ] = [0, 1, 0, 0.65]

        axes[4].imshow(
            image_array, cmap="gray", vmin=0, vmax=1
        )
        axes[4].imshow(ground_truth_overlay)
        axes[4].set_title("Ground truth in green")

        for axis in axes:
            axis.axis("off")

        fig.suptitle(
            f"{category}: {row['filename']} | "
            f"Dice {dice.item():.4f} | IoU {iou.item():.4f}"
        )
        fig.tight_layout()

        filename = (
            f"{category}_{Path(row['filename']).stem}.png"
        )
        fig.savefig(
            output_dir / filename,
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)

        review_records.append({
            "category": category,
            "filename": row["filename"],
            "saved_dice": float(row["dice"]),
            "recomputed_dice": dice.item(),
            "recomputed_iou": iou.item(),
        })

        print(
            f"{category}: {row['filename']} | "
            f"Dice {dice.item():.4f}"
        )

    pd.DataFrame(review_records).to_csv(
        output_dir / "review_selection.csv",
        index=False,
    )

    print("\nReview pictures saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path, required=True
    )
    parser.add_argument("--run-name", default="baseline_v1")
    args = parser.parse_args()

    main(args.workspace_root, args.run_name)