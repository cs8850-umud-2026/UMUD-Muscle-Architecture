from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from aponeurosis_data import AponeurosisDataset
from unet import SmallUNet, segmentation_loss


def overlap_scores(logits, targets, valid):
    """Return per-image foreground Dice and IoU."""

    predicted = (torch.sigmoid(logits) >= 0.5).float() * valid
    actual = targets * valid

    dimensions = (1, 2, 3)

    intersection = (predicted * actual).sum(dim=dimensions)
    predicted_area = predicted.sum(dim=dimensions)
    actual_area = actual.sum(dim=dimensions)

    dice = (
        (2 * intersection + 1e-6)
        / (predicted_area + actual_area + 1e-6)
    )

    union = predicted_area + actual_area - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)

    return dice, iou


def main(workspace_root, steps):
    torch.manual_seed(42)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")

    dataset = AponeurosisDataset(
        workspace_root, split="train", size=512
    )

    # Select four reproducible training examples.
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(
        len(dataset), generator=generator
    )[:4].tolist()

    samples = [dataset[index] for index in indices]
    filenames = [sample["filename"] for sample in samples]

    # Cache only these four examples to avoid rereading TIFFs.
    images = torch.stack(
        [sample["image"] for sample in samples]
    ).to(device)

    targets = torch.stack(
        [sample["mask"] for sample in samples]
    ).to(device)

    valid = torch.stack(
        [sample["valid"] for sample in samples]
    ).to(device)

    if not (targets.flatten(1).sum(1) > 0).all():
        raise RuntimeError("A selected mask has no foreground.")

    model = SmallUNet(base_channels=16).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    print("Diagnostic training images:", filenames)
    print("Learning steps:", steps)
    print("These are training-subset scores, not validation scores.")

    history = []

    for step in range(1, steps + 1):
        model.train()

        # Learn from two of the four images each step.
        selected = torch.randperm(4)[:2].tolist()

        optimizer.zero_grad(set_to_none=True)

        logits = model(images[selected])
        loss = segmentation_loss(
            logits, targets[selected], valid[selected]
        )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")

        loss.backward()
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == steps:
            model.eval()

            with torch.no_grad():
                # Evaluate one image at a time to limit memory.
                evaluated = torch.cat(
                    [model(images[i:i + 1]) for i in range(4)]
                )

                checked_loss = segmentation_loss(
                    evaluated, targets, valid
                )
                dice, iou = overlap_scores(
                    evaluated, targets, valid
                )

            record = {
                "step": step,
                "subset_loss": checked_loss.item(),
                "subset_dice": dice.mean().item(),
                "subset_iou": iou.mean().item(),
            }
            history.append(record)

            print(
                f"Step {step:3d} | "
                f"Loss {record['subset_loss']:.4f} | "
                f"Dice {record['subset_dice']:.4f} | "
                f"IoU {record['subset_iou']:.4f}",
                flush=True,
            )

    # 'evaluated' contains the final diagnostic predictions.
    predictions = (
        (torch.sigmoid(evaluated) >= 0.5).float() * valid
    )

    output_dir = (
        Path(workspace_root).resolve()
        / "outputs"
        / "overfit_check"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 3, figsize=(12, 14))

    for i in range(4):
        axes[i, 0].imshow(
            images[i, 0].cpu().numpy(),
            cmap="gray", vmin=0, vmax=1
        )
        axes[i, 0].set_title(filenames[i])

        axes[i, 1].imshow(
            targets[i, 0].cpu().numpy(),
            cmap="gray", vmin=0, vmax=1
        )
        axes[i, 1].set_title("Ground-truth mask")

        axes[i, 2].imshow(
            predictions[i, 0].cpu().numpy(),
            cmap="gray", vmin=0, vmax=1
        )
        axes[i, 2].set_title(
            f"Prediction | Dice {dice[i].item():.3f}"
        )

        for axis in axes[i]:
            axis.axis("off")

    fig.suptitle("Four-image training diagnostic")
    fig.tight_layout()
    fig.savefig(
        output_dir / "predictions.png",
        dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    summary = {
        "purpose": "training_subset_overfit_diagnostic",
        "filenames": filenames,
        "seed": 42,
        "steps": steps,
        "batch_size": 2,
        "input_size": 512,
        "base_channels": 16,
        "learning_rate": 0.001,
        "threshold": 0.5,
        "torch_version": str(torch.__version__),
        "per_image_dice": dice.cpu().tolist(),
        "per_image_iou": iou.cpu().tolist(),
        "history": history,
    }

    (output_dir / "results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Diagnostic checkpoint only: not the final trained model.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": summary,
        },
        output_dir / "diagnostic_model.pth",
    )

    print("\nSaved diagnostic outputs to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path, required=True
    )
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")

    main(args.workspace_root, args.steps)