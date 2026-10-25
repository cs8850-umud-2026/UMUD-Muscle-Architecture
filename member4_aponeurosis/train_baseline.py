from pathlib import Path
import argparse
import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aponeurosis_data import AponeurosisDataset
from unet import SmallUNet, segmentation_loss
from overfit_check import overlap_scores


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    records = []
    start = time.perf_counter()

    for batch_number, batch in enumerate(loader, start=1):
        images = batch["image"].to(device)
        targets = batch["mask"].to(device)
        valid = batch["valid"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = segmentation_loss(logits, targets, valid)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss for {batch['filename']}"
                )

            if training:
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            dice, iou = overlap_scores(
                logits.detach(), targets, valid
            )

        total_loss += loss.item() * images.shape[0]

        for filename, d, j in zip(
            batch["filename"],
            dice.cpu().tolist(),
            iou.cpu().tolist(),
        ):
            records.append({
                "filename": filename,
                "dice": d,
                "iou": j,
            })

        if batch_number % 50 == 0 or batch_number == len(loader):
            label = "Train" if training else "Validation"
            elapsed = time.perf_counter() - start

            print(
                f"  {label}: batch {batch_number}/{len(loader)}"
                f" | elapsed {elapsed:.0f}s",
                flush=True,
            )

    scores = pd.DataFrame(records)

    return {
        "loss": total_loss / len(records),
        "dice": float(scores["dice"].mean()),
        "iou": float(scores["iou"].mean()),
    }, scores


def main(args):
    torch.manual_seed(42)
    device = torch.device("cuda")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    workspace = args.workspace_root.resolve()

    train_data = AponeurosisDataset(workspace, "train", size=512)
    val_data = AponeurosisDataset(workspace, "validation", size=512)

    # Verify that the recorded groups/hashes do not cross splits.
    for column in ["candidate_group", "pixel_hash"]:
        if (
            train_data.rows[column].isna().any()
            or val_data.rows[column].isna().any()
        ):
            raise RuntimeError(f"Missing split-check values: {column}")

        overlap = (
            set(train_data.rows[column])
            & set(val_data.rows[column])
        )

        if overlap:
            raise RuntimeError(
                f"{column} overlaps between training and validation."
            )

    # Verify file availability before starting a long run.
    for dataset in [train_data, val_data]:
        for column in ["image_path", "mask_path"]:
            missing = [
                path for path in dataset.rows[column]
                if not (dataset.data_root / path).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing {column}: {missing[:3]}"
                )

    output_dir = workspace / "outputs" / args.run_name

    if output_dir.exists():
        raise RuntimeError(
            f"{output_dir} already exists. "
            "Choose a new --run-name to preserve previous results."
        )

    output_dir.mkdir(parents=True)

    generator = torch.Generator().manual_seed(42)

    train_loader = DataLoader(
        train_data,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    # Fresh weights: do not load the diagnostic checkpoint.
    model = SmallUNet(base_channels=16).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    manifest_path = (
        workspace / "metadata"
        / "baseline_segmentation_manifest_v2.csv"
    )

    config = {
        "run_name": args.run_name,
        "seed": 42,
        "input_size": 512,
        "base_channels": 16,
        "batch_size": 2,
        "learning_rate": 0.001,
        "maximum_epochs": args.epochs,
        "patience": 6,
        "threshold": 0.5,
        "augmentation": False,
        "train_pairs": len(train_data),
        "validation_pairs": len(val_data),
        "split_status": sorted(
            train_data.rows["split_status"].unique().tolist()
        ),
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "metric_space": "512x512 model grid, added padding excluded",
        "metric_average": "mean of per-image foreground scores",
        "alignment": "provisional nearest-neighbor mask resizing",
        "initialization": "fresh random weights",
    }

    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    # Preserve the exact image lists used for this experiment.
    columns = [
        "dataset", "filename", "image_path", "mask_path",
        "split", "candidate_group", "candidate_foreground_value",
    ]

    pd.concat(
        [train_data.rows[columns], val_data.rows[columns]],
        ignore_index=True,
    ).to_csv(output_dir / "split_used.csv", index=False)

    # Preserve the exact implementation alongside local run outputs.
    source_root = Path(__file__).resolve().parent
    for name in [
        "train_baseline.py", "unet.py",
        "aponeurosis_data.py", "overfit_check.py",
    ]:
        (output_dir / name).write_bytes(
            (source_root / name).read_bytes()
        )

    history = []
    best_dice = -1.0
    best_epoch = 0
    best_validation = None
    stale_epochs = 0

    print("GPU:", config["gpu"])
    print("Training pairs:", len(train_data))
    print("Validation pairs:", len(val_data))
    print("Split group/hash checks passed.")
    print("Outputs:", output_dir, flush=True)

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        print(f"\nEpoch {epoch}/{args.epochs}", flush=True)

        train_metrics, _ = run_epoch(
            model, train_loader, device, optimizer
        )

        val_metrics, val_scores = run_epoch(
            model, val_loader, device
        )

        improved = val_metrics["dice"] > best_dice

        if improved:
            best_dice = val_metrics["dice"]
            best_epoch = epoch
            best_validation = val_metrics.copy()
            stale_epochs = 0
        else:
            stale_epochs += 1

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice_online": train_metrics["dice"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "seconds": time.perf_counter() - start,
        }
        history.append(record)

        pd.DataFrame(history).to_csv(
            output_dir / "history.csv", index=False
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "validation": val_metrics,
            "best_epoch": best_epoch,
            "best_dice": best_dice,
            "best_validation": best_validation,
            "stale_epochs": stale_epochs,
            "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(),
            "loader_rng_state": generator.get_state(),
        }

        torch.save(checkpoint, output_dir / "last_model.pth")

        if improved:
            torch.save(checkpoint, output_dir / "best_model.pth")
            val_scores.to_csv(
                output_dir / "best_validation_per_image.csv",
                index=False,
            )
            print("  Saved new best model.", flush=True)

        summary = {
            "status": "in_progress",
            "last_completed_epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation": best_validation,
            "note": (
                "Validation used for model selection; "
                "not an independent test or official UMUD result."
            ),
        }

        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        print(
            f"  Train loss: {train_metrics['loss']:.4f}"
            f" | Val loss: {val_metrics['loss']:.4f}"
            f" | Val Dice: {val_metrics['dice']:.4f}"
            f" | Val IoU: {val_metrics['iou']:.4f}"
            f" | Time: {record['seconds']:.0f}s",
            flush=True,
        )

        if stale_epochs >= 6:
            print("Early stopping: no improvement for 6 epochs.")
            break

    summary["status"] = (
        "early_stopped" if stale_epochs >= 6
        else "completed_requested_epochs"
    )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    frame = pd.DataFrame(history)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(frame["epoch"], frame["train_loss"], label="Train")
    axes[0].plot(frame["epoch"], frame["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        frame["epoch"], frame["val_dice"], label="Validation Dice"
    )
    axes[1].plot(
        frame["epoch"], frame["val_iou"], label="Validation IoU"
    )
    axes[1].set_title("Validation overlap")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=150)
    plt.close(fig)

    print("\nBest epoch:", best_epoch)
    print("Best validation metrics:", best_validation)
    print("Run outputs saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root", type=Path, required=True
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--run-name", default="baseline_v1")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    main(args)