from __future__ import annotations

import argparse
from pathlib import Path

import torch

from trail.src.classification.dataset import GalaxyMultiTaskDataset, load_multitask_dataframe
from trail.src.classification.model import MultiTaskFourBandNet
from trail.src.classification.train_utils import (
    compute_class_weights_per_head,
    make_loaders,
    make_splits_multitask,
    set_seed,
    train_multitask_model,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv-path",
        type=str,
        default="/home/yangz2/code/glaxy_classification/cutouts/cutout_index.csv",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="/home/yangz2/code/glaxy_classification/experiments_multitask",
    )
    parser.add_argument(
        "--task-cols",
        type=str,
        nargs="+",
        default=["fF150W", "fF356W", "fF444W"],
    )
    parser.add_argument(
        "--primary-task",
        type=str,
        default="fF150W",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--no-use-amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=True)

    parser.add_argument("--three-class", action="store_true", default=True)
    parser.add_argument("--four-class", dest="three_class", action="store_false")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    df, class_names = load_multitask_dataframe(
        csv_path=args.csv_path,
        task_cols=args.task_cols,
        three_class=args.three_class,
    )

    train_df, val_df, test_df = make_splits_multitask(
        df=df,
        task_cols=args.task_cols,
        primary_task=args.primary_task,
        seed=args.seed,
    )

    print("\nSplit sizes:")
    print("train:", len(train_df))
    print("val  :", len(val_df))
    print("test :", len(test_df))

    for task in args.task_cols:
        print(f"\nTrain label counts for {task}:")
        print(train_df[f"label_{task}"].value_counts().sort_index())
        print(f"Val label counts for {task}:")
        print(val_df[f"label_{task}"].value_counts().sort_index())
        print(f"Test label counts for {task}:")
        print(test_df[f"label_{task}"].value_counts().sort_index())

    train_ds = GalaxyMultiTaskDataset(train_df, task_cols=args.task_cols)
    val_ds = GalaxyMultiTaskDataset(val_df, task_cols=args.task_cols)
    test_ds = GalaxyMultiTaskDataset(test_df, task_cols=args.task_cols)

    num_classes = len(class_names)

    train_loader, val_loader, test_loader = make_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        train_df=train_df,
        primary_task=args.primary_task,
        num_classes=num_classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    class_weights_per_head = compute_class_weights_per_head(
        train_df=train_df,
        task_cols=args.task_cols,
        num_classes=num_classes,
    )

    model = MultiTaskFourBandNet(
        num_classes=num_classes,
        task_cols=args.task_cols,
    ).to(device)

    exp_name = (
        f"four_band_multitask"
        f"__tasks-{'-'.join(args.task_cols)}"
        f"__primary-{args.primary_task}"
        f"__threeclass-{args.three_class}"
        f"__seed-{args.seed}"
    )

    out_dir = Path(args.out_root) / exp_name

    metrics = train_multitask_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights_per_head=class_weights_per_head,
        class_names=class_names,
        task_cols=args.task_cols,
        device=device,
        out_dir=out_dir,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_amp=args.use_amp,
    )

    print("\nFinal metrics:")
    print(metrics)


if __name__ == "__main__":
    main()