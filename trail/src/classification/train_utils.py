from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.amp import autocast
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_splits_multitask(
    df: pd.DataFrame,
    task_cols: Sequence[str],
    primary_task: str = "fF150W",
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.1,
):
    stratify_col = f"label_{primary_task}"
    if stratify_col not in df.columns:
        raise ValueError(f"Missing stratify column: {stratify_col}")

    y = df[stratify_col].astype(int)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    y_train = train_df[stratify_col].astype(int)
    rel_val = val_size / (1.0 - test_size)

    train_df, val_df = train_test_split(
        train_df,
        test_size=rel_val,
        random_state=seed,
        stratify=y_train,
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def compute_class_weights_per_head(
    train_df: pd.DataFrame,
    task_cols: Sequence[str],
    num_classes: int,
) -> Dict[str, torch.Tensor]:
    out = {}
    for task in task_cols:
        labels = train_df[f"label_{task}"].astype(int).to_numpy()
        counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        weights = weights / weights.mean()
        out[task] = torch.tensor(weights, dtype=torch.float32)
    return out


def make_weighted_sampler(
    train_df: pd.DataFrame,
    primary_task: str,
    num_classes: int,
):
    labels = train_df[f"label_{primary_task}"].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1.0)
    sample_weights = [class_weights[y] for y in labels]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def make_loaders(
    train_ds,
    val_ds,
    test_ds,
    train_df: pd.DataFrame,
    primary_task: str,
    num_classes: int,
    batch_size: int = 64,
    num_workers: int = 4,
):
    sampler = make_weighted_sampler(train_df, primary_task=primary_task, num_classes=num_classes)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = torch.nn.functional.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


def _run_epoch_multitask(
    model,
    loader,
    criterions: Dict[str, torch.nn.Module],
    optimizer,
    device: torch.device,
    task_cols: Sequence[str],
    use_amp: bool,
    train: bool = True,
):
    model.train(train)

    running_total_loss = 0.0
    running_head_loss = {task: [] for task in task_cols}

    y_true = {task: [] for task in task_cols}
    y_pred = {task: [] for task in task_cols}

    iterator = tqdm(loader, leave=False)
    for x, y, _ in iterator:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)  # (B, T)

        if train:
            optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            with autocast(device_type="cuda", enabled=use_amp):
                logits_dict = model(x)
                losses = []
                for t_idx, task in enumerate(task_cols):
                    loss_t = criterions[task](logits_dict[task], y[:, t_idx])
                    losses.append(loss_t)
                    running_head_loss[task].append(loss_t.item())
                loss = torch.stack(losses).mean()
        else:
            logits_dict = model(x)
            losses = []
            for t_idx, task in enumerate(task_cols):
                loss_t = criterions[task](logits_dict[task], y[:, t_idx])
                losses.append(loss_t)
                running_head_loss[task].append(loss_t.item())
            loss = torch.stack(losses).mean()

        if train:
            loss.backward()
            optimizer.step()

        running_total_loss += loss.item() * x.size(0)

        for t_idx, task in enumerate(task_cols):
            pred = logits_dict[task].argmax(dim=1)
            y_true[task].extend(y[:, t_idx].detach().cpu().numpy().tolist())
            y_pred[task].extend(pred.detach().cpu().numpy().tolist())

    epoch_loss = running_total_loss / max(len(loader.dataset), 1)

    metrics = {"loss": epoch_loss}
    macro_f1_list = []

    for task in task_cols:
        acc = accuracy_score(y_true[task], y_pred[task])
        macro_f1 = f1_score(y_true[task], y_pred[task], average="macro", zero_division=0)

        metrics[f"{task}_loss"] = float(np.mean(running_head_loss[task]))
        metrics[f"{task}_acc"] = float(acc)
        metrics[f"{task}_macro_f1"] = float(macro_f1)
        metrics[f"{task}_y_true"] = y_true[task]
        metrics[f"{task}_y_pred"] = y_pred[task]

        macro_f1_list.append(macro_f1)

    metrics["avg_macro_f1"] = float(np.mean(macro_f1_list))
    return metrics


def train_multitask_model(
    model,
    train_loader,
    val_loader,
    test_loader,
    class_weights_per_head: Dict[str, torch.Tensor],
    class_names: List[str],
    task_cols: Sequence[str],
    device: torch.device,
    out_dir: Path,
    epochs: int = 30,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    early_stop_patience: int = 8,
    use_amp: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    criterions = {
        task: FocalLoss(alpha=class_weights_per_head[task].to(device), gamma=2.0)
        for task in task_cols
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history = []
    best_val_score = -math.inf
    best_state = None
    patience = 0

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        train_metrics = _run_epoch_multitask(
            model=model,
            loader=train_loader,
            criterions=criterions,
            optimizer=optimizer,
            device=device,
            task_cols=task_cols,
            use_amp=use_amp,
            train=True,
        )

        val_metrics = _run_epoch_multitask(
            model=model,
            loader=val_loader,
            criterions=criterions,
            optimizer=optimizer,
            device=device,
            task_cols=task_cols,
            use_amp=use_amp,
            train=False,
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_avg_macro_f1": train_metrics["avg_macro_f1"],
            "val_avg_macro_f1": val_metrics["avg_macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        }

        for task in task_cols:
            row[f"train_{task}_macro_f1"] = train_metrics[f"{task}_macro_f1"]
            row[f"val_{task}_macro_f1"] = val_metrics[f"{task}_macro_f1"]

        history.append(row)
        print(json.dumps(row, indent=2))

        if val_metrics["avg_macro_f1"] > best_val_score:
            best_val_score = val_metrics["avg_macro_f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, out_dir / "best_model.pt")
            patience = 0
        else:
            patience += 1
            if patience >= early_stop_patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("No best model was saved.")

    model.load_state_dict(best_state)

    dummy_criterions = {
        task: torch.nn.CrossEntropyLoss(weight=class_weights_per_head[task].to(device))
        for task in task_cols
    }

    test_metrics = _run_epoch_multitask(
        model=model,
        loader=test_loader,
        criterions=dummy_criterions,
        optimizer=None,
        device=device,
        task_cols=task_cols,
        use_amp=use_amp,
        train=False,
    )

    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "history.csv", index=False)
    save_history_plot(history_df, task_cols, out_dir / "history.png")

    labels = list(range(len(class_names)))
    all_reports = {}

    for task in task_cols:
        report = classification_report(
            test_metrics[f"{task}_y_true"],
            test_metrics[f"{task}_y_pred"],
            labels=labels,
            target_names=class_names,
            digits=4,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(
            test_metrics[f"{task}_y_true"],
            test_metrics[f"{task}_y_pred"],
            labels=labels,
        )
        save_confusion_matrix(cm, class_names, out_dir / f"confusion_matrix_{task}.png")
        all_reports[task] = report

    metrics = {
        "best_val_avg_macro_f1": float(best_val_score),
        "test_loss": float(test_metrics["loss"]),
        "test_avg_macro_f1": float(test_metrics["avg_macro_f1"]),
        "per_task": {
            task: {
                "macro_f1": float(test_metrics[f"{task}_macro_f1"]),
                "acc": float(test_metrics[f"{task}_acc"]),
                "classification_report": all_reports[task],
            }
            for task in task_cols
        },
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def save_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_history_plot(history_df: pd.DataFrame, task_cols: Sequence[str], save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="train")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_avg_macro_f1"], label="train_avg")
    axes[1].plot(history_df["epoch"], history_df["val_avg_macro_f1"], label="val_avg")

    for task in task_cols:
        axes[1].plot(history_df["epoch"], history_df[f"val_{task}_macro_f1"], linestyle="--", label=f"val_{task}")

    axes[1].set_title("Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)