from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


TASK_DEFAULTS = ["fF150W", "fF356W", "fF444W"]


def load_multitask_dataframe(
    csv_path: str | Path,
    task_cols: Sequence[str] = TASK_DEFAULTS,
    three_class: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    读取 cutout_index.csv，并构造多任务标签。

    返回:
        df: 包含 npy_path, sample_id, label_* 等列
        class_names: 类别名称
    """
    df = pd.read_csv(csv_path).copy()

    required_cols = ["npy_path"] + list(task_cols)
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    for c in task_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["npy_path"] + list(task_cols)).copy()

    if three_class:
        valid_raw = [1, 2, 3]
        class_names = ["spheroid", "disk", "bulge+disk"]
    else:
        valid_raw = [1, 2, 3, 4]
        class_names = ["spheroid", "disk", "bulge+disk", "irregular"]

    # 所有任务头都必须有合法标签
    mask = np.ones(len(df), dtype=bool)
    for c in task_cols:
        mask &= df[c].isin(valid_raw)
    df = df[mask].copy()

    # 映射到 0-based
    for c in task_cols:
        df[f"label_{c}"] = df[c].astype(int) - 1

    df = df.reset_index(drop=True)

    print("\nLoaded multitask dataframe:")
    print("shape:", df.shape)
    print("task_cols:", list(task_cols))
    print("three_class:", three_class)
    print("class_names:", class_names)

    for c in task_cols:
        print(f"\n{c} label counts:")
        print(df[f"label_{c}"].value_counts().sort_index())

    return df, class_names


class GalaxyMultiTaskDataset(Dataset):
    """
    读取 cutout_index.csv 中对应的 npy cutout
    npy shape: (H, W, 4), 通道顺序 [F115W, F150W, F277W, F444W]
    """

    def __init__(
        self,
        df: pd.DataFrame,
        task_cols: Sequence[str] = TASK_DEFAULTS,
    ):
        self.df = df.reset_index(drop=True)
        self.task_cols = list(task_cols)

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _normalize_channel(x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        p1 = np.percentile(x, 1)
        p99 = np.percentile(x, 99.5)
        if p99 > p1:
            x = np.clip(x, p1, p99)
            x = (x - p1) / (p99 - p1 + 1e-8)
        else:
            x = np.zeros_like(x, dtype=np.float32)
        return x

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        arr = np.load(row["npy_path"]).astype(np.float32)  # (H, W, 4)

        if arr.ndim != 3:
            raise ValueError(f"Expected 3D npy array, got shape={arr.shape}")

        # 转成 (C,H,W)
        if arr.shape[0] <= 8 and arr.shape[1] > 8 and arr.shape[2] > 8:
            x = arr
        else:
            x = np.transpose(arr, (2, 0, 1))

        chans = [self._normalize_channel(x[c]) for c in range(x.shape[0])]
        x = np.stack(chans, axis=0)  # (4,H,W)

        y = np.array([int(row[f"label_{c}"]) for c in self.task_cols], dtype=np.int64)

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
            row["sample_id"] if "sample_id" in row else f"sample_{idx:06d}",
        )