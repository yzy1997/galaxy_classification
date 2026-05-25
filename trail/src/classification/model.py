from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torchvision.models as tvm


class MultiTaskFourBandNet(nn.Module):
    """
    四波段共享 backbone + 多个分类头
    """

    def __init__(
        self,
        num_classes: int,
        task_cols: Sequence[str],
        dropout: float = 0.2,
    ):
        super().__init__()
        self.task_cols = list(task_cols)

        self.backbone = tvm.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)

        feat_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.heads = nn.ModuleDict()
        for task in self.task_cols:
            self.heads[task] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feat_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )

    def forward(self, x):
        feat = self.backbone(x)
        out = {}
        for task in self.task_cols:
            out[task] = self.heads[task](feat)
        return out