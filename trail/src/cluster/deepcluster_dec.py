from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import umap
except ImportError:
    umap = None


# =========================================================
# args
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv-path",
        type=str,
        default="/home/yangz2/code/glaxy_classification/cutouts/cutout_index.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/yangz2/code/glaxy_classification/deep_clustering_results",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--n-clusters", type=int, default=6)
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--cluster-epochs", type=int, default=50)
    parser.add_argument("--pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--cluster-lr", type=float, default=1e-4)
    parser.add_argument("--gamma-kl", type=float, default=0.5)
    parser.add_argument("--update-interval", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-montage-per-cluster", type=int, default=25)
    return parser.parse_args()


# =========================================================
# utils
# =========================================================
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def normalize_channel(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    p1 = np.percentile(x, 1)
    p99 = np.percentile(x, 99.5)
    if p99 > p1:
        x = np.clip(x, p1, p99)
        x = (x - p1) / (p99 - p1 + 1e-8)
    else:
        x = np.zeros_like(x, dtype=np.float32)
    return x


def make_rgb_preview(cube_chw: np.ndarray) -> np.ndarray:
    # cube_chw: (4,H,W)
    f115 = normalize_channel(cube_chw[0])
    f150 = normalize_channel(cube_chw[1])
    f277 = normalize_channel(cube_chw[2])
    f444 = normalize_channel(cube_chw[3])

    r = f444
    g = f277
    b = 0.5 * f150 + 0.5 * f115
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0, 1)


# =========================================================
# dataset
# =========================================================
class NpyCutoutDataset(Dataset):
    def __init__(self, csv_path: str | Path, max_samples: Optional[int] = None):
        self.df = pd.read_csv(csv_path).copy()
        if "npy_path" not in self.df.columns:
            raise ValueError("CSV must contain column 'npy_path'")
        if max_samples is not None:
            self.df = self.df.iloc[:max_samples].copy()
        self.df = self.df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        arr = np.load(row["npy_path"]).astype(np.float32)  # usually (H,W,4)

        if arr.ndim != 3:
            raise ValueError(f"Expected 3D npy, got shape={arr.shape}")

        if arr.shape[-1] == 4:
            x = np.transpose(arr, (2, 0, 1))  # -> (4,H,W)
        elif arr.shape[0] == 4:
            x = arr
        else:
            raise ValueError(f"Cannot infer channel axis from shape {arr.shape}")

        x = np.stack([normalize_channel(x[c]) for c in range(4)], axis=0)
        return torch.tensor(x, dtype=torch.float32), idx


# =========================================================
# model: Conv AutoEncoder + DEC
# =========================================================
class ConvEncoder(nn.Module):
    def __init__(self, in_chans: int = 4, latent_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=4, stride=2, padding=1),   # 64 -> 32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),         # 32 -> 16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),        # 16 -> 8
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(128 * 8 * 8, latent_dim)

    def forward(self, x):
        h = self.conv(x)
        h = h.flatten(1)
        z = self.fc(h)
        return z


class ConvDecoder(nn.Module):
    def __init__(self, out_chans: int = 4, latent_dim: int = 64):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 8 * 8)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 16 -> 32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, out_chans, kernel_size=4, stride=2, padding=1),  # 32 -> 64
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(z.size(0), 128, 8, 8)
        x_hat = self.deconv(h)
        return x_hat


class ConvAE(nn.Module):
    def __init__(self, in_chans: int = 4, latent_dim: int = 64):
        super().__init__()
        self.encoder = ConvEncoder(in_chans=in_chans, latent_dim=latent_dim)
        self.decoder = ConvDecoder(out_chans=in_chans, latent_dim=latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


class IDEC(nn.Module):
    def __init__(self, in_chans: int = 4, latent_dim: int = 64, n_clusters: int = 6, alpha: float = 1.0):
        super().__init__()
        self.ae = ConvAE(in_chans=in_chans, latent_dim=latent_dim)
        self.alpha = alpha
        self.n_clusters = n_clusters
        self.cluster_centers = nn.Parameter(torch.randn(n_clusters, latent_dim))

    def encode(self, x):
        return self.ae.encoder(x)

    def forward(self, x):
        x_hat, z = self.ae(x)
        q = self.soft_assign(z)
        return x_hat, z, q

    def soft_assign(self, z):
        # Student-t distribution
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q


def target_distribution(q: torch.Tensor) -> torch.Tensor:
    weight = q ** 2 / torch.sum(q, dim=0, keepdim=True)
    return (weight / torch.sum(weight, dim=1, keepdim=True)).detach()


# =========================================================
# feature extraction / evaluation
# =========================================================
@torch.no_grad()
def extract_embeddings(model: IDEC, loader: DataLoader, device: torch.device):
    model.eval()
    zs = []
    all_idx = []
    for x, idx in tqdm(loader, desc="Extract embeddings", leave=False):
        x = x.to(device, non_blocking=True)
        z = model.encode(x)
        zs.append(z.cpu().numpy())
        all_idx.extend(idx.numpy().tolist())
    zs = np.concatenate(zs, axis=0)

    # 按原始顺序还原
    order = np.argsort(np.array(all_idx))
    zs = zs[order]
    return zs


@torch.no_grad()
def predict_clusters(model: IDEC, loader: DataLoader, device: torch.device):
    model.eval()
    qs = []
    all_idx = []
    for x, idx in tqdm(loader, desc="Predict clusters", leave=False):
        x = x.to(device, non_blocking=True)
        _, _, q = model(x)
        qs.append(q.cpu().numpy())
        all_idx.extend(idx.numpy().tolist())
    qs = np.concatenate(qs, axis=0)
    labels = qs.argmax(axis=1)

    order = np.argsort(np.array(all_idx))
    qs = qs[order]
    labels = labels[order]
    return qs, labels


def save_umap(embeddings: np.ndarray, labels: np.ndarray, save_path: Path):
    if umap is None:
        return
    reducer = umap.UMAP(n_neighbors=20, min_dist=0.1, random_state=42)
    emb2d = reducer.fit_transform(embeddings)

    plt.figure(figsize=(8, 6))
    uniq = np.unique(labels)
    for lab in uniq:
        m = labels == lab
        plt.scatter(emb2d[m, 0], emb2d[m, 1], s=10, alpha=0.75, label=f"cluster {lab}")
    plt.legend(fontsize=8, markerscale=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_cluster_montage(df: pd.DataFrame, cluster_id: int, out_path: Path, n_show: int = 25):
    sub = df[df["cluster"] == cluster_id].copy()
    if len(sub) == 0:
        return
    sub = sub.sample(min(n_show, len(sub)), random_state=42)

    n = len(sub)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for ax, (_, row) in zip(axes, sub.iterrows()):
        arr = np.load(row["npy_path"]).astype(np.float32)
        if arr.shape[-1] == 4:
            x = np.transpose(arr, (2, 0, 1))
        else:
            x = arr
        rgb = make_rgb_preview(x)
        ax.imshow(rgb, origin="lower")
        ax.set_title(str(row["sample_id"]) if "sample_id" in row else "sample", fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# train
# =========================================================
def pretrain_autoencoder(model: IDEC, loader: DataLoader, device: torch.device, epochs: int, lr: float):
    opt = torch.optim.Adam(model.ae.parameters(), lr=lr)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(loader, desc=f"AE pretrain {epoch}/{epochs}", leave=False)
        for x, _ in pbar:
            x = x.to(device, non_blocking=True)
            x_hat, _ = model.ae(x)
            loss = F.mse_loss(x_hat, x)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            losses.append(loss.item())
            pbar.set_postfix(loss=f"{np.mean(losses):.4f}")

        epoch_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "ae_loss": epoch_loss})
        print(f"[Pretrain] epoch={epoch} ae_loss={epoch_loss:.6f}")

    return history


def train_idec(
    model: IDEC,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    gamma_kl: float,
    update_interval: int,
):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    p_target = None

    for epoch in range(1, epochs + 1):
        if (epoch - 1) % update_interval == 0:
            # 重新计算全数据 q 和 p
            qs, _ = predict_clusters(model, loader, device)
            q_tensor = torch.tensor(qs, dtype=torch.float32, device=device)
            p_target = target_distribution(q_tensor).cpu().numpy()

        model.train()
        losses_total = []
        losses_rec = []
        losses_kl = []

        pbar = tqdm(loader, desc=f"IDEC {epoch}/{epochs}", leave=False)
        for x, idx in pbar:
            x = x.to(device, non_blocking=True)
            idx_np = idx.numpy()

            x_hat, z, q = model(x)
            p_batch = torch.tensor(p_target[idx_np], dtype=torch.float32, device=device)

            rec_loss = F.mse_loss(x_hat, x)
            kl_loss = F.kl_div(torch.log(q + 1e-8), p_batch, reduction="batchmean")
            loss = rec_loss + gamma_kl * kl_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            losses_total.append(loss.item())
            losses_rec.append(rec_loss.item())
            losses_kl.append(kl_loss.item())

            pbar.set_postfix(
                loss=f"{np.mean(losses_total):.4f}",
                rec=f"{np.mean(losses_rec):.4f}",
                kl=f"{np.mean(losses_kl):.4f}",
            )

        row = {
            "epoch": epoch,
            "total_loss": float(np.mean(losses_total)),
            "recon_loss": float(np.mean(losses_rec)),
            "kl_loss": float(np.mean(losses_kl)),
        }
        history.append(row)
        print(json.dumps(row, indent=2))

    return history


# =========================================================
# main
# =========================================================
def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    print("Using device:", device)

    ds = NpyCutoutDataset(args.csv_path, max_samples=args.max_samples)
    df = ds.df.copy()
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    loader_eval = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = IDEC(
        in_chans=4,
        latent_dim=args.latent_dim,
        n_clusters=args.n_clusters,
    ).to(device)

    # 1) AE pretrain
    pre_hist = pretrain_autoencoder(
        model=model,
        loader=loader,
        device=device,
        epochs=args.pretrain_epochs,
        lr=args.pretrain_lr,
    )

    # 2) 提取 latent -> KMeans 初始化中心
    z = extract_embeddings(model, loader_eval, device)
    z_scaled = StandardScaler().fit_transform(z)

    kmeans = KMeans(n_clusters=args.n_clusters, random_state=args.seed, n_init=20)
    cluster_init = kmeans.fit_predict(z_scaled)
    model.cluster_centers.data = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)

    # 3) IDEC refinement
    cluster_hist = train_idec(
        model=model,
        loader=loader_eval,
        device=device,
        epochs=args.cluster_epochs,
        lr=args.cluster_lr,
        gamma_kl=args.gamma_kl,
        update_interval=args.update_interval,
    )

    # 4) final embeddings / clusters
    z_final = extract_embeddings(model, loader_eval, device)
    z_final_scaled = StandardScaler().fit_transform(z_final)
    q_final, labels_final = predict_clusters(model, loader_eval, device)

    # 5) 保存结果
    np.save(out_dir / "embeddings_pretrain.npy", z)
    np.save(out_dir / "embeddings_final.npy", z_final)
    np.save(out_dir / "cluster_probabilities.npy", q_final)

    df["cluster"] = labels_final
    df.to_csv(out_dir / "cluster_assignments.csv", index=False)

    pd.DataFrame(pre_hist).to_csv(out_dir / "pretrain_history.csv", index=False)
    pd.DataFrame(cluster_hist).to_csv(out_dir / "cluster_history.csv", index=False)

    # silhouette 仅作参考
    metrics = {}
    try:
        metrics["silhouette"] = float(silhouette_score(z_final_scaled, labels_final))
    except Exception:
        metrics["silhouette"] = None

    pd.Series(df["cluster"].value_counts().sort_index()).to_csv(out_dir / "cluster_counts.csv")

    # 如果有 catalog 标签，做事后对照
    for col in ["fF150W", "fF200W", "fF356W", "fF444W"]:
        if col in df.columns:
            pd.crosstab(df["cluster"], df[col], normalize="index").to_csv(
                out_dir / f"cluster_vs_{col}.csv"
            )

    # UMAP
    if umap is not None:
        save_umap(z_final_scaled, labels_final, out_dir / "umap_clusters.png")

    # montage
    montage_dir = out_dir / "montages"
    ensure_dir(montage_dir)
    for cid in sorted(df["cluster"].unique().tolist()):
        save_cluster_montage(
            df=df,
            cluster_id=cid,
            out_path=montage_dir / f"cluster_{cid}.png",
            n_show=args.save_montage_per_cluster,
        )

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # loss 曲线
    if len(pre_hist) > 0 or len(cluster_hist) > 0:
        plt.figure(figsize=(10, 4))
        if len(pre_hist) > 0:
            ph = pd.DataFrame(pre_hist)
            plt.plot(ph["epoch"], ph["ae_loss"], label="pretrain_ae_loss")
        if len(cluster_hist) > 0:
            ch = pd.DataFrame(cluster_hist)
            plt.plot(ch["epoch"] + (pre_hist[-1]["epoch"] if len(pre_hist) else 0), ch["total_loss"], label="idec_total_loss")
            plt.plot(ch["epoch"] + (pre_hist[-1]["epoch"] if len(pre_hist) else 0), ch["recon_loss"], label="idec_recon_loss")
            plt.plot(ch["epoch"] + (pre_hist[-1]["epoch"] if len(pre_hist) else 0), ch["kl_loss"], label="idec_kl_loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "training_curve.png", dpi=180, bbox_inches="tight")
        plt.close()

    torch.save(model.state_dict(), out_dir / "idec_model.pt")

    print("\nDone.")
    print("Saved to:", out_dir)
    print("Cluster counts:")
    print(df["cluster"].value_counts().sort_index())


if __name__ == "__main__":
    main()