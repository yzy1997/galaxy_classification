from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

try:
    import umap
except ImportError:
    umap = None

try:
    import hdbscan
except ImportError:
    hdbscan = None


BAND_NAMES = ["F115W", "F150W", "F277W", "F444W"]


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
        default="/home/yangz2/code/glaxy_classification/clustering_results",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--kmeans-k", type=int, default=6)
    parser.add_argument("--pca-dim", type=int, default=50)
    parser.add_argument("--downsample-size", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--use-hdbscan", action="store_true")
    parser.add_argument("--umap-neighbors", type=int, default=20)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    return parser.parse_args()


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


def block_downsample(img: np.ndarray, out_size: int = 8) -> np.ndarray:
    """
    简单平均池化到 out_size x out_size
    输入假定是 2D 方图
    """
    h, w = img.shape
    if h != w:
        m = min(h, w)
        img = img[:m, :m]
        h = w = m

    usable = (h // out_size) * out_size
    if usable <= 0:
        raise ValueError(f"Image too small for downsample: {img.shape}")

    img = img[:usable, :usable]
    block = usable // out_size
    img = img.reshape(out_size, block, out_size, block).mean(axis=(1, 3))
    return img.astype(np.float32)


def radial_profile(img: np.ndarray, n_bins: int = 6) -> np.ndarray:
    h, w = img.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.indices((h, w))
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = rr.max()

    bins = np.linspace(0, rmax + 1e-6, n_bins + 1)
    feats = []
    for i in range(n_bins):
        mask = (rr >= bins[i]) & (rr < bins[i + 1])
        if mask.sum() == 0:
            feats.append(0.0)
        else:
            feats.append(float(img[mask].mean()))
    return np.array(feats, dtype=np.float32)


def second_moments(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    yy, xx = np.indices((h, w))
    total = img.sum() + 1e-8

    x_mean = (xx * img).sum() / total
    y_mean = (yy * img).sum() / total

    x2 = ((xx - x_mean) ** 2 * img).sum() / total
    y2 = ((yy - y_mean) ** 2 * img).sum() / total
    xy = (((xx - x_mean) * (yy - y_mean)) * img).sum() / total

    cov = np.array([[x2, xy], [xy, y2]], dtype=np.float32)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.sort(np.maximum(eigvals, 1e-8))

    major = float(np.sqrt(eigvals[1]))
    minor = float(np.sqrt(eigvals[0]))
    axis_ratio = minor / (major + 1e-8)

    return np.array([x_mean, y_mean, major, minor, axis_ratio], dtype=np.float32)


def gradient_stats(img: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(img)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    return np.array(
        [
            float(gm.mean()),
            float(gm.std()),
            float(np.percentile(gm, 90)),
        ],
        dtype=np.float32,
    )


def extract_features_from_cube(cube: np.ndarray, downsample_size: int = 8) -> np.ndarray:
    """
    cube: (H, W, 4) 或 (4, H, W)
    """
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D array, got {cube.shape}")

    if cube.shape[-1] == 4:
        arr = cube
    elif cube.shape[0] == 4:
        arr = np.transpose(cube, (1, 2, 0))
    else:
        raise ValueError(f"Cannot infer channel axis from shape {cube.shape}")

    all_feats = []

    for c in range(4):
        img = normalize_channel(arr[:, :, c])

        ds = block_downsample(img, out_size=downsample_size).reshape(-1)
        stats = np.array(
            [
                float(img.mean()),
                float(img.std()),
                float(np.percentile(img, 10)),
                float(np.percentile(img, 50)),
                float(np.percentile(img, 90)),
                float((img > 0).mean()),
            ],
            dtype=np.float32,
        )
        radial = radial_profile(img, n_bins=6)
        moments = second_moments(img)
        grads = gradient_stats(img)

        feats_c = np.concatenate([ds, stats, radial, moments, grads], axis=0)
        all_feats.append(feats_c)

    # 跨波段简单颜色/比例特征
    means = [normalize_channel(arr[:, :, c]).mean() for c in range(4)]
    cross = []
    for i in range(4):
        for j in range(i + 1, 4):
            cross.append(float(means[i] / (means[j] + 1e-8)))
            cross.append(float(means[i] - means[j]))

    feature = np.concatenate(all_feats + [np.array(cross, dtype=np.float32)], axis=0)
    return feature.astype(np.float32)


def make_rgb_preview(cube: np.ndarray) -> np.ndarray:
    if cube.shape[-1] == 4:
        arr = cube
    else:
        arr = np.transpose(cube, (1, 2, 0))

    f115 = normalize_channel(arr[:, :, 0])
    f150 = normalize_channel(arr[:, :, 1])
    f277 = normalize_channel(arr[:, :, 2])
    f444 = normalize_channel(arr[:, :, 3])

    r = f444
    g = f277
    b = 0.5 * f150 + 0.5 * f115
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0, 1)


def load_features(df: pd.DataFrame, downsample_size: int) -> np.ndarray:
    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        cube = np.load(row["npy_path"])
        feat = extract_features_from_cube(cube, downsample_size=downsample_size)
        feats.append(feat)
    return np.stack(feats, axis=0)


def save_cluster_montage(
    df: pd.DataFrame,
    cluster_col: str,
    cluster_id: int,
    out_path: Path,
    n_show: int = 25,
    random_state: int = 42,
):
    sub = df[df[cluster_col] == cluster_id].copy()
    if len(sub) == 0:
        return

    sub = sub.sample(min(n_show, len(sub)), random_state=random_state)

    n = len(sub)
    ncols = 5
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for ax, (_, row) in zip(axes, sub.iterrows()):
        cube = np.load(row["npy_path"])
        rgb = make_rgb_preview(cube)
        ax.imshow(rgb, origin="lower")
        title = f"{row['sample_id']}"
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_embedding_plot(
    embedding: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    title: str,
):
    plt.figure(figsize=(8, 6))
    uniq = np.unique(labels)
    for lab in uniq:
        mask = labels == lab
        plt.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=10,
            alpha=0.75,
            label=f"cluster {lab}",
        )
    plt.legend(markerscale=2, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def summarize_labels_by_cluster(df: pd.DataFrame, cluster_col: str, out_dir: Path):
    label_cols = [c for c in ["fF150W", "fF200W", "fF356W", "fF444W"] if c in df.columns]
    if not label_cols:
        return

    for col in label_cols:
        table = pd.crosstab(df[cluster_col], df[col], normalize="index")
        table.to_csv(out_dir / f"{cluster_col}__labeldist__{col}.csv")


def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    df = pd.read_csv(args.csv_path).copy()
    if args.max_samples is not None:
        df = df.iloc[: args.max_samples].copy()

    if "npy_path" not in df.columns:
        raise ValueError("cutout_index.csv must contain npy_path column")

    print("Input shape:", df.shape)

    # 1) feature extraction
    X = load_features(df, downsample_size=args.downsample_size)
    print("Raw feature shape:", X.shape)

    # 2) standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3) PCA
    pca_dim = min(args.pca_dim, X_scaled.shape[1], len(df) - 1)
    pca = PCA(n_components=pca_dim, random_state=args.random_state)
    X_pca = pca.fit_transform(X_scaled)

    np.save(out_dir / "features_raw.npy", X)
    np.save(out_dir / "features_pca.npy", X_pca)

    pca_info = pd.DataFrame({
        "component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative": np.cumsum(pca.explained_variance_ratio_),
    })
    pca_info.to_csv(out_dir / "pca_explained_variance.csv", index=False)

    # 4) KMeans
    kmeans = KMeans(n_clusters=args.kmeans_k, random_state=args.random_state, n_init=20)
    kmeans_labels = kmeans.fit_predict(X_pca)
    df["cluster_kmeans"] = kmeans_labels
    df.to_csv(out_dir / "cluster_assignments.csv", index=False)

    # 5) optional HDBSCAN
    if args.use_hdbscan:
        if hdbscan is None:
            print("hdbscan not installed, skip HDBSCAN.")
        else:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=max(10, len(df) // 50),
                min_samples=5,
                prediction_data=True,
            )
            hdb_labels = clusterer.fit_predict(X_pca)
            df["cluster_hdbscan"] = hdb_labels
            df.to_csv(out_dir / "cluster_assignments.csv", index=False)

    # 6) UMAP
    if umap is None:
        print("umap-learn not installed, skip UMAP.")
    else:
        reducer = umap.UMAP(
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_min_dist,
            random_state=args.random_state,
        )
        emb = reducer.fit_transform(X_pca)
        np.save(out_dir / "umap_embedding.npy", emb)

        save_embedding_plot(
            emb,
            df["cluster_kmeans"].to_numpy(),
            out_dir / "umap_kmeans.png",
            title=f"UMAP + KMeans (k={args.kmeans_k})",
        )

        if "cluster_hdbscan" in df.columns:
            save_embedding_plot(
                emb,
                df["cluster_hdbscan"].to_numpy(),
                out_dir / "umap_hdbscan.png",
                title="UMAP + HDBSCAN",
            )

    # 7) montages
    montage_dir = out_dir / "montages"
    ensure_dir(montage_dir)

    for cid in sorted(df["cluster_kmeans"].unique().tolist()):
        save_cluster_montage(
            df=df,
            cluster_col="cluster_kmeans",
            cluster_id=cid,
            out_path=montage_dir / f"kmeans_cluster_{cid}.png",
            n_show=25,
            random_state=args.random_state,
        )

    if "cluster_hdbscan" in df.columns:
        for cid in sorted(df["cluster_hdbscan"].unique().tolist()):
            save_cluster_montage(
                df=df,
                cluster_col="cluster_hdbscan",
                cluster_id=cid,
                out_path=montage_dir / f"hdbscan_cluster_{cid}.png",
                n_show=25,
                random_state=args.random_state,
            )

    # 8) label summary
    summarize_labels_by_cluster(df, "cluster_kmeans", out_dir)
    if "cluster_hdbscan" in df.columns:
        summarize_labels_by_cluster(df, "cluster_hdbscan", out_dir)

    # 9) basic cluster counts
    df["cluster_kmeans"].value_counts().sort_index().to_csv(out_dir / "kmeans_cluster_counts.csv")
    if "cluster_hdbscan" in df.columns:
        df["cluster_hdbscan"].value_counts().sort_index().to_csv(out_dir / "hdbscan_cluster_counts.csv")

    print("\nDone.")
    print("Saved to:", out_dir)


if __name__ == "__main__":
    main()