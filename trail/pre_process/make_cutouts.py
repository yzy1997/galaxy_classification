import numpy as np
import pandas as pd
from pathlib import Path
from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D
from astropy.coordinates import SkyCoord
import astropy.units as u
from tqdm import tqdm
import matplotlib.pyplot as plt


# =========================================================
# 1. 路径设置
# =========================================================
CODE_DIR = Path("/home/yangz2/code/glaxy_classification")
CATALOG_PATH = CODE_DIR / "catalog" / "ceers_minimal_catalog.csv"

FITS_PATHS = {
    "F115W": Path("/work/yang/ceers/hlsp_ceers_jwst_nircam_nircam1_f115w_v0.5_i2d.fits"),
    "F150W": Path("/work/yang/ceers/hlsp_ceers_jwst_nircam_nircam1_f150w_v0.5_i2d.fits"),
    "F277W": Path("/work/yang/ceers/hlsp_ceers_jwst_nircam_nircam1_f277w_v0.5_i2d.fits"),
    "F444W": Path("/work/yang/ceers/hlsp_ceers_jwst_nircam_nircam1_f444w_v0.5_i2d.fits"),
}

OUT_DIR = CODE_DIR / "cutouts"
NPY_DIR = OUT_DIR / "npy"
PREVIEW_DIR = OUT_DIR / "preview"

INDEX_CSV = OUT_DIR / "cutout_index.csv"

NPY_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. 参数
# =========================================================
CUTOUT_SIZE = 64           # 裁剪大小：64x64
MAX_SAMPLES = None         # 如果想先测试 100 个，就改成 100；全部处理保持 None
SAVE_PREVIEW_EVERY = 100   # 每隔多少个 cutout 保存一个预览图
ALLOW_PARTIAL = True       # True: 允许边界附近裁剪；False: 只保留完整落在图内的
MIN_VALID_RATIO = 0.5      # 有效像素比例阈值（4 个波段分别都要 >= 这个值）


# =========================================================
# 3. 工具函数
# =========================================================
def detect_ra_dec_columns(df: pd.DataFrame):
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    ra_candidates = ["RAdeg", "RAJ2000", "_RAJ2000", "RA"]
    dec_candidates = ["DEdeg", "DEJ2000", "_DEJ2000", "DEC", "DE"]

    ra_col = None
    dec_col = None

    for c in ra_candidates:
        if c.lower() in lower_map:
            ra_col = lower_map[c.lower()]
            break

    for c in dec_candidates:
        if c.lower() in lower_map:
            dec_col = lower_map[c.lower()]
            break

    if ra_col is None:
        for c in cols:
            cl = c.lower()
            if "ra" in cl:
                ra_col = c
                break

    if dec_col is None:
        for c in cols:
            cl = c.lower()
            if "dec" in cl or cl.startswith("de"):
                dec_col = c
                break

    if ra_col is None or dec_col is None:
        raise ValueError(f"Could not detect RA/Dec columns from: {cols}")

    return ra_col, dec_col


def load_fits_with_wcs(path: Path):
    with fits.open(path, memmap=True) as hdul:
        if "SCI" in hdul:
            hdu = hdul["SCI"]
        else:
            # 回退到第一个有 data 的 HDU
            hdu = None
            for x in hdul:
                if getattr(x, "data", None) is not None:
                    hdu = x
                    break
            if hdu is None:
                raise ValueError(f"No image HDU found in {path}")

        data = np.array(hdu.data, dtype=np.float32)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        wcs = WCS(hdu.header)

    return data, wcs


def make_single_cutout(data, wcs, ra_deg, dec_deg, size=64, allow_partial=True):
    pos = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs")

    mode = "partial" if allow_partial else "strict"

    cutout = Cutout2D(
        data=data,
        position=pos,
        size=(size, size),
        wcs=wcs,
        mode=mode,
        fill_value=0.0,
    )
    arr = np.array(cutout.data, dtype=np.float32)

    valid_ratio = float(np.count_nonzero(arr) / arr.size)

    return arr, valid_ratio


def stretch_for_preview(img, low=1, high=99.5, stretch=5.0):
    valid = img[np.isfinite(img)]
    if valid.size == 0:
        return np.zeros_like(img, dtype=np.float32)

    vmin = np.percentile(valid, low)
    vmax = np.percentile(valid, high)

    if vmax <= vmin:
        return np.zeros_like(img, dtype=np.float32)

    x = np.clip(img, vmin, vmax)
    x = (x - vmin) / (vmax - vmin + 1e-8)
    x = np.arcsinh(stretch * x) / np.arcsinh(stretch)
    return np.clip(x, 0, 1).astype(np.float32)


def save_preview_png(cube, save_path: Path):
    """
    cube: (H, W, 4), 通道顺序 [F115W, F150W, F277W, F444W]
    """
    bands = ["F115W", "F150W", "F277W", "F444W"]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for i in range(4):
        img = stretch_for_preview(cube[:, :, i])
        axes[i].imshow(img, origin="lower", cmap="gray")
        axes[i].set_title(bands[i])
        axes[i].axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# 4. 读取 catalog
# =========================================================
if not CATALOG_PATH.exists():
    raise FileNotFoundError(f"Catalog not found: {CATALOG_PATH}")

df = pd.read_csv(CATALOG_PATH)
ra_col, dec_col = detect_ra_dec_columns(df)

print(f"Catalog loaded: {CATALOG_PATH}")
print(f"Shape: {df.shape}")
print(f"Detected RA column : {ra_col}")
print(f"Detected Dec column: {dec_col}")

df[ra_col] = pd.to_numeric(df[ra_col], errors="coerce")
df[dec_col] = pd.to_numeric(df[dec_col], errors="coerce")
df = df.dropna(subset=[ra_col, dec_col]).reset_index(drop=True)

if MAX_SAMPLES is not None:
    df = df.iloc[:MAX_SAMPLES].copy()

print(f"Usable rows: {len(df)}")


# =========================================================
# 5. 读取四个波段 FITS + WCS
# =========================================================
images = {}
wcss = {}

for band, path in FITS_PATHS.items():
    if not path.exists():
        raise FileNotFoundError(f"FITS file not found: {path}")
    print(f"Loading {band}: {path}")
    img, wcs = load_fits_with_wcs(path)
    images[band] = img
    wcss[band] = wcs
    print(f"  shape={img.shape}")


# =========================================================
# 6. 批量裁剪
# =========================================================
records = []
saved_count = 0
skipped_count = 0

band_order = ["F115W", "F150W", "F277W", "F444W"]

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Cropping"):
    ra = float(row[ra_col])
    dec = float(row[dec_col])

    cutouts = []
    ratios = []

    failed = False
    for band in band_order:
        try:
            arr, valid_ratio = make_single_cutout(
                images[band],
                wcss[band],
                ra_deg=ra,
                dec_deg=dec,
                size=CUTOUT_SIZE,
                allow_partial=ALLOW_PARTIAL,
            )
        except Exception:
            failed = True
            break

        if arr.shape != (CUTOUT_SIZE, CUTOUT_SIZE):
            failed = True
            break

        cutouts.append(arr)
        ratios.append(valid_ratio)

    if failed:
        skipped_count += 1
        continue

    # 每个波段的有效比例都要过阈值
    if any(r < MIN_VALID_RATIO for r in ratios):
        skipped_count += 1
        continue

    cube = np.stack(cutouts, axis=-1)   # (H, W, 4)

    sample_id = f"ceers_{idx:06d}"
    npy_path = NPY_DIR / f"{sample_id}.npy"

    np.save(npy_path, cube)

    if saved_count % SAVE_PREVIEW_EVERY == 0:
        preview_path = PREVIEW_DIR / f"{sample_id}.png"
        save_preview_png(cube, preview_path)

    rec = {
        "sample_id": sample_id,
        "ra_deg": ra,
        "dec_deg": dec,
        "npy_path": str(npy_path),
        "valid_ratio_f115w": ratios[0],
        "valid_ratio_f150w": ratios[1],
        "valid_ratio_f277w": ratios[2],
        "valid_ratio_f444w": ratios[3],
    }

    # 把原 catalog 里的其他列也带上，方便后续做标签
    for col in df.columns:
        rec[col] = row[col]

    records.append(rec)
    saved_count += 1


# =========================================================
# 7. 保存索引文件
# =========================================================
index_df = pd.DataFrame(records)
index_df.to_csv(INDEX_CSV, index=False)

print("\nDone.")
print(f"Saved cutouts : {saved_count}")
print(f"Skipped       : {skipped_count}")
print(f"Index CSV     : {INDEX_CSV}")
print(f"NPY dir       : {NPY_DIR}")
print(f"Preview dir   : {PREVIEW_DIR}")