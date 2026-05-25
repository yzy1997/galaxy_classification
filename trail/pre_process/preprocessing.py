import pandas as pd
import numpy as np
from pathlib import Path

# =========================
# 1. 路径设置
# =========================
# 代码目录：输出文件保存到这里
CODE_DIR = Path("/home/yangz2/code/glaxy_classification")

# 数据目录：输入文件从这里读取
DATA_DIR = Path("/work/yang/ceers")
CATALOG_DIR = DATA_DIR / "catalog"

TSV_PATH = CATALOG_DIR / "catalog.tsv"

# 输出文件 -> 代码目录
OUT_CSV = CODE_DIR / "catalog" / "ceers_minimal_catalog.csv"

print("Code dir   :", CODE_DIR)
print("Data dir   :", DATA_DIR)
print("Catalog dir:", CATALOG_DIR)
print("TSV path   :", TSV_PATH)
print("Output csv :", OUT_CSV)

if not TSV_PATH.exists():
    raise FileNotFoundError(f"catalog.tsv not found: {TSV_PATH}")

CODE_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. 工具函数
# =========================
def find_first_match(columns, candidates):
    lower_map = {str(c).lower(): c for c in columns}

    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    for c in columns:
        cl = str(c).lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c

    return None


# =========================
# 3. 读取 TSV
# =========================
df = pd.read_csv(
    TSV_PATH,
    sep="\t",
    comment="#",
    dtype=str,
    engine="python"
)

df.columns = [str(c).strip() for c in df.columns]
df = df.dropna(axis=1, how="all")
df = df.dropna(axis=0, how="all")

for col in df.columns:
    df[col] = df[col].astype(str).str.strip()

mask_sep = np.ones(len(df), dtype=bool)
for col in df.columns[: min(3, len(df.columns))]:
    mask_sep &= df[col].str.fullmatch(r"-*").fillna(False)
df = df[~mask_sep].copy()

df = df.reset_index(drop=True)

print("\nRaw cleaned data shape:", df.shape)
print("\nColumns:")
for i, c in enumerate(df.columns):
    print(f"{i:3d}: {c}")

print("\nHead:")
print(df.head())


# =========================
# 4. 自动找关键列
# =========================
ra_col = find_first_match(df.columns, ["RAdeg", "RA", "_RAJ2000"])
dec_col = find_first_match(df.columns, ["DEdeg", "DEC", "DE", "_DEJ2000"])

flag_candidates = ["fF150W", "fF200W", "fF356W", "fF444W"]
found_flags = {cand: find_first_match(df.columns, [cand]) for cand in flag_candidates}

print("\nDetected key columns:")
print("RA column :", ra_col)
print("Dec column:", dec_col)
print("Flag cols :", found_flags)

if ra_col is None or dec_col is None:
    raise ValueError("RA/Dec columns were not found. Please check the printed column names.")


# =========================
# 5. 提取关键列
# =========================
keep_cols = [ra_col, dec_col]

for _, v in found_flags.items():
    if v is not None and v not in keep_cols:
        keep_cols.append(v)

mini = df[keep_cols].copy()

mini[ra_col] = pd.to_numeric(mini[ra_col], errors="coerce")
mini[dec_col] = pd.to_numeric(mini[dec_col], errors="coerce")

for _, v in found_flags.items():
    if v is not None:
        mini[v] = pd.to_numeric(mini[v], errors="coerce")

mini = mini.dropna(subset=[ra_col, dec_col]).reset_index(drop=True)

print("\nCleaned minimal catalog shape:", mini.shape)
print("\nMinimal catalog head:")
print(mini.head())


# =========================
# 6. 统计 flag 分布
# =========================
for k, v in found_flags.items():
    if v is not None:
        print(f"\n===== Distribution for {k} -> actual column: {v} =====")
        print(mini[v].value_counts(dropna=False).sort_index())


# =========================
# 7. 保存精简版 CSV
# =========================
mini.to_csv(OUT_CSV, index=False)

print("\nSaved minimal catalog to:")
print(OUT_CSV)