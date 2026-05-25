#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mine_clean_lens_positives.py

Automatically mine clean/obvious positive lens samples from the JWST simulation set.
It uses the sources_only mask and simple geometry constraints, then optionally builds
an npy directory that is directly compatible with the main detector.
"""

import os
import re
import csv
import math
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    from scipy.ndimage import gaussian_filter, binary_opening, binary_closing, binary_dilation, label as cc_label
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

EPOCH_RE = re.compile(r"_epoch\d+$")


def strip_epoch(stem: str) -> str:
    return EPOCH_RE.sub("", stem)


def is_valid_file(p: Path) -> bool:
    return p.is_file() and (not p.name.startswith("._"))


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def normalize01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def robust_asinh_normalize(img: np.ndarray, pmin: float = 0.5, pmax: float = 99.5, stretch: float = 8.0) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    valid = img[np.isfinite(img)]
    if valid.size < 10:
        return np.zeros_like(img, dtype=np.float32)
    lo, hi = np.nanpercentile(valid, [pmin, pmax])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    x = (img - lo) / (hi - lo)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    if stretch > 0:
        x = np.arcsinh(stretch * x) / np.arcsinh(stretch)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def resize_2d(arr: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    mode = Image.NEAREST if nearest else Image.BILINEAR
    im = Image.fromarray(np.asarray(arr, dtype=np.float32))
    im = im.resize((size, size), mode)
    return np.asarray(im).astype(np.float32)


def resize_hwc(arr: np.ndarray, size: int) -> np.ndarray:
    if arr.ndim == 2:
        return resize_2d(arr, size=size)[..., None]
    return np.stack([resize_2d(arr[..., c], size=size) for c in range(arr.shape[-1])], axis=-1).astype(np.float32)


def load_npy_hwc(npy_path: Path) -> np.ndarray:
    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return arr[..., None].astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Unsupported npy shape {arr.shape} for {npy_path}")
    if arr.shape[-1] in [1, 3, 4, 5, 6, 7, 8]:
        hwc = arr
    elif arr.shape[0] in [1, 3, 4, 5, 6, 7, 8]:
        hwc = np.moveaxis(arr, 0, -1)
    elif arr.shape[1] in [1, 3, 4, 5, 6, 7, 8]:
        hwc = np.moveaxis(arr, 1, -1)
    else:
        hwc = arr
    return hwc.astype(np.float32)


def make_rgb_from_hwc(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 or arr.shape[-1] == 1:
        gray = robust_asinh_normalize(arr[..., 0] if arr.ndim == 3 else arr)
        return np.dstack([gray, gray, gray]).astype(np.float32)
    if arr.shape[-1] >= 4:
        f115, f150, f277, f444 = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
        red = f444
        green = 0.65 * f277 + 0.35 * f150
        blue = 0.70 * f150 + 0.30 * f115
        return np.dstack([
            robust_asinh_normalize(red),
            robust_asinh_normalize(green),
            robust_asinh_normalize(blue),
        ]).astype(np.float32)
    if arr.shape[-1] == 3:
        return np.stack([robust_asinh_normalize(arr[..., i]) for i in range(3)], axis=-1).astype(np.float32)
    gray = robust_asinh_normalize(arr[..., 0])
    return np.dstack([gray, gray, gray]).astype(np.float32)


def load_rgb_from_npy(npy_path: Path, size: int) -> np.ndarray:
    arr = load_npy_hwc(npy_path)
    arr = resize_hwc(arr, size=size)
    return make_rgb_from_hwc(arr)


def load_component_gray_panel(component_path: Path, size: int, mask_panel: str = "all_bands_max") -> np.ndarray:
    im = Image.open(component_path).convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    is_montage = (w / max(h, 1)) > 2.5
    if is_montage:
        panel_w = w // 5
        panels = []
        for k in range(5):
            x0 = k * panel_w
            x1 = (k + 1) * panel_w if k < 4 else w
            panels.append(arr[:, x0:x1, :])
        panel_map = {"f115w": 0, "f150w": 1, "f277w": 2, "f444w": 3, "rgb": 4}
        mp = mask_panel.lower()
        if mp == "all_bands_max":
            gray = np.max(np.stack([np.max(panels[k], axis=-1) for k in range(4)], axis=0), axis=0)
        elif mp in panel_map:
            gray = np.max(panels[panel_map[mp]], axis=-1)
        else:
            gray = np.max(arr, axis=-1)
    else:
        gray = np.max(arr, axis=-1)
    gray = resize_2d(gray, size=size, nearest=False)
    return normalize01(gray)


def component_to_mask(component_path: Path, size: int, mask_panel: str, mask_percentile: float, mask_min_value: float, dilate_iter: int) -> Tuple[np.ndarray, np.ndarray]:
    gray = load_component_gray_panel(component_path, size=size, mask_panel=mask_panel)
    pos = gray[gray > 1e-4]
    if pos.size < 5:
        return gray, np.zeros((size, size), dtype=np.float32)
    thr = max(float(mask_min_value), float(np.percentile(pos, mask_percentile)))
    support = gray >= thr
    if SCIPY_AVAILABLE:
        support = binary_opening(support, iterations=1)
        support = binary_closing(support, iterations=1)
        if dilate_iter > 0:
            support = binary_dilation(support, iterations=dilate_iter)
    return gray, support.astype(np.float32)


def estimate_center(rgb: np.ndarray) -> Tuple[int, int]:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h, w = gray.shape
    if SCIPY_AVAILABLE:
        smooth = gaussian_filter(gray, sigma=max(2.0, h / 40.0))
        cy, cx = np.unravel_index(np.argmax(smooth), smooth.shape)
        return int(cy), int(cx)
    return h // 2, w // 2


def find_component(npy_path: Path, sim_rgb_dir: Path, mask_kind: str) -> Optional[Path]:
    stems = [npy_path.stem, strip_epoch(npy_path.stem)]
    kinds = [mask_kind] if mask_kind != "auto" else ["intermediate_sources_only", "intermediate_lens_sources", "intermediate_lens_only"]
    for kind in kinds:
        folder = sim_rgb_dir / kind
        if not folder.exists():
            continue
        for stem in stems:
            for ext in [".jpg", ".jpeg", ".png"]:
                p = folder / f"{stem}{ext}"
                if p.exists() and is_valid_file(p):
                    return p
    return None


def component_metrics(rgb: np.ndarray, source_gray: np.ndarray, mask: np.ndarray, min_component_area: int = 10) -> Dict[str, float]:
    mask_bool = mask > 0
    h, w = mask_bool.shape
    size = float(min(h, w))
    area_ratio = float(mask_bool.mean())
    if mask_bool.sum() == 0:
        return {"clean_score": 0.0, "mask_area_ratio": 0.0, "n_components": 0, "largest_area_ratio": 0.0, "best_elongation": 0.0, "best_tangent_score": 0.0, "best_distance_ratio": 0.0, "central_overlap": 0.0, "source_top1pct": 0.0, "reject_reason": "empty_mask"}

    cy, cx = estimate_center(rgb)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    central = rr < 0.08 * size
    central_overlap = float((mask_bool & central).sum() / max(mask_bool.sum(), 1))

    vals = source_gray[source_gray > 0]
    source_top1pct = 0.0
    if vals.size > 0:
        k = max(1, int(0.01 * vals.size))
        source_top1pct = float(np.mean(np.partition(vals.reshape(-1), -k)[-k:]))

    if SCIPY_AVAILABLE:
        lab, nlab = cc_label(mask_bool)
    else:
        lab, nlab = mask_bool.astype(np.int32), 1

    best_score = 0.0
    best_elong = 0.0
    best_tangent = 0.0
    best_dist = 0.0
    largest_area_ratio = 0.0
    valid_components = 0

    for kcomp in range(1, nlab + 1):
        comp = lab == kcomp
        area = int(comp.sum())
        if area < min_component_area:
            continue
        valid_components += 1
        largest_area_ratio = max(largest_area_ratio, float(area / (h * w)))
        ys, xs = np.nonzero(comp)
        y_mean = float(np.mean(ys)); x_mean = float(np.mean(xs))
        dx, dy = x_mean - cx, y_mean - cy
        dist_ratio = float(math.sqrt(dx * dx + dy * dy) / size)
        coords = np.stack([xs - x_mean, ys - y_mean], axis=1).astype(np.float32)
        if coords.shape[0] >= 3:
            cov = np.cov(coords, rowvar=False) + np.eye(2) * 1e-6
            vals_e, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals_e)[::-1]
            vals_e = vals_e[order]
            vec = vecs[:, order[0]]
            elong = float(math.sqrt(max(vals_e[0], 1e-6) / max(vals_e[1], 1e-6)))
            major_angle = float(math.atan2(vec[1], vec[0]))
            radial_angle = float(math.atan2(dy, dx)) if (abs(dx) + abs(dy)) > 1e-6 else 0.0
            tangent = abs(math.sin(major_angle - radial_angle))
        else:
            elong, tangent = 1.0, 0.0

        annulus_score = 1.0 if 0.04 <= dist_ratio <= 0.55 else max(0.0, 1.0 - min(abs(dist_ratio - 0.25), 0.5) / 0.5)
        elong_score = max(0.0, min(1.0, (elong - 1.25) / 3.0))
        comp_score = 0.40 * elong_score + 0.35 * tangent + 0.25 * annulus_score
        if comp_score > best_score:
            best_score = float(comp_score)
            best_elong = float(elong)
            best_tangent = float(tangent)
            best_dist = float(dist_ratio)

    area_ok = 1.0
    if area_ratio < 0.001:
        area_ok = area_ratio / 0.001
    elif area_ratio > 0.12:
        area_ok = max(0.05, 0.12 / area_ratio)
    center_ok = max(0.05, 1.0 - 1.2 * central_overlap)
    ncomp_ok = 1.0 if valid_components <= 4 else max(0.4, 1.0 - 0.08 * (valid_components - 4))
    clean_score = float(max(0.0, min(1.0, best_score * area_ok * center_ok * ncomp_ok)))

    reasons = []
    if area_ratio < 0.001: reasons.append("too_small_mask")
    if area_ratio > 0.12: reasons.append("too_large_mask")
    if central_overlap > 0.25: reasons.append("too_central")
    if best_elong < 1.25: reasons.append("not_elongated")
    if best_dist < 0.04: reasons.append("too_close_to_center")
    if clean_score < 0.35: reasons.append("low_clean_score")
    if not reasons: reasons.append("ok")

    return {"clean_score": clean_score, "mask_area_ratio": area_ratio, "n_components": float(valid_components), "largest_area_ratio": largest_area_ratio, "best_elongation": best_elong, "best_tangent_score": best_tangent, "best_distance_ratio": best_dist, "central_overlap": central_overlap, "source_top1pct": source_top1pct, "reject_reason": ";".join(reasons)}


def save_rgb_png(arr: np.ndarray, path: Path) -> None:
    ensure_dir(path.parent)
    arr = np.clip(np.nan_to_num(arr.astype(np.float32)), 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(path)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    m = (mask > 0).astype(np.float32)[..., None]
    red = np.zeros_like(rgb); red[..., 0] = 1.0
    return np.clip(rgb * (1.0 - alpha * m) + red * alpha * m, 0.0, 1.0)


def link_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def collect_lens_bases(sim_npy_dir: Path) -> List[Path]:
    return [p for p in sorted(sim_npy_dir.glob("cosmos_lens_*.npy")) if is_valid_file(p) and "_epoch" not in p.stem]


def collect_related_epochs(sim_npy_dir: Path, base_path: Path) -> List[Path]:
    base = base_path.stem
    files = [base_path]
    files.extend([p for p in sorted(sim_npy_dir.glob(f"{base}_epoch*.npy")) if is_valid_file(p)])
    return files


def collect_nonlens(sim_npy_dir: Path, include_epochs: bool) -> List[Path]:
    out = []
    for p in sorted(sim_npy_dir.glob("cosmos_nonlens_*.npy")):
        if not is_valid_file(p): continue
        if (not include_epochs) and "_epoch" in p.stem: continue
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", type=str, required=True)
    ap.add_argument("--sim-npy-dir", type=str, default="")
    ap.add_argument("--sim-rgb-dir", type=str, default="")
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--mask-kind", type=str, default="intermediate_sources_only", choices=["intermediate_sources_only", "intermediate_lens_sources", "intermediate_lens_only", "auto"])
    ap.add_argument("--mask-panel", type=str, default="all_bands_max", choices=["all_bands_max", "f115w", "f150w", "f277w", "f444w", "rgb", "full"])
    ap.add_argument("--mask-percentile", type=float, default=60.0)
    ap.add_argument("--mask-min-value", type=float, default=0.03)
    ap.add_argument("--mask-dilate-iter", type=int, default=1)
    ap.add_argument("--min-clean-score", type=float, default=0.35)
    ap.add_argument("--min-mask-area-ratio", type=float, default=0.001)
    ap.add_argument("--max-mask-area-ratio", type=float, default=0.12)
    ap.add_argument("--min-elongation", type=float, default=1.25)
    ap.add_argument("--min-distance-ratio", type=float, default=0.04)
    ap.add_argument("--max-central-overlap", type=float, default=0.25)
    ap.add_argument("--max-clean", type=int, default=0, help="0 means keep all passing samples")
    ap.add_argument("--make-clean-npy-dir", action="store_true")
    ap.add_argument("--include-positive-epochs", action="store_true")
    ap.add_argument("--include-nonlens-epochs", action="store_true")
    ap.add_argument("--copy-files", action="store_true", help="copy instead of symlink")
    ap.add_argument("--save-visuals", type=int, default=200)
    args = ap.parse_args()

    sim_root = Path(args.sim_root)
    sim_npy_dir = Path(args.sim_npy_dir) if args.sim_npy_dir else sim_root / "npy"
    sim_rgb_dir = Path(args.sim_rgb_dir) if args.sim_rgb_dir else sim_root / "jpg_rgb"
    out_dir = Path(args.output); ensure_dir(out_dir)
    score_csv = out_dir / "clean_lens_positive_scores.csv"
    clean_txt = out_dir / "clean_lens_positives.txt"
    reject_txt = out_dir / "rejected_lens_positives.txt"
    clean_npy_dir = out_dir / "clean_npy"

    lens_bases = collect_lens_bases(sim_npy_dir)
    print(f"[INFO] sim_npy_dir: {sim_npy_dir}")
    print(f"[INFO] sim_rgb_dir: {sim_rgb_dir}")
    print(f"[INFO] base lens files: {len(lens_bases)}")

    rows = []
    for idx, npy_path in enumerate(lens_bases, 1):
        try:
            rgb = load_rgb_from_npy(npy_path, size=args.img_size)
            comp = find_component(npy_path, sim_rgb_dir, args.mask_kind)
            if comp is None:
                source_gray = np.zeros((args.img_size, args.img_size), dtype=np.float32)
                mask = np.zeros_like(source_gray)
                metrics = {"clean_score": 0.0, "mask_area_ratio": 0.0, "n_components": 0, "largest_area_ratio": 0.0, "best_elongation": 0.0, "best_tangent_score": 0.0, "best_distance_ratio": 0.0, "central_overlap": 0.0, "source_top1pct": 0.0, "reject_reason": "missing_component"}
            else:
                source_gray, mask = component_to_mask(comp, args.img_size, args.mask_panel, args.mask_percentile, args.mask_min_value, args.mask_dilate_iter)
                metrics = component_metrics(rgb, source_gray, mask)
            passed = (metrics["clean_score"] >= args.min_clean_score and args.min_mask_area_ratio <= metrics["mask_area_ratio"] <= args.max_mask_area_ratio and metrics["best_elongation"] >= args.min_elongation and metrics["best_distance_ratio"] >= args.min_distance_ratio and metrics["central_overlap"] <= args.max_central_overlap)
            row = {"path": str(npy_path), "stem": npy_path.stem, "component_path": str(comp) if comp is not None else "", "selected_clean": int(passed)}
            row.update(metrics); rows.append(row)
        except Exception as e:
            rows.append({"path": str(npy_path), "stem": npy_path.stem, "component_path": "", "selected_clean": 0, "clean_score": 0.0, "mask_area_ratio": 0.0, "n_components": 0, "largest_area_ratio": 0.0, "best_elongation": 0.0, "best_tangent_score": 0.0, "best_distance_ratio": 0.0, "central_overlap": 0.0, "source_top1pct": 0.0, "reject_reason": f"error:{type(e).__name__}:{str(e)[:120]}"})
        if idx % 200 == 0:
            print(f"[INFO] processed {idx}/{len(lens_bases)}")

    selected = [r for r in rows if int(r["selected_clean"]) == 1]
    selected.sort(key=lambda r: float(r["clean_score"]), reverse=True)
    if args.max_clean > 0:
        keep_set = set(r["stem"] for r in selected[:args.max_clean])
        for r in rows:
            if int(r["selected_clean"]) == 1 and r["stem"] not in keep_set:
                r["selected_clean"] = 0
                r["reject_reason"] = str(r["reject_reason"]) + ";beyond_max_clean"
        selected = selected[:args.max_clean]
    rejected = [r for r in rows if int(r["selected_clean"]) == 0]
    rejected.sort(key=lambda r: float(r.get("clean_score", 0.0)), reverse=True)

    fieldnames = ["selected_clean", "clean_score", "stem", "path", "component_path", "mask_area_ratio", "n_components", "largest_area_ratio", "best_elongation", "best_tangent_score", "best_distance_ratio", "central_overlap", "source_top1pct", "reject_reason"]
    with open(score_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames); wr.writeheader()
        for r in sorted(rows, key=lambda x: float(x.get("clean_score", 0.0)), reverse=True):
            wr.writerow({k: r.get(k, "") for k in fieldnames})
    with open(clean_txt, "w", encoding="utf-8") as f:
        for r in selected: f.write(str(r["path"]) + "\n")
    with open(reject_txt, "w", encoding="utf-8") as f:
        for r in rejected: f.write(str(r["path"]) + "\n")

    print(f"[DONE] selected clean positives: {len(selected)} / {len(lens_bases)}")
    print(f"[INFO] score CSV: {score_csv}")
    print(f"[INFO] clean list: {clean_txt}")
    print(f"[INFO] rejected list: {reject_txt}")

    if args.save_visuals > 0:
        vis_clean = out_dir / "visuals_clean_top"; vis_reject = out_dir / "visuals_rejected_near_threshold"
        ensure_dir(vis_clean); ensure_dir(vis_reject)
        def save_vis(row, folder, rank):
            npy_path = Path(row["path"]); rgb = load_rgb_from_npy(npy_path, size=args.img_size)
            comp = Path(row["component_path"]) if row.get("component_path") else None
            if comp is not None and comp.exists():
                _, mask = component_to_mask(comp, args.img_size, args.mask_panel, args.mask_percentile, args.mask_min_value, args.mask_dilate_iter)
            else:
                mask = np.zeros((args.img_size, args.img_size), dtype=np.float32)
            prefix = f"{rank:04d}_score{float(row['clean_score']):.3f}_{npy_path.stem}"
            save_rgb_png(rgb, folder / f"{prefix}_rgb.png")
            save_rgb_png(overlay_mask(rgb, mask), folder / f"{prefix}_overlay.png")
        for i, r in enumerate(selected[:args.save_visuals], 1):
            try: save_vis(r, vis_clean, i)
            except Exception as e: print(f"[WARN] failed to save clean visual for {r.get('stem')}: {e}")
        near_reject = sorted(rejected, key=lambda r: abs(float(r.get("clean_score", 0.0)) - args.min_clean_score))
        for i, r in enumerate(near_reject[:args.save_visuals], 1):
            try: save_vis(r, vis_reject, i)
            except Exception as e: print(f"[WARN] failed to save rejected visual for {r.get('stem')}: {e}")
        print(f"[INFO] clean visuals: {vis_clean}")
        print(f"[INFO] rejected-near-threshold visuals: {vis_reject}")

    if args.make_clean_npy_dir:
        ensure_dir(clean_npy_dir)
        n_link = 0
        for r in selected:
            base = Path(r["path"])
            related = collect_related_epochs(sim_npy_dir, base) if args.include_positive_epochs else [base]
            for src in related:
                if src.exists():
                    link_or_copy(src, clean_npy_dir / src.name, copy=args.copy_files); n_link += 1
        nonlens = collect_nonlens(sim_npy_dir, include_epochs=args.include_nonlens_epochs)
        for src in nonlens:
            link_or_copy(src, clean_npy_dir / src.name, copy=args.copy_files); n_link += 1
        print(f"[DONE] clean_npy directory created: {clean_npy_dir}")
        print(f"[INFO] linked/copied files total: {n_link}")
        print("[INFO] Use this in training with:")
        print(f"       --sim-npy-dir {clean_npy_dir}")
        print(f"       --sim-rgb-dir {sim_rgb_dir}")


if __name__ == "__main__":
    main()
