# -*- coding: utf-8 -*-
"""
waferYolo_tile_dataset.py — Day 2 滑窗切块与按晶圆整片分组划分脚本

核心功能：
1. 默认读取 Day 1 基线（支持 --upstream 指向任意 Day 1 输出目录），透传 pixel_size_um 与 preprocess_yaml_sha256。
2. 按源晶圆整片（wafer_id）做分层 8:2 划分（正样本晶圆与纯硬负晶圆各自 8:2，确保 train/val 零晶圆泄漏且均含硬负与 3 类缺陷）。
3. 将每张 1280x1280 单通道 uint8 图切为 640x640（重叠 >= 128 px），多边形通过像素级掩膜裁剪精确重映射到 [0, 1]。
4. 完整保留硬负空 .txt 标签文件，生成 YOLO-Seg 标准 waferYolo_dataset.yaml、叠画可视化图 overlays/、manifest.json。
5. 支持 --exp <实验名> 写独立实验区并对比 baseline；写 baseline 时自动冻结 baseline_sha256.json。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_DAY2_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY2_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    assert_baseline_not_frozen,
    compute_file_sha256,
    imread_gray_u8,
    imwrite_png,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    save_yaml,
    write_baseline_sha256,
)

OVERLAY_COLORS_BGR = {
    0: (0, 220, 255),    # void: 亮黄
    1: (60, 80, 255),    # delam: 红橙
    2: (80, 255, 80),    # white_bump: 亮绿
}


def _compute_tile_origins(full_len: int, tile_size: int, overlap: int) -> list[int]:
    """计算覆盖 [0, full_len] 且相邻重叠 >= overlap 的滑窗起点列表（不补黑边、不变形）。"""
    if full_len <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    origins: list[int] = []
    pos = 0
    while pos + tile_size < full_len:
        origins.append(pos)
        pos += stride
    last = full_len - tile_size
    if not origins or origins[-1] != last:
        origins.append(last)
    return origins


def _load_yolo_seg_polygons(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, np.ndarray]]:
    """读取原图 YOLO-Seg 标签，返回 [(class_id, pts_px_Nx2), ...]。"""
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    polys: list[tuple[int, np.ndarray]] = []
    for ln in txt.splitlines():
        parts = ln.strip().split()
        if len(parts) < 7:
            continue
        cid = int(parts[0])
        vals = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
        vals[:, 0] *= float(img_w)
        vals[:, 1] *= float(img_h)
        polys.append((cid, vals))
    return polys


def _clip_polygon_to_tile(
    pts_px: np.ndarray,
    tx0: int,
    ty0: int,
    tile_size: int,
    min_visible_ratio: float,
    min_area_px: int,
) -> list[float] | None:
    """将全图多边形精确裁剪至 [tx0, ty0, tx0+tile_size, ty0+tile_size]，返回归一化多边形坐标或 None。"""
    tx1 = tx0 + tile_size
    ty1 = ty0 + tile_size
    px_min, py_min = float(pts_px[:, 0].min()), float(pts_px[:, 1].min())
    px_max, py_max = float(pts_px[:, 0].max()), float(pts_px[:, 1].max())
    if px_max <= tx0 or px_min >= tx1 or py_max <= ty0 or py_min >= ty1:
        return None

    # 计算原始面积（在局部紧致画布上光栅化以保精确面积比）
    ox0 = int(np.floor(px_min)) - 2
    oy0 = int(np.floor(py_min)) - 2
    ow = max(4, int(np.ceil(px_max)) - ox0 + 3)
    oh = max(4, int(np.ceil(py_max)) - oy0 + 3)
    orig_canvas = np.zeros((oh, ow), dtype=np.uint8)
    orig_pts = np.round(pts_px - np.array([[ox0, oy0]], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(orig_canvas, [orig_pts], 255)
    orig_area = int(np.count_nonzero(orig_canvas))
    if orig_area <= 0:
        return None

    # 在 tile 画布上光栅化裁剪后的掩膜
    tile_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
    local_pts = np.round(pts_px - np.array([[tx0, ty0]], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(tile_mask, [local_pts], 255)
    clipped_area = int(np.count_nonzero(tile_mask))
    if clipped_area < min_area_px or (clipped_area / float(orig_area)) < min_visible_ratio:
        return None

    contours, _ = cv2.findContours(tile_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < float(min_area_px):
        return None

    peri = cv2.arcLength(cnt, True)
    eps = max(0.5, 0.006 * peri)
    approx = cv2.approxPolyDP(cnt, eps, True)
    while len(approx) > 40 and eps < 6.0:
        eps *= 1.25
        approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 3:
        approx = cv2.approxPolyDP(cnt, 0.3, True)
    if len(approx) < 3:
        return None

    coords: list[float] = []
    denom = float(tile_size)
    for pt in approx.reshape(-1, 2):
        xn = float(np.clip(pt[0] / denom, 0.0, 1.0))
        yn = float(np.clip(pt[1] / denom, 0.0, 1.0))
        coords.extend([round(xn, 6), round(yn, 6)])
    return coords


def _draw_overlay(tile_u8: np.ndarray, tile_labels: list[tuple[int, list[float]]], title_text: str) -> np.ndarray:
    """绘制半透明多边形叠画验收图（BGR）。"""
    h, w = tile_u8.shape
    bgr = cv2.cvtColor(tile_u8, cv2.COLOR_GRAY2BGR)
    overlay = bgr.copy()
    for cid, coords in tile_labels:
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts_i = np.round(pts).astype(np.int32)
        color = OVERLAY_COLORS_BGR.get(cid, (255, 255, 255))
        cv2.fillPoly(overlay, [pts_i], color)
        cv2.polylines(bgr, [pts_i], True, color, 2, cv2.LINE_AA)
        x0, y0 = int(pts_i[:, 0].min()), max(16, int(pts_i[:, 1].min()) - 4)
        cv2.putText(bgr, CLASS_NAMES[cid], (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    vis = cv2.addWeighted(overlay, 0.25, bgr, 0.75, 0.0)
    cv2.rectangle(vis, (0, 0), (w, 26), (20, 20, 20), -1)
    cv2.putText(vis, title_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return vis


def _stratified_wafer_split(
    records: list[dict[str, Any]],
    train_ratio: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    """按源晶圆整片分层切分 train/val（正样本晶圆与纯硬负晶圆分别 8:2，确保零晶圆泄漏）。"""
    rng = np.random.default_rng(seed)
    pos_ids = [r["wafer_id"] for r in records if not r.get("is_hard_negative", False)]
    hn_ids = [r["wafer_id"] for r in records if r.get("is_hard_negative", False)]

    rng.shuffle(pos_ids)
    rng.shuffle(hn_ids)

    def _cut(ids: list[str]) -> tuple[list[str], list[str]]:
        if len(ids) <= 1:
            return ids, []
        n_train = max(1, min(len(ids) - 1, int(round(len(ids) * train_ratio))))
        return ids[:n_train], ids[n_train:]

    tr_pos, va_pos = _cut(pos_ids)
    tr_hn, va_hn = _cut(hn_ids)
    train_set = set(tr_pos + tr_hn)
    val_set = set(va_pos + va_hn)
    assert len(train_set & val_set) == 0, "按晶圆分组划分出现交集泄漏！"
    return train_set, val_set


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 2: 640x640 重叠滑窗切块与晶圆分组划分")
    parser.add_argument(
        "--config",
        default=str(_DAY2_DIR / "waferYolo_day2_config.yaml"),
        help="Day 2 配置文件路径",
    )
    parser.add_argument("--upstream", default=None, help="覆盖上游 Day 1 数据输出目录（默认读配置中的基线）")
    parser.add_argument("--exp", default=None, help="实验轨名称（不传写 out/baseline；传值写 out/<exp>）")
    parser.add_argument("--overlap", type=int, default=None, help="可选覆盖重叠像素数")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY2_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    upstream_dir = resolve_project_path(args.upstream or cfg["upstream_dir"])
    up_manifest_path = upstream_dir / "manifest.json"
    if not up_manifest_path.is_file():
        raise FileNotFoundError(f"上游 Day 1 manifest.json 不存在: {up_manifest_path}")
    up_manifest = load_json(up_manifest_path)

    tile_size = int(cfg["tile_size"])
    overlap_px = int(args.overlap if args.overlap is not None else cfg["overlap_px"])
    min_vis_ratio = float(cfg.get("min_visible_area_ratio", 0.30))
    min_area_px = int(cfg.get("min_clipped_area_px", 24))
    train_ratio = float(cfg.get("train_ratio", 0.80))
    split_seed = int(cfg.get("split_seed", 20261222))
    max_overlays = int(cfg.get("max_overlay_samples", 16))

    records = up_manifest["images"]
    train_wafers, val_wafers = _stratified_wafer_split(records, train_ratio=train_ratio, seed=split_seed)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, Any]] = {
        "train": {"tiles": 0, "empty_tiles": 0, "hard_neg_wafer_tiles": 0, "class_counts": {0: 0, 1: 0, 2: 0}},
        "val": {"tiles": 0, "empty_tiles": 0, "hard_neg_wafer_tiles": 0, "class_counts": {0: 0, 1: 0, 2: 0}},
    }
    tile_records: list[dict[str, Any]] = []
    overlay_saved = 0

    for rec in records:
        wid = rec["wafer_id"]
        split = "train" if wid in train_wafers else "val"
        is_hn_wafer = bool(rec.get("is_hard_negative", False))

        img_p = upstream_dir / rec["image_relpath"]
        lbl_p = upstream_dir / rec["label_relpath"]
        img = imread_gray_u8(img_p)
        if img.ndim != 2 or img.dtype != np.uint8:
            raise ValueError(f"上游图像非单通道 uint8: {img_p} ({img.shape}, {img.dtype})")
        h, w = img.shape
        polys = _load_yolo_seg_polygons(lbl_p, w, h)

        xs = _compute_tile_origins(w, tile_size, overlap_px)
        ys = _compute_tile_origins(h, tile_size, overlap_px)

        for r_idx, ty0 in enumerate(ys):
            for c_idx, tx0 in enumerate(xs):
                tile_id = f"{wid}_r{r_idx}c{c_idx}_x{tx0}_y{ty0}"
                tile_img = img[ty0:ty0 + tile_size, tx0:tx0 + tile_size]
                if tile_img.shape != (tile_size, tile_size):
                    raise RuntimeError(f"切块尺寸异常: {tile_id} -> {tile_img.shape}")

                tile_labels: list[tuple[int, list[float]]] = []
                if not is_hn_wafer:
                    for cid, pts_px in polys:
                        clipped = _clip_polygon_to_tile(
                            pts_px, tx0, ty0, tile_size,
                            min_visible_ratio=min_vis_ratio,
                            min_area_px=min_area_px,
                        )
                        if clipped is not None:
                            tile_labels.append((cid, clipped))

                out_img_p = out_dir / "images" / split / f"{tile_id}.png"
                out_lbl_p = out_dir / "labels" / split / f"{tile_id}.txt"
                imwrite_png(out_img_p, tile_img)

                lbl_lines = [f"{cid} " + " ".join(f"{v:.6f}" for v in coords) for cid, coords in tile_labels]
                out_lbl_p.write_text(("\n".join(lbl_lines) + "\n") if lbl_lines else "", encoding="utf-8", newline="\n")

                st = split_stats[split]
                st["tiles"] += 1
                if len(tile_labels) == 0:
                    st["empty_tiles"] += 1
                if is_hn_wafer:
                    st["hard_neg_wafer_tiles"] += 1
                for cid, _ in tile_labels:
                    st["class_counts"][cid] += 1

                tile_records.append({
                    "tile_id": tile_id,
                    "wafer_id": wid,
                    "split": split,
                    "is_hard_negative_wafer": is_hn_wafer,
                    "origin_xy": [tx0, ty0],
                    "tile_size": tile_size,
                    "image_relpath": f"images/{split}/{tile_id}.png",
                    "label_relpath": f"labels/{split}/{tile_id}.txt",
                    "num_defects": len(tile_labels),
                })

                # 抽样保存叠画验收图（兼顾正样本与纯硬负样本、train 与 val）
                if overlay_saved < max_overlays:
                    want = (len(tile_labels) >= 2 and overlay_saved < max_overlays - 4) or (
                        is_hn_wafer and r_idx == 1 and c_idx == 1 and overlay_saved >= max_overlays - 4
                    )
                    if want:
                        tag = "HARD_NEG" if is_hn_wafer else f"defects={len(tile_labels)}"
                        vis = _draw_overlay(tile_img, tile_labels, f"{split} | {tile_id} | {tag}")
                        imwrite_png(overlays_dir / f"{overlay_saved:02d}_{split}_{tile_id}.png", vis)
                        overlay_saved += 1

    # 若硬负抽样未满，再补 2 张硬负叠画图确保覆盖
    if overlay_saved < 4:
        for tr in tile_records[:4]:
            timg = imread_gray_u8(out_dir / tr["image_relpath"])
            vis = _draw_overlay(timg, [], f"{tr['split']} | {tr['tile_id']}")
            imwrite_png(overlays_dir / f"{overlay_saved:02d}_{tr['tile_id']}.png", vis)
            overlay_saved += 1

    # 生成 YOLO-Seg 标准 dataset.yaml（附透传指纹元数据注释与字段）
    dataset_yaml_path = out_dir / "waferYolo_dataset.yaml"
    dataset_yaml_data = {
        "path": str(out_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": {int(k): v for k, v in CLASS_NAMES.items()},
        "waferYolo_meta": {
            "pixel_size_um": float(up_manifest["pixel_size_um"]),
            "tile_size": tile_size,
            "overlap_px": overlap_px,
            "preprocess_yaml_path": up_manifest["preprocess_yaml_path"],
            "preprocess_yaml_sha256": up_manifest["preprocess_yaml_sha256"],
            "upstream_day1_dir": str(upstream_dir),
            "track": track,
        },
    }
    save_yaml(dataset_yaml_path, dataset_yaml_data)

    manifest = {
        "schema": "waferYolo_day2_manifest_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day1_dir": str(upstream_dir),
        "pixel_size_um": float(up_manifest["pixel_size_um"]),
        "preprocess_exe_path": up_manifest["preprocess_exe_path"],
        "preprocess_yaml_path": up_manifest["preprocess_yaml_path"],
        "preprocess_yaml_sha256": up_manifest["preprocess_yaml_sha256"],
        "tile_size": tile_size,
        "overlap_px": overlap_px,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "dataset_yaml_relpath": "waferYolo_dataset.yaml",
        "train_wafers": sorted(train_wafers),
        "val_wafers": sorted(val_wafers),
        "summary": {
            "train_wafer_count": len(train_wafers),
            "val_wafer_count": len(val_wafers),
            "train": {
                "tiles": split_stats["train"]["tiles"],
                "empty_tiles": split_stats["train"]["empty_tiles"],
                "hard_neg_wafer_tiles": split_stats["train"]["hard_neg_wafer_tiles"],
                "class_counts": {CLASS_NAMES[k]: v for k, v in split_stats["train"]["class_counts"].items()},
            },
            "val": {
                "tiles": split_stats["val"]["tiles"],
                "empty_tiles": split_stats["val"]["empty_tiles"],
                "hard_neg_wafer_tiles": split_stats["val"]["hard_neg_wafer_tiles"],
                "class_counts": {CLASS_NAMES[k]: v for k, v in split_stats["val"]["class_counts"].items()},
            },
            "overlay_count": overlay_saved,
        },
        "tiles": tile_records,
    }
    save_json(out_dir / "manifest.json", manifest)

    base_m_path = _DAY2_DIR / "out" / "baseline" / "manifest.json"
    if track != "baseline" and base_m_path.is_file():
        bm = load_json(base_m_path)
        save_json(
            out_dir / "exp_vs_baseline.json",
            {
                "exp_track": track,
                "baseline_yaml_sha256": bm.get("preprocess_yaml_sha256"),
                "exp_yaml_sha256": manifest["preprocess_yaml_sha256"],
                "baseline_summary": bm.get("summary"),
                "exp_summary": manifest["summary"],
            },
        )
        print(f"[Day 2 | {track}] 已写出实验对比报告: {out_dir / 'exp_vs_baseline.json'}")

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 2 | baseline] 已冻结基线指纹: {sha_file}")

    print(
        f"[Day 2 | {track}] 切块完成！train={len(train_wafers)}片/{split_stats['train']['tiles']}块 "
        f"(cls={manifest['summary']['train']['class_counts']}, empty={split_stats['train']['empty_tiles']}), "
        f"val={len(val_wafers)}片/{split_stats['val']['tiles']}块 "
        f"(cls={manifest['summary']['val']['class_counts']}, empty={split_stats['val']['empty_tiles']}), "
        f"overlays={overlay_saved}, YAML SHA-256={manifest['preprocess_yaml_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
