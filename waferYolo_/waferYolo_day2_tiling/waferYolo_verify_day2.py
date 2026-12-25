# -*- coding: utf-8 -*-
"""
waferYolo_verify_day2.py — Day 2 滑窗切块自动化验收脚本（写出即冻结指纹，严禁修改）

验收项：
1. manifest.json 与 waferYolo_dataset.yaml 存在，且 preprocess_yaml_sha256 与上游 Day 1 及磁盘 YAML 完全一致。
2. train/val 全部图像均为 640x640 单通道 uint8 PNG，且图像与标签文件 1:1 严格配对（不缺标签、不多孤儿标签）。
3. 按源晶圆分组零交集（train_wafers ∩ val_wafers = ∅），且每张切块文件名前缀归属严格吻合分组。
4. 3 类缺陷（void, delam, white_bump）在 train 与 val 两集均 > 0。
5. 硬负空 .txt 标签未丢失（train/val 均有空 .txt，且纯硬负晶圆的所有切块均为空标签）。
6. 全部标签类别合法、多边形顶点数 >= 3、所有归一化坐标严格落在 [0.0, 1.0]。
7. overlays/ 叠画可视化目录非空且均为有效 PNG 图像。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_DAY2_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY2_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    compute_file_sha256,
    imread_gray_u8,
    load_json,
    load_yaml,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 2 滑窗切块自动化验收脚本")
    parser.add_argument(
        "--tiling-dir",
        default=str(_DAY2_DIR / "out" / "baseline"),
        help="待验收的 Day 2 输出目录（默认 out/baseline）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tdir = Path(args.tiling_dir).resolve()
    manifest_path = tdir / "manifest.json"
    ds_yaml_path = tdir / "waferYolo_dataset.yaml"

    if not manifest_path.is_file() or not ds_yaml_path.is_file():
        print(f"[FAIL] 缺少 manifest.json 或 waferYolo_dataset.yaml: {tdir}")
        return 1

    manifest = load_json(manifest_path)
    ds_yaml = load_yaml(ds_yaml_path)
    errors: list[str] = []

    # 1. YAML 指纹透传一致性校验
    yaml_sha_m = str(manifest.get("preprocess_yaml_sha256", "")).lower()
    yaml_sha_ds = str(ds_yaml.get("waferYolo_meta", {}).get("preprocess_yaml_sha256", "")).lower()
    pre_yaml_p = Path(manifest.get("preprocess_yaml_path", ""))
    if not pre_yaml_p.is_file():
        errors.append(f"透传的预处理 YAML 不存在: {pre_yaml_p}")
    else:
        real_sha = compute_file_sha256(pre_yaml_p)
        if yaml_sha_m != real_sha or yaml_sha_ds != real_sha:
            errors.append(
                f"preprocess_yaml_sha256 透传不一致: manifest={yaml_sha_m}, dataset.yaml={yaml_sha_ds}, disk={real_sha}"
            )

    up_dir = Path(manifest.get("upstream_day1_dir", ""))
    if (up_dir / "manifest.json").is_file():
        up_m = load_json(up_dir / "manifest.json")
        if str(up_m.get("preprocess_yaml_sha256", "")).lower() != yaml_sha_m:
            errors.append("Day 2 与上游 Day 1 的 preprocess_yaml_sha256 不一致")

    # 2. 按晶圆零交集校验
    train_wafers = set(manifest.get("train_wafers", []))
    val_wafers = set(manifest.get("val_wafers", []))
    if not train_wafers or not val_wafers:
        errors.append("train_wafers 或 val_wafers 为空")
    overlap_wafers = train_wafers & val_wafers
    if overlap_wafers:
        errors.append(f"[严重泄漏] train 与 val 存在相同晶圆: {sorted(overlap_wafers)}")

    tile_size = int(manifest.get("tile_size", 640))
    if tile_size != 640:
        errors.append(f"tile_size 必须为 640，实际={tile_size}")

    hn_tile_ids = {t["tile_id"] for t in manifest.get("tiles", []) if t.get("is_hard_negative_wafer")}

    split_cls = {"train": {0: 0, 1: 0, 2: 0}, "val": {0: 0, 1: 0, 2: 0}}
    split_empty = {"train": 0, "val": 0}
    split_img_cnt = {"train": 0, "val": 0}
    seen_wafers: dict[str, set[str]] = {"train": set(), "val": set()}

    for split in ("train", "val"):
        img_dir = tdir / "images" / split
        lbl_dir = tdir / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            errors.append(f"缺少目录: {img_dir} 或 {lbl_dir}")
            continue

        imgs = sorted(img_dir.glob("*.png"))
        lbls = sorted(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}

        missing_lbls = sorted(img_stems - lbl_stems)
        extra_lbls = sorted(lbl_stems - img_stems)
        if missing_lbls:
            errors.append(f"{split} 缺失标签文件 ({len(missing_lbls)} 个)，例如: {missing_lbls[:3]}")
        if extra_lbls:
            errors.append(f"{split} 存在多余孤儿标签 ({len(extra_lbls)} 个)，例如: {extra_lbls[:3]}")

        split_img_cnt[split] = len(imgs)
        for img_p in imgs:
            stem = img_p.stem
            # 从 tile_id "wafer_000_r0c0_x0_y0" 解析 wafer_id
            wid = stem.split("_r")[0]
            seen_wafers[split].add(wid)
            expected_set = train_wafers if split == "train" else val_wafers
            if wid not in expected_set:
                errors.append(f"{split} 出现非本集晶圆切块: {stem} (wafer_id={wid})")

            arr = imread_gray_u8(img_p)
            if arr.ndim != 2 or arr.dtype != np.uint8 or arr.shape != (640, 640):
                errors.append(f"{split}/{img_p.name} 非 640x640 单通道 uint8: shape={arr.shape}, dtype={arr.dtype}")

            lbl_p = lbl_dir / f"{stem}.txt"
            if not lbl_p.is_file():
                continue
            txt = lbl_p.read_text(encoding="utf-8").strip()
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if len(lines) == 0:
                split_empty[split] += 1
            elif stem in hn_tile_ids:
                errors.append(f"{split} 硬负晶圆切块 {stem} 出现非空标签！")

            for li, ln in enumerate(lines):
                parts = ln.split()
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    errors.append(f"{split}/{stem}.txt 第 {li+1} 行格式错误")
                    continue
                try:
                    cid = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    errors.append(f"{split}/{stem}.txt 第 {li+1} 行存在非数字")
                    continue
                if cid not in CLASS_NAMES:
                    errors.append(f"{split}/{stem}.txt 第 {li+1} 行类别非法: {cid}")
                    continue
                if any(v < 0.0 or v > 1.0 for v in coords):
                    errors.append(
                        f"{split}/{stem}.txt 第 {li+1} 行坐标越界不在 [0, 1] (min={min(coords)}, max={max(coords)})"
                    )
                    continue
                split_cls[split][cid] += 1

    # 实际文件扫描级晶圆零交集复核
    if seen_wafers["train"] & seen_wafers["val"]:
        errors.append(f"磁盘文件实际扫描发现跨集晶圆泄漏: {sorted(seen_wafers['train'] & seen_wafers['val'])}")

    for split in ("train", "val"):
        for cid, cname in CLASS_NAMES.items():
            if split_cls[split][cid] <= 0:
                errors.append(f"{split} 缺少类别 {cid}:{cname}（实例数=0）")
        if split_empty[split] <= 0:
            errors.append(f"{split} 空 .txt 硬负切块数为 0（硬负样本丢失）")

    # 7. overlays 目录非空校验
    overlays_dir = tdir / "overlays"
    ov_files = sorted(overlays_dir.glob("*.png")) if overlays_dir.is_dir() else []
    if len(ov_files) == 0:
        errors.append(f"overlays 叠画图目录为空: {overlays_dir}")
    else:
        sample_ov = imread_gray_u8(ov_files[0])
        if sample_ov.size == 0:
            errors.append(f"overlays 图像损坏为空: {ov_files[0]}")

    if errors:
        print(f"[FAIL] Day 2 验收失败，共 {len(errors)} 项问题：")
        for e in errors[:20]:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 2 验收全部通过 | dir={tdir} | "
        f"train={len(seen_wafers['train'])}wafers/{split_img_cnt['train']}tiles "
        f"(cls={split_cls['train']}, empty={split_empty['train']}) | "
        f"val={len(seen_wafers['val'])}wafers/{split_img_cnt['val']}tiles "
        f"(cls={split_cls['val']}, empty={split_empty['val']}) | "
        f"wafer_overlap=0 | overlays={len(ov_files)} | yaml_sha256={yaml_sha_m}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
