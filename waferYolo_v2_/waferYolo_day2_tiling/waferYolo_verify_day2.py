# -*- coding: utf-8 -*-
"""
waferYolo_verify_day2.py — Day 2 v2 滑窗切块与整片几何契约验收脚本（写出即冻结指纹，严禁修改）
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

from waferYolo_bridge.waferYolo_common import CLASS_NAMES, imread_gray_u8, load_json, load_yaml
from waferYolo_bridge.waferYolo_schema import validate_contract
from waferYolo_bridge.waferYolo_yaml_policy import compute_tiered_yaml_fingerprint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 2 v2 自动化验收脚本")
    parser.add_argument("--tiling-dir", default=str(_DAY2_DIR / "out" / "baseline"), help="待验收目录")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tdir = Path(args.tiling_dir).resolve()
    manifest_p = tdir / "manifest.json"
    ds_yaml_p = tdir / "waferYolo_dataset.yaml"
    if not manifest_p.is_file() or not ds_yaml_p.is_file():
        print(f"[FAIL] 缺少 manifest.json 或 waferYolo_dataset.yaml: {tdir}")
        return 1

    manifest = load_json(manifest_p)
    ds_yaml = load_yaml(ds_yaml_p)
    errors = validate_contract(manifest, "waferYolo_day2_manifest_v2")

    fp = compute_tiered_yaml_fingerprint(manifest["preprocess_yaml_path"])
    if manifest.get("l1_pixel_sha256") != fp.l1_pixel_sha256 or ds_yaml.get("waferYolo_meta", {}).get("l1_pixel_sha256") != fp.l1_pixel_sha256:
        errors.append("Day 2 L1 像素指纹透传不一致")

    train_w = set(manifest.get("train_wafers", []))
    val_w = set(manifest.get("val_wafers", []))
    if train_w & val_w:
        errors.append(f"[泄漏] train 与 val 晶圆有交集: {sorted(train_w & val_w)}")

    w_geoms = manifest.get("wafer_geometries", {})
    for w in train_w | val_w:
        if w not in w_geoms or int(w_geoms[w].get("width", 0)) < 640:
            errors.append(f"wafer_geometries 缺少或非法: {w}")

    hn_tiles = {t["tile_id"] for t in manifest.get("tiles", []) if t.get("is_hard_negative_wafer")}
    split_cls = {"train": {0: 0, 1: 0, 2: 0}, "val": {0: 0, 1: 0, 2: 0}}
    split_empty = {"train": 0, "val": 0}
    seen_w = {"train": set(), "val": set()}

    for split in ("train", "val"):
        img_dir = tdir / "images" / split
        lbl_dir = tdir / "labels" / split
        imgs = sorted(img_dir.glob("*.png"))
        lbls = sorted(lbl_dir.glob("*.txt"))
        if {p.stem for p in imgs} != {p.stem for p in lbls}:
            errors.append(f"{split} 图像与标签文件名未 1:1 对齐")
        for img_p in imgs:
            stem = img_p.stem
            wid = stem.split("_r")[0]
            seen_w[split].add(wid)
            arr = imread_gray_u8(img_p)
            if arr.ndim != 2 or arr.dtype != np.uint8 or arr.shape != (640, 640):
                errors.append(f"{split}/{img_p.name} 非 640x640 单通道 uint8")
            lbl_p = lbl_dir / f"{stem}.txt"
            if not lbl_p.is_file():
                continue
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                split_empty[split] += 1
            elif stem in hn_tiles:
                errors.append(f"{split} 硬负切块 {stem} 出现非空标签")
            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if cid not in CLASS_NAMES or len(coords) < 6 or len(coords) % 2 != 0:
                    errors.append(f"{split}/{stem}.txt 格式非法")
                    continue
                if any(v < 0.0 or v > 1.0 for v in coords):
                    errors.append(f"{split}/{stem}.txt 坐标越界")
                    continue
                split_cls[split][cid] += 1

    if seen_w["train"] & seen_w["val"]:
        errors.append("磁盘文件实测存在晶圆泄漏")
    for split in ("train", "val"):
        for cid in CLASS_NAMES:
            if split_cls[split][cid] <= 0:
                errors.append(f"{split} 缺少类别 {cid}")
        if split_empty[split] <= 0:
            errors.append(f"{split} 空标签硬负丢失")

    ovs = sorted((tdir / "overlays").glob("*.png"))
    if not ovs:
        errors.append("overlays 目录为空")

    if errors:
        print(f"[FAIL] Day 2 v2 验收失败，共 {len(errors)} 项：")
        for e in errors[:20]:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 2 v2 验收全部通过 | train={len(seen_w['train'])}wafers (cls={split_cls['train']}, empty={split_empty['train']}) | "
        f"val={len(seen_w['val'])}wafers (cls={split_cls['val']}, empty={split_empty['val']}) | "
        f"wafer_geometries={len(w_geoms)} | overlays={len(ovs)} | L1_sha={fp.l1_pixel_sha256[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
