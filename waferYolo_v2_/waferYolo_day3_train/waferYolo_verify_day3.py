# -*- coding: utf-8 -*-
"""
waferYolo_verify_day3.py — Day 3 v2 双模型高难考卷验收脚本（写出即冻结指纹，严禁修改）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_DAY3_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY3_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import compute_file_sha256, load_json, load_yaml
from waferYolo_bridge.waferYolo_schema import validate_contract
from waferYolo_bridge.waferYolo_yaml_policy import compute_tiered_yaml_fingerprint
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 3 v2 自动化验收脚本")
    parser.add_argument("--train-dir", default=str(_DAY3_DIR / "out" / "baseline"))
    parser.add_argument("--weights-11", default=None)
    parser.add_argument("--weights-26", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tdir = Path(args.train_dir).resolve()
    manifest_p = tdir / "manifest.json"
    if not manifest_p.is_file():
        print(f"[FAIL] 缺少 Day 3 manifest.json: {manifest_p}")
        return 1

    manifest = load_json(manifest_p)
    cfg = load_yaml(_DAY3_DIR / "waferYolo_day3_config.yaml")
    errors = validate_contract(manifest, "waferYolo_day3_manifest_v2")

    fp = compute_tiered_yaml_fingerprint(manifest["preprocess_yaml_path"])
    if manifest.get("l1_pixel_sha256") != fp.l1_pixel_sha256:
        errors.append("Day 3 L1 指纹不一致")

    tcfg = cfg["train"]
    if float(tcfg["hsv_h"]) != 0.0 or float(tcfg["hsv_s"]) != 0.0 or float(tcfg["perspective"]) != 0.0:
        errors.append("未锁定 hsv_h=0.0, hsv_s=0.0, perspective=0.0")

    w11 = Path(args.weights_11).resolve() if args.weights_11 else (tdir / "yolo11n_seg" / "best.pt")
    w26 = Path(args.weights_26).resolve() if args.weights_26 else (tdir / "yolo26n_seg" / "best.pt")
    if not w11.is_file() or not w26.is_file():
        errors.append("缺失双模型权重文件")
    elif compute_file_sha256(w11) == compute_file_sha256(w26):
        errors.append("[防作弊熔断] 两模型 SHA-256 相同")

    d2_dir = Path(manifest["upstream_day2_dir"])
    d2_m = load_json(d2_dir / "manifest.json")
    tile_tags = {t["tile_id"]: t.get("instance_tags", []) for t in d2_m.get("tiles", [])}
    hn_wafers = {wid for wid, g in d2_m.get("wafer_geometries", {}).items() if g.get("is_hard_negative")}

    ecfg = cfg["eval"]
    min_tot = float(ecfg.get("min_total_recall", 0.88))
    min_cls = ecfg.get("min_class_recall", {"void": 0.80, "delam": 0.88, "white_bump": 0.88})
    max_ratio = float(ecfg.get("max_pred_to_gt_ratio", 3.0))

    summary_parts = []
    if w11.is_file() and w26.is_file():
        use_dev = 0 if torch.cuda.is_available() else "cpu"
        for mkey, wp, exp_head in [("yolo11n_seg", w11, "Segment"), ("yolo26n_seg", w26, "Segment26")]:
            ev = evaluate_model_on_val(
                weights_path=wp,
                val_images_dir=d2_dir / "images" / "val",
                val_labels_dir=d2_dir / "labels" / "val",
                conf=float(ecfg["conf"]),
                iou_match=float(ecfg["iou_match"]),
                imgsz=640,
                device=use_dev,
                tile_tags_by_id=tile_tags,
                hn_wafer_ids=hn_wafers,
            )
            if ev["head_type"] != exp_head:
                errors.append(f"{mkey} head={ev['head_type']} != {exp_head}")
            if ev["total_recall"] < min_tot:
                errors.append(f"{mkey} 总 Recall={ev['total_recall']:.4f} < {min_tot}")
            for cname, thr in min_cls.items():
                if ev["per_class"][cname]["recall"] < float(thr):
                    errors.append(f"{mkey} {cname} Recall={ev['per_class'][cname]['recall']:.4f} < {thr}")
            if ev["pred_to_gt_ratio"] > max_ratio:
                errors.append(f"{mkey} pred/gt={ev['pred_to_gt_ratio']}x > {max_ratio}x")
            pc = ev["per_class"]
            summary_parts.append(
                f"{mkey}: R={ev['total_recall']:.4f} P={ev['total_precision']:.4f} "
                f"[void={pc['void']['recall']:.3f}, delam={pc['delam']['recall']:.3f}, wb={pc['white_bump']['recall']:.3f}] "
                f"weak_R={ev['weak_recall']:.3f} seam_R={ev['cross_seam_recall']:.3f} HN_FP={ev['hard_neg_fp_boxes']}"
            )

    if errors:
        print(f"[FAIL] Day 3 v2 验收失败，共 {len(errors)} 项：")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("[PASS] Day 3 v2 验收全部通过 @conf=0.15 | " + " | ".join(summary_parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
