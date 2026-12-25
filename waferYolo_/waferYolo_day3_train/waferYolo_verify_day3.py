# -*- coding: utf-8 -*-
"""
waferYolo_verify_day3.py — Day 3 双模型训练自动化验收脚本（写出即冻结指纹，严禁修改）

验收项：
1. 配置锁定校验：hsv_h==0.0、hsv_s==0.0、perspective==0.0，且训练端轻度预处理抗扰已开启并在训练期真实生效。
2. 防作弊双模型隔离校验：yolo11n_seg/best.pt 与 yolo26n_seg/best.pt 均存在、SHA-256 严格不同、
   检测头架构分别为 Segment 与 Segment26（严禁单模型复制冒充）。
3. YAML 指纹透传一致性校验（与上游 Day 2 及磁盘 YAML 一致）。
4. 固定 conf=0.15 实跑两份 best.pt 推理验证集全部切块，逐一硬卡：
   - 总 Recall >= 0.90
   - delam Recall >= 0.90
   - white_bump Recall >= 0.90
   - void Recall >= 0.85
   - 总预测框数 <= 真值框数的 3 倍（防靠乱报刷召回）
5. 支持 --weights-11 / --weights-26 传入裸预训练权重执行反向验证（应明确变红失败）。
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
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 3 双模型训练自动化验收脚本")
    parser.add_argument(
        "--train-dir",
        default=str(_DAY3_DIR / "out" / "baseline"),
        help="待验收的 Day 3 训练输出目录（默认 out/baseline）",
    )
    parser.add_argument("--weights-11", default=None, help="可选覆盖 yolo11n_seg 权重路径（用于反向验证传裸权重）")
    parser.add_argument("--weights-26", default=None, help="可选覆盖 yolo26n_seg 权重路径（用于反向验证传裸权重）")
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
    errors: list[str] = []

    # 1. 锁定增强与抗扰校验
    tcfg = cfg.get("train", {})
    if float(tcfg.get("hsv_h", -1)) != 0.0 or float(tcfg.get("hsv_s", -1)) != 0.0 or float(tcfg.get("perspective", -1)) != 0.0:
        errors.append("waferYolo_day3_config.yaml 未锁定 hsv_h=0.0, hsv_s=0.0, perspective=0.0")
    if not cfg.get("preprocess_perturbation", {}).get("enabled", False):
        errors.append("训练端轻度预处理抗扰未开启")

    # 2. YAML 指纹透传核验
    pre_yaml = Path(manifest.get("preprocess_yaml_path", ""))
    yaml_sha = str(manifest.get("preprocess_yaml_sha256", "")).lower()
    if not pre_yaml.is_file() or compute_file_sha256(pre_yaml) != yaml_sha:
        errors.append("Day 3 manifest 的 preprocess_yaml_sha256 与磁盘 YAML 不一致")

    # 3. 权重隔离与非冒充核验
    w11 = Path(args.weights_11).resolve() if args.weights_11 else (tdir / "yolo11n_seg" / "best.pt")
    w26 = Path(args.weights_26).resolve() if args.weights_26 else (tdir / "yolo26n_seg" / "best.pt")
    if not w11.is_file():
        errors.append(f"缺失 yolo11n_seg 权重: {w11}")
    if not w26.is_file():
        errors.append(f"缺失 yolo26n_seg 权重: {w26}")

    if w11.is_file() and w26.is_file():
        sha11 = compute_file_sha256(w11)
        sha26 = compute_file_sha256(w26)
        if sha11 == sha26:
            errors.append("[防作弊熔断] yolo11n_seg 与 yolo26n_seg 权重 SHA-256 完全相同（禁止复制冒充）！")

    metrics_csv = tdir / "waferYolo_train_metrics.csv"
    if not metrics_csv.is_file() or metrics_csv.stat().st_size == 0:
        errors.append(f"缺少分类指标表: {metrics_csv}")

    up_dir = Path(manifest["upstream_day2_dir"])
    val_img_dir = up_dir / "images" / "val"
    val_lbl_dir = up_dir / "labels" / "val"

    # 4. 固定 conf=0.15 实跑两份权重推理验证集
    eval_summary: dict[str, dict] = {}
    if w11.is_file() and w26.is_file() and val_img_dir.is_dir():
        use_dev = 0 if torch.cuda.is_available() else "cpu"
        for mkey, wpath, expected_head in [
            ("yolo11n_seg", w11, "Segment"),
            ("yolo26n_seg", w26, "Segment26"),
        ]:
            ev = evaluate_model_on_val(
                weights_path=wpath,
                val_images_dir=val_img_dir,
                val_labels_dir=val_lbl_dir,
                conf=0.15,
                iou_match=0.45,
                imgsz=640,
                device=use_dev,
                collect_details=False,
            )
            eval_summary[mkey] = ev
            if ev["head_type"] != expected_head:
                errors.append(f"{mkey} 检测头类型异常: got {ev['head_type']}, expected {expected_head}")

            if ev["total_recall"] < 0.90:
                errors.append(f"{mkey} 总 Recall={ev['total_recall']:.4f} < 0.90")
            if ev["per_class"]["delam"]["recall"] < 0.90:
                errors.append(f"{mkey} delam Recall={ev['per_class']['delam']['recall']:.4f} < 0.90")
            if ev["per_class"]["white_bump"]["recall"] < 0.90:
                errors.append(f"{mkey} white_bump Recall={ev['per_class']['white_bump']['recall']:.4f} < 0.90")
            if ev["per_class"]["void"]["recall"] < 0.85:
                errors.append(f"{mkey} void Recall={ev['per_class']['void']['recall']:.4f} < 0.85")
            if ev["total_pred"] > 3 * ev["total_gt"]:
                errors.append(
                    f"{mkey} 预测数 {ev['total_pred']} 超过真值 {ev['total_gt']} 的 3 倍（{ev['pred_to_gt_ratio']}x）"
                )

            # 核验基线模式下训练抗扰确实被执行过
            if args.weights_11 is None and args.weights_26 is None:
                pstats = manifest.get("models", {}).get(mkey, {}).get("perturbation_stats", {})
                if int(pstats.get("images_perturbed", 0)) <= 0:
                    errors.append(f"{mkey} 训练期抗扰计数为 0，未实际触发轻度预处理抗扰")

    if errors:
        print(f"[FAIL] Day 3 验收失败，共 {len(errors)} 项问题：")
        for e in errors:
            print(f"  - {e}")
        return 1

    parts = []
    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        ev = eval_summary[mkey]
        pc = ev["per_class"]
        parts.append(
            f"{mkey}({ev['head_type']}): R={ev['total_recall']:.4f} P={ev['total_precision']:.4f} "
            f"[void={pc['void']['recall']:.4f}, delam={pc['delam']['recall']:.4f}, wb={pc['white_bump']['recall']:.4f}] "
            f"pred/gt={ev['total_pred']}/{ev['total_gt']}({ev['pred_to_gt_ratio']}x)"
        )
    print(f"[PASS] Day 3 验收全部通过 @conf=0.15 | " + " | ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
