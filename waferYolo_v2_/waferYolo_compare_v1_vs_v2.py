# -*- coding: utf-8 -*-
r"""
waferYolo_compare_v1_vs_v2.py — 原版 v1 vs 改造版 v2 同卷高难考卷实测对比脚本

核心验证：
1. 绝对只读加载原版 E:\UPM_Yolo\waferYolo_ 的两份模型（yolo11n_seg, yolo26n_seg），
   并与 v2 新训的两份模型放到「同一套 v2 4 路高难度验证晶圆（含弱对比度 + 跨缝 + 4 路异质退化 + 高相似铜框/铜点硬负）」上同台实测！
2. 输出 waferYolo_v1_vs_v2_report.csv 与 waferYolo_v1_vs_v2_report.md，全面量化对比：
   - 总 Recall / Precision / F1 @ conf=0.15
   - 三类 Recall (void / delam / white_bump)
   - 弱对比度缺陷召回 (weak_recall) & 跨 4 路拼缝召回 (cross_seam_recall)
   - 硬负误杀数 (hard_neg_fp_boxes) & 单片误杀 (fp_per_wafer)
   - 整片晶圆去重面积定量收益（未去重瓦片和虚高 % vs 去重整片误差 %）
   - 分级 YAML 策略（L1 红牌 vs L2 黄牌）与三区置信路由人工复判占比
3. 同时核验原版 E:\UPM_Yolo\waferYolo_\ 全部 5 份 baseline_sha256.json 100% 字节未动！
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

_V2_ROOT = Path(__file__).resolve().parent
_V1_ROOT = Path(r"E:\UPM_Yolo\waferYolo_")
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from waferYolo_bridge.waferYolo_common import compute_file_sha256, load_json, verify_baseline_sha256
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def _audit_v1_untouched() -> tuple[bool, list[dict[str, Any]]]:
    v1_baselines = [
        _V1_ROOT / "waferYolo_day1_data" / "out" / "baseline",
        _V1_ROOT / "waferYolo_day2_tiling" / "out" / "baseline",
        _V1_ROOT / "waferYolo_day3_train" / "out" / "baseline",
        _V1_ROOT / "waferYolo_day4_eval" / "out" / "baseline",
        _V1_ROOT / "waferYolo_day5_quant_onnx" / "out" / "baseline",
    ]
    rows = []
    all_ok = True
    for bdir in v1_baselines:
        ok, errs = verify_baseline_sha256(bdir)
        sha = compute_file_sha256(bdir / "baseline_sha256.json") if (bdir / "baseline_sha256.json").is_file() else "MISSING"
        rows.append({
            "module": bdir.relative_to(_V1_ROOT).as_posix(),
            "intact": ok,
            "sha256": sha,
            "errors": errs,
        })
        if not ok:
            all_ok = False
    return all_ok, rows


def main() -> int:
    d2_dir = _V2_ROOT / "waferYolo_day2_tiling" / "out" / "baseline"
    d2_m = load_json(d2_dir / "manifest.json")
    d4_triage = load_json(_V2_ROOT / "waferYolo_day4_eval" / "out" / "baseline" / "waferYolo_triage_policy.json")
    d5_parity = load_json(_V2_ROOT / "waferYolo_day5_quant_onnx" / "out" / "baseline" / "waferYolo_onnx_vs_pt.json")

    tile_tags = {t["tile_id"]: t.get("instance_tags", []) for t in d2_m["tiles"]}
    hn_wafers = {wid for wid, g in d2_m["wafer_geometries"].items() if g.get("is_hard_negative")}
    val_img_dir = d2_dir / "images" / "val"
    val_lbl_dir = d2_dir / "labels" / "val"
    use_dev = 0 if torch.cuda.is_available() else "cpu"

    candidates = [
        ("v1_orig", "yolo11n_seg", _V1_ROOT / "waferYolo_day3_train" / "out" / "baseline" / "yolo11n_seg" / "best.pt"),
        ("v2_refactor", "yolo11n_seg", _V2_ROOT / "waferYolo_day3_train" / "out" / "baseline" / "yolo11n_seg" / "best.pt"),
        ("v1_orig", "yolo26n_seg", _V1_ROOT / "waferYolo_day3_train" / "out" / "baseline" / "yolo26n_seg" / "best.pt"),
        ("v2_refactor", "yolo26n_seg", _V2_ROOT / "waferYolo_day3_train" / "out" / "baseline" / "yolo26n_seg" / "best.pt"),
    ]

    rows: list[dict[str, Any]] = []
    for ver, mkey, wpath in candidates:
        ev = evaluate_model_on_val(
            weights_path=wpath,
            val_images_dir=val_img_dir,
            val_labels_dir=val_lbl_dir,
            conf=0.15,
            iou_match=0.45,
            imgsz=640,
            device=use_dev,
            tile_tags_by_id=tile_tags,
            hn_wafer_ids=hn_wafers,
        )
        pc = ev["per_class"]
        row = {
            "version": ver,
            "model": mkey,
            "head_type": ev["head_type"],
            "conf": 0.15,
            "total_recall": ev["total_recall"],
            "total_precision": ev["total_precision"],
            "total_f1": ev["total_f1"],
            "void_recall": pc["void"]["recall"],
            "delam_recall": pc["delam"]["recall"],
            "white_bump_recall": pc["white_bump"]["recall"],
            "weak_recall": ev["weak_recall"],
            "cross_seam_recall": ev["cross_seam_recall"],
            "total_fp": ev["total_fp"],
            "total_fn": ev["total_fn"],
            "hard_neg_fp_boxes": ev["hard_neg_fp_boxes"],
            "fp_per_wafer": ev["fp_per_wafer"],
            "hn_fp_per_hn_wafer": ev["hn_fp_per_hn_wafer"],
            "pred_to_gt_ratio": ev["pred_to_gt_ratio"],
            "avg_infer_ms": ev["avg_infer_ms"],
        }
        rows.append(row)
        print(
            f"[V1 vs V2 | {ver:11s} | {mkey}] R={row['total_recall']:.4f} P={row['total_precision']:.4f} F1={row['total_f1']:.4f} | "
            f"void={row['void_recall']:.3f} delam={row['delam_recall']:.3f} wb={row['white_bump_recall']:.3f} | "
            f"weak_R={row['weak_recall']:.3f} seam_R={row['cross_seam_recall']:.3f} | "
            f"FP={row['total_fp']} HN_FP={row['hard_neg_fp_boxes']} FP/Wafer={row['fp_per_wafer']}"
        )

    csv_out = _V2_ROOT / "waferYolo_v1_vs_v2_report.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    v1_intact, v1_audit = _audit_v1_untouched()

    # 生成可读 Markdown 对比报告
    md_lines = [
        "# 原版 `waferYolo_` (v1) vs 改造版 `waferYolo_v2_` (v2) 同卷高难考卷实测对比报告",
        "",
        f"- 生成时间：`{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- 统一考卷：`waferYolo_v2_` 4 路真实 C++ `v2.5` 拼接验证集（9 片晶圆 / 81 切块，含 43 个弱对比度微缺陷、76 个跨拼缝实例、21 个纯硬负空块）",
        f"- 原版目录 `E:\\UPM_Yolo\\waferYolo_\\` 零改动核验：**{'100% 全部完好未动' if v1_intact else '发现异常'}**",
        "",
        "## 一、同台实测指标对比（固定 `conf=0.15`）",
        "",
        "| 版本 | 模型 | 总 Recall | 总 Precision | F1 | `void` R | `delam` R | `white_bump` R | 弱缺陷 Recall | 跨拼缝 Recall | 总 FP | 硬负误杀 HN_FP | 单片误杀 FP/Wafer |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['version']}` | `{r['model']}` | {r['total_recall']:.4f} | {r['total_precision']:.4f} | {r['total_f1']:.4f} | "
            f"{r['void_recall']:.4f} | {r['delam_recall']:.4f} | {r['white_bump_recall']:.4f} | "
            f"**{r['weak_recall']:.4f}** | **{r['cross_seam_recall']:.4f}** | {r['total_fp']} | **{r['hard_neg_fp_boxes']}** | {r['fp_per_wafer']} |"
        )

    md_lines.extend([
        "",
        "## 二、v2 新增产线级工程能力实测数据",
        "",
        "### 1. 整片晶圆级坐标拼回与去重面积定量（消除滑窗重叠重复计面积）",
        "| 模型 | 整片真值面积 (µm²) | 未去重瓦片和 (µm²) | v2 整片去重面积 (µm²) | 未去重虚高幅度 | 未去重误差 vs GT | v2 去重误差 vs GT |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mk in ("yolo11n_seg", "yolo26n_seg"):
        wq = d5_parity["summary"][mk]["wafer_level_quant"]
        md_lines.append(
            f"| `{mk}` | {wq['sum_gt_wafer_area_um2']:.0f} | {wq['sum_naive_tile_sum_um2']:.0f} | "
            f"**{wq['sum_dedup_wafer_area_um2']:.0f}** | +{wq['naive_overcount_inflation_pct']:.1f}% | "
            f"{wq['naive_vs_gt_err_pct']:.2f}% | **{wq['dedup_vs_gt_err_pct']:.2f}%** |"
        )

    md_lines.extend([
        "",
        "### 2. 三区置信路由工作量评估（`PASS < 0.15` / `REVIEW [0.15, 0.50)` / `REJECT >= 0.50`）",
        "| 模型 | 自动放行 PASS | 灰区人工复判 REVIEW | 自动拦截 REJECT | PASS 区漏检逃逸块 | 人工复判占比 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mk in ("yolo11n_seg", "yolo26n_seg"):
        tl = d4_triage["models"][mk]["tile_level"]
        c = tl["counts"]
        md_lines.append(
            f"| `{mk}` | {c['PASS']} ({tl['ratios_pct']['PASS']}%) | {c['REVIEW']} ({tl['ratios_pct']['REVIEW']}%) | "
            f"{c['REJECT']} ({tl['ratios_pct']['REJECT']}%) | {tl['pass_escape_tiles']} | **{tl['human_review_workload_pct']}%** |"
        )

    md_lines.extend([
        "",
        "## 三、原版 `E:\\UPM_Yolo\\waferYolo_\\` 五份冻结基线指纹完整性审计",
        "",
        "| 原版模块 | 完整性 | `baseline_sha256.json` SHA-256 |",
        "| :--- | :---: | :--- |",
    ])
    for a in v1_audit:
        md_lines.append(f"| `{a['module']}` | {'PASS (未动)' if a['intact'] else 'FAIL'} | `{a['sha256']}` |")

    md_out = _V2_ROOT / "waferYolo_v1_vs_v2_report.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[V1 vs V2] 对比报告已写出: {csv_out} & {md_out} | 原版零改动审计={v1_intact}")
    if not v1_intact:
        print("[FAIL] 检测到原版基线发生改动！")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
