# -*- coding: utf-8 -*-
r"""
waferYolo_p1_ood_eval.py — P1 声学物理域随机化双模型训练 + 160 片 OOD 盲测压力对比与统计学 95% 置信区间评测

全流程（全部写入独立 exp_p1_phys / exp_p1_ood_stress，绝不修改任何冻结基线）：
1. 摸底评测冻结 v2 baseline 双模型（yolo11n_seg / yolo26n_seg）在 160 片 OOD 压力集（1,440 切块，50 纯良品）
   的 4 大极端工况分桶表现（含 Wilson 95% 置信区间、水气泡误杀数、min_area_px=100 滤网后纯良品误杀率）。
2. 热启动微调训练 exp_p1_phys 双模型（从 v2 baseline best.pt 起训，lr0=0.003，25 epochs，103 片多元训练集，
   锁定 hsv_h=0/hsv_s=0/perspective=0 + 强化域漂移抗扰）。
3. 同卷评测 exp_p1_phys 双模型：
   - 考卷 A：160 片未见 OOD 盲测压力大卷（4 大工况逐项对比 v2 baseline vs exp_p1_phys）
   - 考卷 B：原版 v2 9 片 4 路验证集（确认零回归！）
4. 按 P0 规格（--yolo26-nms-align --min-area-px 100 --ssot-strict）导出 exp_p1_phys 双 ONNX 并验证。
5. 输出完整实测对比报告：waferYolo_p1_ood_report.md 与 waferYolo_p1_ood_report.json。
"""

from __future__ import annotations

import argparse
import gc
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

_V2_ROOT = Path(__file__).resolve().parent
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    compute_file_sha256,
    load_json,
    load_yaml,
    save_json,
)
from waferYolo_bridge.waferYolo_schema import assert_contract, extract_yaml_lineage
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val
from waferYolo_day3_train.waferYolo_train_dual import build_perturb_trainer_class


def wilson_ci_95(k: int, n: int) -> tuple[float, float, float]:
    """计算二项比例 k/n 的 Wilson 95% 置信区间（小样本与边界 0%/100% 依然准确）。"""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _box_iou_xyxy(a: list[float], b: list[float]) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def eval_on_ood_stress(
    weights_path: Path,
    d2_ood_dir: Path,
    conf: float = 0.15,
    iou_match: float = 0.45,
    min_area_px: int = 100,
    batch_size: int = 16,
) -> dict[str, Any]:
    """
    在 160 片（1,440 切块）OOD 盲测压力集上执行批量 GPU 评测，输出：
    - 全局与 4 大 OOD 工况分桶 Recall / Precision / F1 / 弱缺陷 Recall / 跨缝 Recall
    - 50 片纯良品硬负的整片误杀率（原始 vs min_area_px=100 滤网后）与 Wilson 95% 置信区间
    - 专门统计水耦合微气泡（water_bubble）误杀次数
    """
    d2_m = load_json(d2_ood_dir / "manifest.json")
    wafer_geoms = d2_m["wafer_geometries"]
    tiles_by_id = {t["tile_id"]: t for t in d2_m["tiles"]}
    val_img_dir = d2_ood_dir / "images" / "val"
    val_lbl_dir = d2_ood_dir / "labels" / "val"
    img_paths = sorted(val_img_dir.glob("*.png"))

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))

    # 分桶统计结构
    def _empty_bucket() -> dict[str, Any]:
        return {
            "gt": 0, "tp": 0, "fp": 0, "fn": 0,
            "weak_gt": 0, "weak_tp": 0,
            "seam_gt": 0, "seam_tp": 0,
            "bubble_fp": 0,
            "hn_tiles": 0, "hn_fp_boxes": 0,
            "cls_gt": {0: 0, 1: 0, 2: 0}, "cls_tp": {0: 0, 1: 0, 2: 0},
        }

    overall = _empty_bucket()
    by_scenario: dict[str, dict[str, Any]] = {}

    # 跟踪每片纯良品在整片坐标下的误报掩膜（对比滤波前 vs min_area_px=100 滤波后）
    hn_wafer_masks: dict[str, np.ndarray] = {}
    hn_wafer_scenario: dict[str, str] = {}
    for wid, g in wafer_geoms.items():
        if g.get("is_hard_negative"):
            hn_wafer_masks[wid] = np.zeros((int(g["height"]), int(g["width"])), dtype=bool)
            hn_wafer_scenario[wid] = g.get("scenario", "unknown")

    t0 = time.perf_counter()
    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=640,
            conf=conf,
            iou=0.70,
            device=device,
            verbose=False,
        )
        for img_p, res in zip(chunk, results):
            tid = img_p.stem
            tmeta = tiles_by_id[tid]
            wid = tmeta["wafer_id"]
            sc = tmeta["scenario"]
            tx0, ty0 = int(tmeta["origin_xy"][0]), int(tmeta["origin_xy"][1])
            ginfo = wafer_geoms[wid]
            is_hn_wafer = bool(ginfo.get("is_hard_negative", False))
            inst_tags = tmeta.get("instance_tags", [])
            bkt = by_scenario.setdefault(sc, _empty_bucket())

            # 读取 GT boxes (640x640 像素坐标)
            lbl_txt = (val_lbl_dir / f"{tid}.txt").read_text(encoding="utf-8").strip()
            gt_items: list[dict[str, Any]] = []
            if lbl_txt:
                for idx_l, ln in enumerate(lbl_txt.splitlines()):
                    ps = ln.strip().split()
                    if len(ps) < 7:
                        continue
                    cid = int(ps[0])
                    coords = np.array([float(x) for x in ps[1:]], dtype=np.float32).reshape(-1, 2) * 640.0
                    tag = inst_tags[idx_l] if idx_l < len(inst_tags) else {}
                    gt_items.append({
                        "cid": cid,
                        "bbox": [float(coords[:, 0].min()), float(coords[:, 1].min()), float(coords[:, 0].max()), float(coords[:, 1].max())],
                        "weak": bool(tag.get("is_weak_defect", False)),
                        "seam": bool(tag.get("is_cross_seam", False)),
                        "matched": False,
                    })

            if is_hn_wafer:
                overall["hn_tiles"] += 1
                bkt["hn_tiles"] += 1

            # 提取该切块内的水耦合微气泡全局框，转到切块局部坐标用于精确定位水气泡误杀
            bubble_local_boxes: list[list[float]] = []
            for d in ginfo.get("distractors", []):
                if d.get("type") == "water_bubble":
                    bx0, by0, bx1, by1 = d["bbox"]
                    if bx1 > tx0 and bx0 < tx0 + 640 and by1 > ty0 and by0 < ty0 + 640:
                        bubble_local_boxes.append([bx0 - tx0, by0 - ty0, bx1 - tx0, by1 - ty0])

            preds: list[tuple[int, float, list[float]]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                b_xyxy = res.boxes.xyxy.detach().cpu().numpy()
                b_cls = res.boxes.cls.detach().cpu().numpy().astype(int)
                b_conf = res.boxes.conf.detach().cpu().numpy()
                order = np.argsort(-b_conf)
                for oi in order:
                    preds.append((int(b_cls[oi]), float(b_conf[oi]), [float(v) for v in b_xyxy[oi]]))

                # 若是纯良品硬负晶圆，拼回全局掩膜用于统计整片滤波前/后误杀率
                if is_hn_wafer and res.masks is not None and len(res.masks.data) > 0:
                    m_union = (res.masks.data.detach().cpu().numpy() > 0.5).any(axis=0)
                    canvas = hn_wafer_masks[wid]
                    lh = min(640, canvas.shape[0] - ty0)
                    lw = min(640, canvas.shape[1] - tx0)
                    if lh > 0 and lw > 0:
                        canvas[ty0 : ty0 + lh, tx0 : tx0 + lw] |= m_union[:lh, :lw]

            for pcid, _pconf, pbox in preds:
                best_iou, best_gi = 0.0, -1
                for gi, g in enumerate(gt_items):
                    if g["matched"] or g["cid"] != pcid:
                        continue
                    iou = _box_iou_xyxy(pbox, g["bbox"])
                    if iou >= iou_match and iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_gi >= 0:
                    gt_items[best_gi]["matched"] = True
                    for acc in (overall, bkt):
                        acc["tp"] += 1
                        acc["cls_tp"][pcid] += 1
                        if gt_items[best_gi]["weak"]:
                            acc["weak_tp"] += 1
                        if gt_items[best_gi]["seam"]:
                            acc["seam_tp"] += 1
                else:
                    is_bubble_fp = any(_box_iou_xyxy(pbox, bb) > 0.05 for bb in bubble_local_boxes)
                    for acc in (overall, bkt):
                        acc["fp"] += 1
                        if is_hn_wafer:
                            acc["hn_fp_boxes"] += 1
                        if is_bubble_fp:
                            acc["bubble_fp"] += 1

            for g in gt_items:
                for acc in (overall, bkt):
                    acc["gt"] += 1
                    acc["cls_gt"][g["cid"]] += 1
                    if g["weak"]:
                        acc["weak_gt"] += 1
                    if g["seam"]:
                        acc["seam_gt"] += 1
                    if not g["matched"]:
                        acc["fn"] += 1

    elapsed_s = time.perf_counter() - t0

    # 统计 50 片纯良品硬负晶圆在整片级别的误杀率（原始 vs min_area_px=100 滤网后）
    n_hn_wafers = len(hn_wafer_masks)
    hn_raw_fp_wafers = 0
    hn_filt_fp_wafers = 0
    hn_raw_px_list: list[int] = []
    hn_filt_px_list: list[int] = []
    for wid, mask in hn_wafer_masks.items():
        raw_px = int(mask.sum())
        if raw_px > 0:
            hn_raw_fp_wafers += 1
            hn_raw_px_list.append(raw_px)
        # 应用物理最小面积滤网 min_area_px
        filt_px = 0
        if raw_px > 0:
            n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for k in range(1, n_cc):
                a_k = int(stats_cc[k, cv2.CC_STAT_AREA])
                if a_k >= min_area_px:
                    filt_px += a_k
        if filt_px > 0:
            hn_filt_fp_wafers += 1
            hn_filt_px_list.append(filt_px)

    def _summarize(b: dict[str, Any]) -> dict[str, Any]:
        r_p, r_lo, r_hi = wilson_ci_95(b["tp"], b["gt"])
        p_p, p_lo, p_hi = wilson_ci_95(b["tp"], b["tp"] + b["fp"])
        f1 = round(2 * r_p * p_p / max(1e-9, r_p + p_p), 4)
        wr, wr_lo, wr_hi = wilson_ci_95(b["weak_tp"], b["weak_gt"])
        sr, _, _ = wilson_ci_95(b["seam_tp"], b["seam_gt"])
        return {
            "gt": b["gt"], "tp": b["tp"], "fp": b["fp"], "fn": b["fn"],
            "recall": r_p, "recall_ci95": [r_lo, r_hi],
            "precision": p_p, "precision_ci95": [p_lo, p_hi],
            "f1": f1,
            "void_recall": round(b["cls_tp"][0] / max(1, b["cls_gt"][0]), 4),
            "delam_recall": round(b["cls_tp"][1] / max(1, b["cls_gt"][1]), 4),
            "white_bump_recall": round(b["cls_tp"][2] / max(1, b["cls_gt"][2]), 4),
            "weak_recall": wr, "weak_ci95": [wr_lo, wr_hi], "weak_tp_gt": f"{b['weak_tp']}/{b['weak_gt']}",
            "cross_seam_recall": sr,
            "hn_fp_boxes": b["hn_fp_boxes"],
            "bubble_fp": b["bubble_fp"],
        }

    ok_raw_r, ok_raw_lo, ok_raw_hi = wilson_ci_95(hn_raw_fp_wafers, n_hn_wafers)
    ok_flt_r, ok_flt_lo, ok_flt_hi = wilson_ci_95(hn_filt_fp_wafers, n_hn_wafers)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "weights": str(weights_path),
        "conf": conf,
        "tiles_evaluated": len(img_paths),
        "wafers_evaluated": len(wafer_geoms),
        "hn_wafers_count": n_hn_wafers,
        "elapsed_sec": round(elapsed_s, 2),
        "overall": _summarize(overall),
        "by_scenario": {k: _summarize(v) for k, v in sorted(by_scenario.items())},
        "wafer_overkill_50hn": {
            "raw_fp_wafers": f"{hn_raw_fp_wafers}/{n_hn_wafers}",
            "raw_overkill_rate": ok_raw_r,
            "raw_overkill_ci95": [ok_raw_lo, ok_raw_hi],
            "filtered_min_area_px": min_area_px,
            "filtered_fp_wafers": f"{hn_filt_fp_wafers}/{n_hn_wafers}",
            "filtered_overkill_rate": ok_flt_r,
            "filtered_overkill_ci95": [ok_flt_lo, ok_flt_hi],
            "filtered_clean_pass_rate": round(1.0 - ok_flt_r, 4),
        },
    }


def finetune_exp_p1_phys(epochs: int = 25, lr0: float = 0.003) -> dict[str, Any]:
    """在 103 片多元物理训练集（out/exp_p1_phys）上从 v2 baseline best.pt 热启动微调双模型。"""
    d2_dir = _V2_ROOT / "waferYolo_day2_tiling" / "out" / "exp_p1_phys"
    d2_m = load_json(d2_dir / "manifest.json")
    assert_contract(d2_m, "waferYolo_day2_manifest_v2")
    lineage = extract_yaml_lineage(d2_m)
    ds_yaml = d2_dir / d2_m["dataset_yaml_relpath"]

    cfg_d3 = load_yaml(_V2_ROOT / "waferYolo_day3_train" / "waferYolo_day3_config.yaml")
    out_d3_dir = _V2_ROOT / "waferYolo_day3_train" / "out" / "exp_p1_phys"
    if out_d3_dir.exists():
        shutil.rmtree(out_d3_dir)
    out_d3_dir.mkdir(parents=True, exist_ok=True)

    tile_tags_by_id = {t["tile_id"]: t.get("instance_tags", []) for t in d2_m.get("tiles", [])}
    hn_wafers = {wid for wid, g in d2_m.get("wafer_geometries", {}).items() if g.get("is_hard_negative")}

    train_records: dict[str, Any] = {}
    in_domain_val: dict[str, Any] = {}

    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        base_pt = _V2_ROOT / "waferYolo_day3_train" / "out" / "baseline" / mkey / "best.pt"
        model_dir = out_d3_dir / mkey
        model_dir.mkdir(parents=True, exist_ok=True)

        perturb_stats = {"batches_seen": 0, "images_perturbed": 0}
        trainer_cls = build_perturb_trainer_class(cfg_d3["preprocess_perturbation"], perturb_stats)
        overrides = {
            "task": "segment",
            "mode": "train",
            "model": str(base_pt),
            "data": str(ds_yaml),
            "project": str(model_dir),
            "name": "train_run",
            "exist_ok": True,
            "imgsz": 640,
            "epochs": epochs,
            "batch": int(cfg_d3["train"]["batch"]),
            "lr0": lr0,
            "lrf": 0.05,
            "warmup_epochs": 2.0,
            "device": "0" if torch.cuda.is_available() else "cpu",
            "workers": 0,
            "seed": 20265555,
            "deterministic": True,
            "patience": 20,
            "amp": True,
            "cache": False,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.18,
            "perspective": 0.0,
            "degrees": 15.0,
            "translate": 0.10,
            "scale": 0.30,
            "shear": 0.0,
            "flipud": 0.5,
            "fliplr": 0.5,
            "mosaic": 0.5,
            "close_mosaic": 6,
            "plots": True,
            "verbose": False,
        }

        print(f"[P1 Train] 热启动微调 {mkey} | init={base_pt.name} | epochs={epochs} | lr0={lr0} | train=103片(927块)")
        t0 = time.perf_counter()
        trainer = trainer_cls(overrides=overrides)
        trainer.train()
        elapsed_sec = time.perf_counter() - t0

        # 清理 .cache 副作用
        for cf in (d2_dir / "labels").glob("*.cache"):
            try:
                cf.unlink()
            except OSError:
                pass

        src_best = model_dir / "train_run" / "weights" / "best.pt"
        if not src_best.is_file():
            src_best = model_dir / "train_run" / "weights" / "last.pt"
        dst_best = model_dir / "best.pt"
        shutil.copy2(src_best, dst_best)

        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        train_records[mkey] = {
            "model_key": mkey,
            "init_weights": str(base_pt),
            "best_pt_relpath": f"{mkey}/best.pt",
            "best_pt_sha256": compute_file_sha256(dst_best),
            "train_elapsed_sec": round(elapsed_sec, 2),
            "epochs": epochs,
            "lr0": lr0,
            "perturbation_stats": perturb_stats,
        }

        # 在原 v2 9 片验证集上复验（确认零回归）
        ev = evaluate_model_on_val(
            weights_path=dst_best,
            val_images_dir=d2_dir / "images" / "val",
            val_labels_dir=d2_dir / "labels" / "val",
            conf=0.15,
            iou_match=0.45,
            imgsz=640,
            device=0 if torch.cuda.is_available() else "cpu",
            collect_details=False,
            tile_tags_by_id=tile_tags_by_id,
            hn_wafer_ids=hn_wafers,
        )
        in_domain_val[mkey] = ev
        print(
            f"[P1 In-Domain Val | {mkey}] R={ev['total_recall']:.4f} P={ev['total_precision']:.4f} F1={ev['total_f1']:.4f} | "
            f"weak_R={ev['weak_recall']:.4f} seam_R={ev['cross_seam_recall']:.4f} HN_FP={ev['hard_neg_fp_boxes']} | elapsed={elapsed_sec:.1f}s"
        )

    manifest = {
        "schema": "waferYolo_day3_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": "exp_p1_phys",
        "config_path": str(_V2_ROOT / "waferYolo_day3_train" / "waferYolo_day3_config.yaml"),
        "upstream_day2_dir": str(d2_dir),
        "pixel_size_um": 6.0,
        **lineage,
        "locked_augmentations": {"hsv_h": 0.0, "hsv_s": 0.0, "perspective": 0.0},
        "preprocess_perturbation": cfg_d3["preprocess_perturbation"],
        "models": train_records,
        "val_eval_at_015": in_domain_val,
    }
    assert_contract(manifest, "waferYolo_day3_manifest_v2")
    save_json(out_d3_dir / "manifest.json", manifest)
    return {"train_records": train_records, "in_domain_val": in_domain_val}


def export_exp_p1_onnx() -> dict[str, Any]:
    """按 P0 规格导出 exp_p1_phys 对齐 ONNX 并用冻结 verify_day5 校验。"""
    exp_d5 = _V2_ROOT / "waferYolo_day5_quant_onnx" / "out" / "exp_p1_phys"
    if exp_d5.exists():
        shutil.rmtree(exp_d5)
    cmd = [
        sys.executable, "-B",
        str(_V2_ROOT / "waferYolo_day5_quant_onnx" / "waferYolo_quant_onnx.py"),
        "--upstream-day3", str(_V2_ROOT / "waferYolo_day3_train" / "out" / "exp_p1_phys"),
        "--exp", "exp_p1_phys",
        "--yolo26-nms-align",
        "--min-area-px", "100",
        "--ssot-strict",
        "--allow-step-override",
        "--override-reason", "P1_phys_dr_synth_6um_over_default_10um_yaml",
    ]
    p = subprocess.run(cmd, cwd=str(_V2_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"exp_p1_phys Day 5 导出失败:\n{p.stdout}\n{p.stderr}")

    ver = subprocess.run(
        [sys.executable, "-B", str(_V2_ROOT / "waferYolo_day5_quant_onnx" / "waferYolo_verify_day5.py"), "--day5-dir", str(exp_d5)],
        cwd=str(_V2_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if ver.returncode != 0:
        raise RuntimeError(f"verify_day5 对 exp_p1_phys 验收失败:\n{ver.stdout}\n{ver.stderr}")

    ovp = load_json(exp_d5 / "waferYolo_onnx_vs_pt.json")
    return {"verify_stdout": ver.stdout.strip(), "summary": ovp["summary"]}


def write_p1_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# waferYolo_v2_ P1 声学物理正演与 160 片 OOD 盲测压力评估报告",
        "",
        f"- 生成时间：`{report['generated_at']}`",
        "- 盲测大卷：`exp_p1_ood_stress`（**160 片 / 1,440 切块**：110 片缺陷 + **50 片纯良品硬负**，覆盖 4 大未见极端工况，与训练零重叠）",
        "- 训练实验轨：`exp_p1_phys`（原 v2 39 片 train + 64 片物理域随机化 = **103 片 / 927 切块**，从 v2 基线热启动微调 25 epochs，零改动原版基线）",
        "",
        "## 一、160 片 OOD 盲测大卷总评（`@conf=0.15`, `iou=0.45`, 含 Wilson 95% 置信区间）",
        "| 版本 | 模型 | 总 Recall [95% CI] | 总 Precision | F1 | 弱缺陷 R [95% CI] | 水气泡误杀 | 50纯良品过杀（原始） | 50纯良品过杀（100px滤网）[95% CI] |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ver_tag, key in (("`v2_baseline`", "baseline_ood"), ("**`exp_p1_phys`**", "p1_ood")):
        for mk in ("yolo11n_seg", "yolo26n_seg"):
            res = report[key][mk]
            ov = res["overall"]
            ok = res["wafer_overkill_50hn"]
            r_str = f"{ov['recall']:.4f} [{ov['recall_ci95'][0]:.3f},{ov['recall_ci95'][1]:.3f}]"
            w_str = f"{ov['weak_recall']:.4f} [{ov['weak_ci95'][0]:.3f},{ov['weak_ci95'][1]:.3f}]"
            ok_raw = f"{ok['raw_fp_wafers']} ({ok['raw_overkill_rate']*100:.1f}%)"
            ok_flt = f"{ok['filtered_fp_wafers']} ({ok['filtered_overkill_rate']*100:.1f}%) [{ok['filtered_overkill_ci95'][0]*100:.1f}%,{ok['filtered_overkill_ci95'][1]*100:.1f}%]"
            lines.append(
                f"| {ver_tag} | `{mk}` | {r_str} | {ov['precision']:.4f} | {ov['f1']:.4f} | "
                f"{w_str} | {ov['bubble_fp']} | {ok_raw} | {ok_flt} |"
            )

    lines.extend([
        "",
        "## 二、4 大 OOD 极端工况分桶拆解（`v2_baseline` vs `exp_p1_phys`）",
        "| 极端工况分组 | 模型 | Baseline R / P / F1 | P1 R / P / F1 | Baseline 弱缺陷 R → P1 | Baseline 水气泡误杀 → P1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    scenarios = sorted(report["baseline_ood"]["yolo26n_seg"]["by_scenario"].keys())
    for sc in scenarios:
        for mk in ("yolo11n_seg", "yolo26n_seg"):
            sb = report["baseline_ood"][mk]["by_scenario"][sc]
            sp = report["p1_ood"][mk]["by_scenario"][sc]
            lines.append(
                f"| `{sc}` | `{mk}` | {sb['recall']:.4f} / {sb['precision']:.4f} / {sb['f1']:.4f} | "
                f"**{sp['recall']:.4f} / {sp['precision']:.4f} / {sp['f1']:.4f}** | "
                f"{sb['weak_recall']:.4f} → **{sp['weak_recall']:.4f}** | "
                f"{sb['bubble_fp']} → **{sp['bubble_fp']}** |"
            )

    lines.extend([
        "",
        "## 三、原版 v2 9 片验证集零回归复验（`@conf=0.15`）",
        "| 模型 | v2 Baseline (R / P / weak_R / HN_FP) | exp_p1_phys (R / P / weak_R / HN_FP) | P0 对齐 ONNX 误差 & 类别一致 |",
        "| :--- | :---: | :---: | :---: |",
    ])
    v2_d3_base = load_json(_V2_ROOT / "waferYolo_day3_train" / "out" / "baseline" / "manifest.json")["val_eval_at_015"]
    for mk in ("yolo11n_seg", "yolo26n_seg"):
        vb = v2_d3_base[mk]
        vp = report["p1_train"]["in_domain_val"][mk]
        ox = report["p1_onnx"]["summary"][mk]
        lines.append(
            f"| `{mk}` | {vb['total_recall']:.4f} / {vb['total_precision']:.4f} / {vb['weak_recall']:.4f} / {vb['hard_neg_fp_boxes']} | "
            f"**{vp['total_recall']:.4f} / {vp['total_precision']:.4f} / {vp['weak_recall']:.4f} / {vp['hard_neg_fp_boxes']}** | "
            f"err={ox['total_area_err_pct']:.4f}%, cls={ox['class_set_match_count']}/{ox['defective_tiles_evaluated']}, "
            f"整片去重误差={ox['wafer_level_quant']['dedup_vs_gt_err_pct']:.2f}% |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P1 160 片 OOD 盲测摸底 + exp_p1_phys 双模型微调与同卷对比")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr0", type=float, default=0.003)
    args = parser.parse_args(argv)

    d2_ood_dir = _V2_ROOT / "waferYolo_day2_tiling" / "out" / "exp_p1_ood_stress"
    if not (d2_ood_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"请先运行 waferYolo_physics_synth.py 生成 OOD 压力集: {d2_ood_dir}")

    print("=== [P1 Eval 1/4] 摸底评测冻结 v2 baseline 双模型在 160 片 OOD 盲测大卷的表现 ===")
    baseline_ood: dict[str, Any] = {}
    for mk in ("yolo11n_seg", "yolo26n_seg"):
        w = _V2_ROOT / "waferYolo_day3_train" / "out" / "baseline" / mk / "best.pt"
        res = eval_on_ood_stress(w, d2_ood_dir, conf=0.15, min_area_px=100)
        baseline_ood[mk] = res
        ov, ok = res["overall"], res["wafer_overkill_50hn"]
        print(
            f"  [BASE OOD | {mk}] R={ov['recall']:.4f} P={ov['precision']:.4f} F1={ov['f1']:.4f} | "
            f"weak_R={ov['weak_recall']:.4f} bubble_FP={ov['bubble_fp']} | "
            f"50HN overkill raw={ok['raw_fp_wafers']} -> filt100={ok['filtered_fp_wafers']}"
        )

    print("=== [P1 Eval 2/4] GPU 双模型热启动微调 exp_p1_phys ===")
    p1_train = finetune_exp_p1_phys(epochs=args.epochs, lr0=args.lr0)

    print("=== [P1 Eval 3/4] 同卷复测 exp_p1_phys 双模型在 160 片 OOD 盲测大卷的表现 ===")
    p1_ood: dict[str, Any] = {}
    for mk in ("yolo11n_seg", "yolo26n_seg"):
        w = _V2_ROOT / "waferYolo_day3_train" / "out" / "exp_p1_phys" / mk / "best.pt"
        res = eval_on_ood_stress(w, d2_ood_dir, conf=0.15, min_area_px=100)
        p1_ood[mk] = res
        ov, ok = res["overall"], res["wafer_overkill_50hn"]
        print(
            f"  [P1   OOD | {mk}] R={ov['recall']:.4f} P={ov['precision']:.4f} F1={ov['f1']:.4f} | "
            f"weak_R={ov['weak_recall']:.4f} bubble_FP={ov['bubble_fp']} | "
            f"50HN overkill raw={ok['raw_fp_wafers']} -> filt100={ok['filtered_fp_wafers']}"
        )

    print("=== [P1 Eval 4/4] 按 P0 规格导出 exp_p1_phys 双 ONNX 并生成对比报告 ===")
    p1_onnx = export_exp_p1_onnx()
    print("  verify_day5:", p1_onnx["verify_stdout"])

    report = {
        "schema": "waferYolo_p1_ood_report_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_ood": baseline_ood,
        "p1_train": p1_train,
        "p1_ood": p1_ood,
        "p1_onnx": p1_onnx,
    }
    save_json(_V2_ROOT / "waferYolo_p1_ood_report.json", report)
    write_p1_markdown_report(report, _V2_ROOT / "waferYolo_p1_ood_report.md")
    print("[PASS] P1 160 片 OOD 盲测与双模型对比报告已生成: waferYolo_p1_ood_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
