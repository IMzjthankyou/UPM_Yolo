# -*- coding: utf-8 -*-
"""
waferYolo_eval_utils.py — Day 3 / Day 4 共用 YOLO-Seg 验证集精准评测工具

功能：
- 加载 640x640 验证集全部真值多边形与边界框（区分正样本块与硬负空标签块）
- 给定模型权重与固定置信度阈值 conf，实跑推理并按类别贪心 1 对 1 IoU 匹配
- 统计总/三类 Recall、Precision、F1、TP/FP/FN、硬负误杀数、预测数/真值数比值与单张耗时
- 可选返回逐图 FN/FP 详细错题记录（供 Day 4 错题本画框归档）
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from waferYolo_bridge.waferYolo_common import CLASS_NAMES, imread_gray_u8


def load_gt_instances(label_path: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    """从 YOLO-Seg .txt 解析真值实例（含 class_id, polygon_px, bbox_xyxy, area_px）。"""
    if not label_path.is_file():
        return []
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    items: list[dict[str, Any]] = []
    for ln in txt.splitlines():
        parts = ln.strip().split()
        if len(parts) < 7:
            continue
        cid = int(parts[0])
        pts = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= float(img_w)
        pts[:, 1] *= float(img_h)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        area = float(cv2.contourArea(pts.astype(np.float32)))
        items.append({
            "class_id": cid,
            "class_name": CLASS_NAMES.get(cid, str(cid)),
            "polygon_px": pts,
            "bbox": [x1, y1, x2, y2],
            "area_px": max(1.0, area),
        })
    return items


def compute_box_iou(a: list[float], b: list[float]) -> float:
    """计算两个 [x1, y1, x2, y2] 框的 IoU。"""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def match_predictions_to_gt(
    gt_items: list[dict[str, Any]],
    pred_items: list[dict[str, Any]],
    iou_thresh: float = 0.45,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    按类别贪心 1 对 1 匹配（预测按置信度降序）。
    返回 (matched_tps, unmatched_fps, unmatched_fns)。
    """
    matched_gt_indices: set[int] = set()
    tps: list[dict[str, Any]] = []
    fps: list[dict[str, Any]] = []

    sorted_preds = sorted(pred_items, key=lambda x: x["conf"], reverse=True)
    for pred in sorted_preds:
        best_iou = 0.0
        best_gt_idx = -1
        for gi, gt in enumerate(gt_items):
            if gi in matched_gt_indices:
                continue
            if gt["class_id"] != pred["class_id"]:
                continue
            iou = compute_box_iou(pred["bbox"], gt["bbox"])
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_gt_idx = gi
        if best_gt_idx >= 0:
            matched_gt_indices.add(best_gt_idx)
            tps.append({**pred, "matched_gt_idx": best_gt_idx, "iou": round(best_iou, 4)})
        else:
            fps.append(pred)

    fns = [gt for gi, gt in enumerate(gt_items) if gi not in matched_gt_indices]
    return tps, fps, fns


def evaluate_model_on_val(
    weights_path: str | Path,
    val_images_dir: str | Path,
    val_labels_dir: str | Path,
    conf: float = 0.15,
    iou_match: float = 0.45,
    imgsz: int = 640,
    device: str | int = 0,
    collect_details: bool = False,
) -> dict[str, Any]:
    """
    用真实 YOLO-Seg 权重在验证集全部切块上实跑推理，返回全套定量指标与可选错题明细。
    """
    wpath = Path(weights_path).resolve()
    if not wpath.is_file():
        raise FileNotFoundError(f"模型权重不存在: {wpath}")

    img_dir = Path(val_images_dir).resolve()
    lbl_dir = Path(val_labels_dir).resolve()
    img_paths = sorted(img_dir.glob("*.png"))
    if not img_paths:
        raise FileNotFoundError(f"验证集图像目录为空: {img_dir}")

    use_dev = device if (torch.cuda.is_available() and str(device) != "cpu") else "cpu"
    model = YOLO(str(wpath))
    head_type = type(model.model.model[-1]).__name__

    per_cls = {cid: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0} for cid in CLASS_NAMES}
    hard_neg_tiles = 0
    hard_neg_fp_tiles = 0
    hard_neg_fp_boxes = 0
    total_infer_ms = 0.0
    details: list[dict[str, Any]] = []

    # 预热一次消除首帧 CUDA 初始化抖动
    _ = model.predict(source=str(img_paths[0]), imgsz=imgsz, conf=conf, device=use_dev, verbose=False)

    for img_p in img_paths:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        arr = imread_gray_u8(img_p)
        h, w = arr.shape[:2]
        gt_items = load_gt_instances(lbl_p, w, h)
        is_empty_gt = len(gt_items) == 0
        if is_empty_gt:
            hard_neg_tiles += 1

        t0 = time.perf_counter()
        results = model.predict(source=str(img_p), imgsz=imgsz, conf=conf, device=use_dev, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_infer_ms += elapsed_ms

        pred_items: list[dict[str, Any]] = []
        r0 = results[0]
        if r0.boxes is not None and len(r0.boxes) > 0:
            cls_arr = r0.boxes.cls.detach().cpu().numpy().astype(int)
            conf_arr = r0.boxes.conf.detach().cpu().numpy().astype(float)
            xyxy_arr = r0.boxes.xyxy.detach().cpu().numpy().astype(float)
            polys_xy = r0.masks.xy if (r0.masks is not None and hasattr(r0.masks, "xy")) else None
            for k in range(len(cls_arr)):
                cid = int(cls_arr[k])
                poly_k = polys_xy[k] if (polys_xy is not None and k < len(polys_xy)) else None
                pred_items.append({
                    "class_id": cid,
                    "class_name": CLASS_NAMES.get(cid, str(cid)),
                    "conf": float(conf_arr[k]),
                    "bbox": [float(v) for v in xyxy_arr[k].tolist()],
                    "polygon_px": poly_k.astype(np.float32) if (poly_k is not None and len(poly_k) >= 3) else None,
                })

        tps, fps, fns = match_predictions_to_gt(gt_items, pred_items, iou_thresh=iou_match)

        for gt in gt_items:
            if gt["class_id"] in per_cls:
                per_cls[gt["class_id"]]["gt"] += 1
        for pr in pred_items:
            if pr["class_id"] in per_cls:
                per_cls[pr["class_id"]]["pred"] += 1
        for tp in tps:
            if tp["class_id"] in per_cls:
                per_cls[tp["class_id"]]["tp"] += 1
        for fp in fps:
            if fp["class_id"] in per_cls:
                per_cls[fp["class_id"]]["fp"] += 1
        for fn in fns:
            if fn["class_id"] in per_cls:
                per_cls[fn["class_id"]]["fn"] += 1

        if is_empty_gt and len(fps) > 0:
            hard_neg_fp_tiles += 1
            hard_neg_fp_boxes += len(fps)

        if collect_details:
            details.append({
                "tile_id": img_p.stem,
                "image_path": str(img_p),
                "is_empty_gt": is_empty_gt,
                "gt_count": len(gt_items),
                "pred_count": len(pred_items),
                "tp_count": len(tps),
                "fp_count": len(fps),
                "fn_count": len(fns),
                "gt_items": gt_items,
                "tps": tps,
                "fps": fps,
                "fns": fns,
            })

    tot_tp = sum(v["tp"] for v in per_cls.values())
    tot_fp = sum(v["fp"] for v in per_cls.values())
    tot_fn = sum(v["fn"] for v in per_cls.values())
    tot_gt = sum(v["gt"] for v in per_cls.values())
    tot_pred = sum(v["pred"] for v in per_cls.values())

    def _safe_div(num: float, den: float) -> float:
        return round(num / den, 4) if den > 0 else 0.0

    cls_metrics: dict[str, dict[str, Any]] = {}
    for cid, cname in CLASS_NAMES.items():
        st = per_cls[cid]
        rec = _safe_div(st["tp"], st["gt"])
        prec = _safe_div(st["tp"], st["tp"] + st["fp"])
        f1 = _safe_div(2 * prec * rec, prec + rec)
        cls_metrics[cname] = {
            "class_id": cid,
            "gt": st["gt"],
            "pred": st["pred"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "recall": rec,
            "precision": prec,
            "f1": f1,
        }

    total_recall = _safe_div(tot_tp, tot_gt)
    total_precision = _safe_div(tot_tp, tot_tp + tot_fp)
    total_f1 = _safe_div(2 * total_precision * total_recall, total_precision + total_recall)

    return {
        "weights_path": str(wpath),
        "head_type": head_type,
        "conf": conf,
        "iou_match": iou_match,
        "val_tile_count": len(img_paths),
        "hard_neg_empty_tiles": hard_neg_tiles,
        "hard_neg_fp_tiles": hard_neg_fp_tiles,
        "hard_neg_fp_boxes": hard_neg_fp_boxes,
        "total_gt": tot_gt,
        "total_pred": tot_pred,
        "pred_to_gt_ratio": round(tot_pred / max(1, tot_gt), 4),
        "total_tp": tot_tp,
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "total_recall": total_recall,
        "total_precision": total_precision,
        "total_f1": total_f1,
        "avg_infer_ms": round(total_infer_ms / max(1, len(img_paths)), 3),
        "per_class": cls_metrics,
        "details": details if collect_details else [],
    }
