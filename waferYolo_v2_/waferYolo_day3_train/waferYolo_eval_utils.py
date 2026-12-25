# -*- coding: utf-8 -*-
"""
waferYolo_eval_utils.py — v2 评测工具（支持弱缺陷/跨缝细分召回 + 单片硬负误杀 FP/Wafer 统计）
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


def load_gt_instances(
    label_path: Path,
    img_w: int,
    img_h: int,
    instance_tags: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not label_path.is_file():
        return []
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    items: list[dict[str, Any]] = []
    for idx, ln in enumerate(txt.splitlines()):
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
        tag = instance_tags[idx] if (instance_tags and idx < len(instance_tags)) else {}
        items.append({
            "class_id": cid,
            "class_name": CLASS_NAMES.get(cid, str(cid)),
            "polygon_px": pts,
            "bbox": [x1, y1, x2, y2],
            "area_px": max(1.0, area),
            "is_weak_defect": bool(tag.get("is_weak_defect", False)),
            "is_cross_seam": bool(tag.get("is_cross_seam", False)),
            "delta_gray": float(tag.get("delta_gray", 0.0)),
        })
    return items


def compute_box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = aa + ab - inter
    return float(inter / union) if union > 0.0 else 0.0


def match_predictions_to_gt(
    gt_items: list[dict[str, Any]],
    pred_items: list[dict[str, Any]],
    iou_thresh: float = 0.45,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    matched_gt: set[int] = set()
    tps: list[dict[str, Any]] = []
    fps: list[dict[str, Any]] = []
    for pred in sorted(pred_items, key=lambda x: x["conf"], reverse=True):
        best_iou, best_gi = 0.0, -1
        for gi, gt in enumerate(gt_items):
            if gi in matched_gt or gt["class_id"] != pred["class_id"]:
                continue
            iou = compute_box_iou(pred["bbox"], gt["bbox"])
            if iou >= iou_thresh and iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
            tps.append({
                **pred,
                "matched_gt_idx": best_gi,
                "iou": round(best_iou, 4),
                "matched_is_weak": gt_items[best_gi]["is_weak_defect"],
                "matched_is_cross_seam": gt_items[best_gi]["is_cross_seam"],
            })
        else:
            fps.append(pred)
    fns = [gt for gi, gt in enumerate(gt_items) if gi not in matched_gt]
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
    tile_tags_by_id: dict[str, list[dict[str, Any]]] | None = None,
    hn_wafer_ids: set[str] | None = None,
) -> dict[str, Any]:
    wpath = Path(weights_path).resolve()
    img_dir = Path(val_images_dir).resolve()
    lbl_dir = Path(val_labels_dir).resolve()
    img_paths = sorted(img_dir.glob("*.png"))
    if not img_paths:
        raise FileNotFoundError(f"验证集目录为空: {img_dir}")

    use_dev = device if (torch.cuda.is_available() and str(device) != "cpu") else "cpu"
    model = YOLO(str(wpath))
    head_type = type(model.model.model[-1]).__name__

    per_cls = {cid: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0} for cid in CLASS_NAMES}
    weak_gt, weak_tp = 0, 0
    seam_gt, seam_tp = 0, 0
    hard_neg_tiles, hard_neg_fp_tiles, hard_neg_fp_boxes = 0, 0, 0
    wafer_fp_counts: dict[str, int] = {}
    hn_wafer_fp_counts: dict[str, int] = {}
    total_infer_ms = 0.0
    details: list[dict[str, Any]] = []

    _ = model.predict(source=str(img_paths[0]), imgsz=imgsz, conf=conf, device=use_dev, verbose=False)

    for img_p in img_paths:
        stem = img_p.stem
        wid = stem.split("_r")[0]
        wafer_fp_counts.setdefault(wid, 0)
        if hn_wafer_ids and wid in hn_wafer_ids:
            hn_wafer_fp_counts.setdefault(wid, 0)

        lbl_p = lbl_dir / f"{stem}.txt"
        arr = imread_gray_u8(img_p)
        h, w = arr.shape[:2]
        tags = tile_tags_by_id.get(stem) if tile_tags_by_id else None
        gt_items = load_gt_instances(lbl_p, w, h, instance_tags=tags)
        is_empty_gt = len(gt_items) == 0
        if is_empty_gt:
            hard_neg_tiles += 1

        t0 = time.perf_counter()
        results = model.predict(source=str(img_p), imgsz=imgsz, conf=conf, device=use_dev, verbose=False)
        total_infer_ms += (time.perf_counter() - t0) * 1000.0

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
            if gt["is_weak_defect"]:
                weak_gt += 1
            if gt["is_cross_seam"]:
                seam_gt += 1
        for pr in pred_items:
            if pr["class_id"] in per_cls:
                per_cls[pr["class_id"]]["pred"] += 1
        for tp in tps:
            if tp["class_id"] in per_cls:
                per_cls[tp["class_id"]]["tp"] += 1
            if tp["matched_is_weak"]:
                weak_tp += 1
            if tp["matched_is_cross_seam"]:
                seam_tp += 1
        for fp in fps:
            if fp["class_id"] in per_cls:
                per_cls[fp["class_id"]]["fp"] += 1
        for fn in fns:
            if fn["class_id"] in per_cls:
                per_cls[fn["class_id"]]["fn"] += 1

        wafer_fp_counts[wid] += len(fps)
        if hn_wafer_ids and wid in hn_wafer_ids:
            hn_wafer_fp_counts[wid] += len(fps)
        if is_empty_gt and len(fps) > 0:
            hard_neg_fp_tiles += 1
            hard_neg_fp_boxes += len(fps)

        if collect_details:
            details.append({
                "tile_id": stem,
                "wafer_id": wid,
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

    def _div(a: float, b: float) -> float:
        return round(a / b, 4) if b > 0 else 0.0

    cls_metrics = {}
    for cid, cname in CLASS_NAMES.items():
        st = per_cls[cid]
        r = _div(st["tp"], st["gt"])
        p = _div(st["tp"], st["tp"] + st["fp"])
        cls_metrics[cname] = {
            "class_id": cid,
            "gt": st["gt"],
            "pred": st["pred"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "recall": r,
            "precision": p,
            "f1": _div(2 * p * r, p + r),
        }

    tot_r = _div(tot_tp, tot_gt)
    tot_p = _div(tot_tp, tot_tp + tot_fp)
    n_wafers = max(1, len(wafer_fp_counts))
    n_hn_wafers = max(1, len(hn_wafer_fp_counts)) if hn_wafer_fp_counts else 0

    return {
        "weights_path": str(wpath),
        "head_type": head_type,
        "conf": conf,
        "iou_match": iou_match,
        "val_tile_count": len(img_paths),
        "val_wafer_count": len(wafer_fp_counts),
        "hard_neg_empty_tiles": hard_neg_tiles,
        "hard_neg_fp_tiles": hard_neg_fp_tiles,
        "hard_neg_fp_boxes": hard_neg_fp_boxes,
        "fp_per_wafer": round(tot_fp / float(n_wafers), 3),
        "hn_fp_per_hn_wafer": round(sum(hn_wafer_fp_counts.values()) / float(n_hn_wafers), 3) if n_hn_wafers else 0.0,
        "total_gt": tot_gt,
        "total_pred": tot_pred,
        "pred_to_gt_ratio": round(tot_pred / max(1, tot_gt), 4),
        "total_tp": tot_tp,
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "total_recall": tot_r,
        "total_precision": tot_p,
        "total_f1": _div(2 * tot_p * tot_r, tot_p + tot_r),
        "weak_gt": weak_gt,
        "weak_tp": weak_tp,
        "weak_recall": _div(weak_tp, weak_gt),
        "cross_seam_gt": seam_gt,
        "cross_seam_tp": seam_tp,
        "cross_seam_recall": _div(seam_tp, seam_gt),
        "avg_infer_ms": round(total_infer_ms / max(1, len(img_paths)), 3),
        "per_class": cls_metrics,
        "details": details if collect_details else [],
    }
