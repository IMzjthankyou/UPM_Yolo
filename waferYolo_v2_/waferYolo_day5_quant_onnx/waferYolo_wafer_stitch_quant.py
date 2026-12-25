# -*- coding: utf-8 -*-
"""
waferYolo_wafer_stitch_quant.py — Day 5 v2 整片晶圆级全局坐标拼回与去重面积定量模块

解决复盘核心问题 2（滑窗切块面积重复计算）：
- Day 2 滑窗切块存在 >=128 px（右/下边界可达 512 px）重叠带；直接把 9 块切块面积相加会把重叠带缺陷算重 2~4 遍。
- 本模块根据 Day 2 透传的 wafer_geometries[wafer_id] (W, H) 与每块切块 origin_xy=[tx0, ty0]，
  将 ONNX 推理出的切块二值分割掩膜精确贴回整片晶圆全局画布并执行按类/全局像素并集（logical_or）去重，
  输出整片级去重面积（um²）、整片缺陷占比（%）、连通域去重缺陷个数，
  并直接定量对比「未去重瓦片和 (naive_tile_sum_um2)」vs「整片去重面积 (wafer_dedup_area_um2)」vs「整片真值面积 (gt_wafer_area_um2)」。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from waferYolo_bridge.waferYolo_common import CLASS_NAMES, imread_gray_u8, imwrite_png

OVERLAY_BGR = {
    0: (0, 220, 255),   # void
    1: (50, 70, 255),   # delam
    2: (70, 255, 70),   # white_bump
}


def stitch_and_quantify_wafers(
    model_key: str,
    wafer_geometries: dict[str, dict[str, Any]],
    tile_predictions: list[dict[str, Any]],
    day1_dir: Path,
    pixel_size_um: float,
    overlay_out_dir: Path | None = None,
    min_area_px: int = 0,
) -> list[dict[str, Any]]:
    """
    将同一模型在验证集全部切块上的掩膜拼回整片晶圆坐标系并去重定量。
    - min_area_px > 0 时启用物理最小有效面积滤波（P0 防微噪误杀）：剔除面积 < min_area_px 的孤立连通域毛刺，
      再重新计算整片去重面积、占比与连通域个数。
    """
    um2_per_px = pixel_size_um * pixel_size_um
    by_wafer: dict[str, list[dict[str, Any]]] = {}
    for tp in tile_predictions:
        by_wafer.setdefault(tp["wafer_id"], []).append(tp)

    rows: list[dict[str, Any]] = []
    for wid in sorted(by_wafer.keys()):
        geom = wafer_geometries[wid]
        w_full = int(geom["width"])
        h_full = int(geom["height"])
        wafer_active_px = max(1, int(geom.get("wafer_active_px", w_full * h_full)))
        gt_px = int(geom.get("gt_wafer_defect_area_px", 0))
        gt_um2 = round(gt_px * um2_per_px, 2)
        is_hn = bool(geom.get("is_hard_negative", False))

        global_all = np.zeros((h_full, w_full), dtype=bool)
        global_cls = {cid: np.zeros((h_full, w_full), dtype=bool) for cid in CLASS_NAMES}
        naive_sum_px = 0

        for tp in by_wafer[wid]:
            tx0, ty0 = int(tp["origin_xy"][0]), int(tp["origin_xy"][1])
            ts = int(tp["tile_size"])
            x1 = min(w_full, tx0 + ts)
            y1 = min(h_full, ty0 + ts)
            lw, lh = max(0, x1 - tx0), max(0, y1 - ty0)
            naive_sum_px += int(tp["tile_area_px"])
            if lw <= 0 or lh <= 0:
                continue
            global_all[ty0 : ty0 + lh, tx0 : tx0 + lw] |= tp["union_all_mask"][:lh, :lw]
            for cid in CLASS_NAMES:
                global_cls[cid][ty0 : ty0 + lh, tx0 : tx0 + lw] |= tp["union_cls_masks"][cid][:lh, :lw]

        # 可选：按物理最小面积门限滤除孤立低面积微噪连通域（P0 去噪滤网）
        filtered_speck_count = 0
        filtered_speck_px = 0
        min_cc_keep = max(16, int(min_area_px))
        if min_area_px > 0:
            rebuilt_all = np.zeros((h_full, w_full), dtype=bool)
            for cid in CLASS_NAMES:
                c_mask = global_cls[cid]
                if not np.any(c_mask):
                    continue
                n_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(c_mask.astype(np.uint8), connectivity=8)
                kept_mask = np.zeros((h_full, w_full), dtype=bool)
                for k in range(1, n_cc):
                    a_k = int(stats_cc[k, cv2.CC_STAT_AREA])
                    if a_k >= min_area_px:
                        kept_mask |= (labels_cc == k)
                    else:
                        filtered_speck_count += 1
                        filtered_speck_px += a_k
                global_cls[cid] = kept_mask
                rebuilt_all |= kept_mask
            global_all = rebuilt_all

        dedup_px = int(global_all.sum())
        dedup_um2 = round(dedup_px * um2_per_px, 2)
        naive_um2 = round(naive_sum_px * um2_per_px, 2)
        overcount_pct = round((naive_sum_px - dedup_px) / max(1, dedup_px) * 100.0, 2) if dedup_px > 0 else 0.0

        # 统计去重（及滤波）后各类的整片物理面积与连通域缺陷个数
        cls_um2 = {}
        dedup_defect_components = 0
        for cid, cname in CLASS_NAMES.items():
            c_mask = global_cls[cid]
            cls_um2[cname] = round(int(c_mask.sum()) * um2_per_px, 2)
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(c_mask.astype(np.uint8), connectivity=8)
            for k in range(1, n_cc):
                if int(stats[k, cv2.CC_STAT_AREA]) >= min_cc_keep:
                    dedup_defect_components += 1

        dedup_vs_gt_err = round(abs(dedup_um2 - gt_um2) / max(1.0, gt_um2) * 100.0, 2) if gt_px > 0 else (0.0 if dedup_px == 0 else 100.0)
        naive_vs_gt_err = round(abs(naive_um2 - gt_um2) / max(1.0, gt_um2) * 100.0, 2) if gt_px > 0 else (0.0 if naive_sum_px == 0 else 100.0)

        row_item = {
            "model": model_key,
            "wafer_id": wid,
            "is_hard_negative": is_hn,
            "wafer_size": f"{w_full}x{h_full}",
            "tiles_stitched": len(by_wafer[wid]),
            "gt_num_defects": int(geom.get("gt_num_defects", 0)),
            "dedup_num_components": dedup_defect_components,
            "void_dedup_um2": cls_um2["void"],
            "delam_dedup_um2": cls_um2["delam"],
            "white_bump_dedup_um2": cls_um2["white_bump"],
            "gt_wafer_area_um2": gt_um2,
            "wafer_dedup_area_px": dedup_px,
            "wafer_dedup_area_um2": dedup_um2,
            "naive_tile_sum_um2": naive_um2,
            "overcount_inflation_pct": overcount_pct,
            "dedup_vs_gt_err_pct": dedup_vs_gt_err,
            "naive_vs_gt_err_pct": naive_vs_gt_err,
            "wafer_defect_ratio_pct": round(dedup_px / float(wafer_active_px) * 100.0, 4),
        }
        if min_area_px > 0:
            row_item["min_area_px"] = int(min_area_px)
            row_item["filtered_speck_count"] = filtered_speck_count
            row_item["filtered_speck_px"] = filtered_speck_px
        rows.append(row_item)

        # 保存整片去重可视化叠画图
        if overlay_out_dir is not None:
            wafer_img_p = day1_dir / geom["image_relpath_day1"]
            if wafer_img_p.is_file():
                base_u8 = imread_gray_u8(wafer_img_p)
                bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
                ov = bgr.copy()
                for cid, color in OVERLAY_BGR.items():
                    ov[global_cls[cid]] = color
                vis = cv2.addWeighted(ov, 0.35, bgr, 0.65, 0.0)
                cv2.rectangle(vis, (0, 0), (w_full, 34), (16, 16, 16), -1)
                hdr = (
                    f"{model_key} | {wid} | dedup={dedup_um2:.0f} um2 vs naive={naive_um2:.0f} um2 "
                    f"(overcount +{overcount_pct:.1f}%) | GT={gt_um2:.0f} um2"
                )
                cv2.putText(vis, hdr, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
                overlay_out_dir.mkdir(parents=True, exist_ok=True)
                imwrite_png(overlay_out_dir / f"{wid}_stitched_quant.png", vis)

    return rows


def write_wafer_level_report_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
