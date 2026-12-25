# -*- coding: utf-8 -*-
"""
waferYolo_eval_sweep.py — Day 4 v2（6 档扫参 + 弱缺陷/跨缝拆分 + 三区置信路由 + FN/FP 错题本）
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

_DAY4_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY4_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    assert_baseline_not_frozen,
    imread_gray_u8,
    imwrite_png,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    write_baseline_sha256,
)
from waferYolo_bridge.waferYolo_schema import assert_contract, extract_yaml_lineage
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def _draw_error_tile(image_path: str | Path, detail: dict[str, Any], header: str) -> np.ndarray:
    gray = imread_gray_u8(image_path)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape[:2]

    for tp in detail["tps"]:
        x1, y1, x2, y2 = [int(round(v)) for v in tp["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 220, 60), 1)
        cv2.putText(vis, f"TP:{tp['class_name']} {tp['conf']:.2f}", (x1, max(38, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (60, 220, 60), 1, cv2.LINE_AA)

    for fn in detail["fns"]:
        x1, y1, x2, y2 = [int(round(v)) for v in fn["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 255), 2)
        tag = f"FN:{fn['class_name']}" + ("(W)" if fn.get("is_weak_defect") else "")
        cv2.putText(vis, tag, (x1, min(h - 6, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA)

    for fp in detail["fps"]:
        x1, y1, x2, y2 = [int(round(v)) for v in fp["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 40, 255), 2)
        cv2.putText(vis, f"FP:{fp['class_name']} {fp['conf']:.2f}", (x1, max(38, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 255), 1, cv2.LINE_AA)

    cv2.rectangle(vis, (0, 0), (w, 28), (18, 18, 18), -1)
    cv2.putText(vis, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return vis


def _draw_zero_card(model_key: str, bucket: str, conf: float, notes: list[str]) -> np.ndarray:
    card = np.full((340, 640, 3), 24, dtype=np.uint8)
    color = (0, 220, 255) if bucket == "FN" else (80, 220, 120)
    cv2.rectangle(card, (10, 10), (630, 330), color, 2)
    cv2.putText(card, f"waferYolo_v2 Error Book | {model_key} | {bucket}", (22, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    cv2.putText(card, f"conf={conf:.2f}: 0 {bucket} on val set.", (22, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    y = 132
    for ln in notes[:5]:
        cv2.putText(card, ln, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA)
        y += 30
    return card


def _select_recommended(sweep_list: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    min_tot = float(policy.get("min_total_recall", 0.88))
    min_del = float(policy.get("min_delam_recall", 0.88))
    min_wb = float(policy.get("min_white_bump_recall", 0.88))
    min_void = float(policy.get("min_void_recall", 0.80))
    max_ratio = float(policy.get("max_pred_to_gt_ratio", 3.0))

    qualified = [
        ev for ev in sweep_list
        if ev["total_recall"] >= min_tot
        and ev["per_class"]["delam"]["recall"] >= min_del
        and ev["per_class"]["white_bump"]["recall"] >= min_wb
        and ev["per_class"]["void"]["recall"] >= min_void
        and ev["pred_to_gt_ratio"] <= max_ratio
    ]
    pool = qualified if qualified else sweep_list
    best = max(
        pool,
        key=lambda ev: (
            ev["total_recall"],
            ev["weak_recall"],
            -ev["hard_neg_fp_boxes"],
            ev["total_precision"],
            ev["conf"],
        ),
    )
    return {
        "recommended_conf": float(best["conf"]),
        "meets_all_hard_gates": len(qualified) > 0,
        "total_recall": best["total_recall"],
        "total_precision": best["total_precision"],
        "void_recall": best["per_class"]["void"]["recall"],
        "delam_recall": best["per_class"]["delam"]["recall"],
        "white_bump_recall": best["per_class"]["white_bump"]["recall"],
        "weak_recall": best["weak_recall"],
        "cross_seam_recall": best["cross_seam_recall"],
        "total_fp": best["total_fp"],
        "total_fn": best["total_fn"],
        "hard_neg_fp_boxes": best["hard_neg_fp_boxes"],
        "fp_per_wafer": best["fp_per_wafer"],
        "pred_to_gt_ratio": best["pred_to_gt_ratio"],
        "avg_infer_ms": best["avg_infer_ms"],
    }


def _compute_three_zone_triage(
    ev_low_raw: dict[str, Any],
    t_low: float,
    t_high: float,
) -> dict[str, Any]:
    """
    基于最低阈值实测明细模拟产线三区置信路由（PASS / REVIEW / REJECT）：
    - PASS   : 无预测框达到 t_low（自动放行）
    - REVIEW : 最高分预测框落在 [t_low, t_high)（灰区转人工复判 + Active Learning 回流队列）
    - REJECT : 至少 1 个预测框达到 >= t_high（自动拦截判不良）
    同时统计 tile 级与 wafer 级路由占比、PASS 区漏检逃逸数、REJECT 区纯度与人工复判工作量。
    """
    tile_buckets = {"PASS": 0, "REVIEW": 0, "REJECT": 0}
    pass_escape_tiles = 0
    reject_false_tiles = 0
    review_true_defect_tiles = 0
    review_false_alarm_tiles = 0
    review_tile_ids: list[str] = []

    wafer_max_conf: dict[str, float] = {}
    wafer_has_gt: dict[str, bool] = {}

    for d in ev_low_raw["details"]:
        wid = d["wafer_id"]
        has_gt = d["gt_count"] > 0
        wafer_has_gt[wid] = wafer_has_gt.get(wid, False) or has_gt
        all_preds = d["tps"] + d["fps"]
        max_c = max((float(p["conf"]) for p in all_preds), default=0.0)
        wafer_max_conf[wid] = max(wafer_max_conf.get(wid, 0.0), max_c)

        if max_c < t_low:
            tile_buckets["PASS"] += 1
            if has_gt:
                pass_escape_tiles += 1
        elif max_c < t_high:
            tile_buckets["REVIEW"] += 1
            review_tile_ids.append(d["tile_id"])
            if has_gt:
                review_true_defect_tiles += 1
            else:
                review_false_alarm_tiles += 1
        else:
            tile_buckets["REJECT"] += 1
            if not has_gt:
                reject_false_tiles += 1

    wafer_buckets = {"PASS": 0, "REVIEW": 0, "REJECT": 0}
    wafer_pass_escapes = 0
    wafer_reject_overkills = 0
    for wid, mc in wafer_max_conf.items():
        if mc < t_low:
            wafer_buckets["PASS"] += 1
            if wafer_has_gt[wid]:
                wafer_pass_escapes += 1
        elif mc < t_high:
            wafer_buckets["REVIEW"] += 1
        else:
            wafer_buckets["REJECT"] += 1
            if not wafer_has_gt[wid]:
                wafer_reject_overkills += 1

    n_tiles = max(1, sum(tile_buckets.values()))
    n_wafers = max(1, sum(wafer_buckets.values()))
    return {
        "t_low": t_low,
        "t_high": t_high,
        "tile_level": {
            "total_tiles": n_tiles,
            "counts": tile_buckets,
            "ratios_pct": {k: round(v / n_tiles * 100.0, 2) for k, v in tile_buckets.items()},
            "pass_escape_tiles": pass_escape_tiles,
            "reject_false_alarm_tiles": reject_false_tiles,
            "review_true_defect_tiles": review_true_defect_tiles,
            "review_false_alarm_tiles": review_false_alarm_tiles,
            "human_review_workload_pct": round(tile_buckets["REVIEW"] / n_tiles * 100.0, 2),
            "sample_review_tile_ids": review_tile_ids[:12],
        },
        "wafer_level": {
            "total_wafers": n_wafers,
            "counts": wafer_buckets,
            "ratios_pct": {k: round(v / n_wafers * 100.0, 2) for k, v in wafer_buckets.items()},
            "wafer_pass_escapes": wafer_pass_escapes,
            "wafer_reject_overkills": wafer_reject_overkills,
        },
    }


def _archive_error_book(
    model_key: str,
    rec_conf: float,
    sweep_by_conf: dict[float, dict[str, Any]],
    error_root: Path,
    max_per_bucket: int,
) -> dict[str, Any]:
    fn_dir = error_root / model_key / "FN"
    fp_dir = error_root / model_key / "FP"
    fn_dir.mkdir(parents=True, exist_ok=True)
    fp_dir.mkdir(parents=True, exist_ok=True)

    rec_ev = sweep_by_conf[rec_conf]
    sorted_confs = sorted(sweep_by_conf.keys())

    fn_saved, fn_src_c = 0, rec_conf
    fn_cands = [d for d in rec_ev["details"] if d["fn_count"] > 0]
    if not fn_cands:
        for c in reversed(sorted_confs):
            cands = [d for d in sweep_by_conf[c]["details"] if d["fn_count"] > 0]
            if cands:
                fn_cands, fn_src_c = cands, c
                break
    for d in fn_cands[:max_per_bucket]:
        vis = _draw_error_tile(d["image_path"], d, f"{model_key} | FN={d['fn_count']} TP={d['tp_count']} @conf={fn_src_c:.2f} | {d['tile_id']}")
        imwrite_png(fn_dir / f"FN_conf{fn_src_c:.2f}_{d['tile_id']}.png", vis)
        fn_saved += 1
    if fn_saved == 0:
        imwrite_png(fn_dir / "00_SUMMARY_ZERO_FN.png", _draw_zero_card(model_key, "FN", rec_conf, ["0 FN across all 6 thresholds."]))
        fn_saved = 1

    fp_saved, fp_src_c = 0, rec_conf
    fp_cands = [d for d in rec_ev["details"] if d["fp_count"] > 0]
    if not fp_cands:
        for c in sorted_confs:
            cands = [d for d in sweep_by_conf[c]["details"] if d["fp_count"] > 0]
            if cands:
                fp_cands, fp_src_c = cands, c
                break
    fp_cands.sort(key=lambda d: (not d["is_empty_gt"], -d["fp_count"]))
    for d in fp_cands[:max_per_bucket]:
        tag = "HARD_NEG_FP" if d["is_empty_gt"] else "FP"
        vis = _draw_error_tile(d["image_path"], d, f"{model_key} | {tag}={d['fp_count']} TP={d['tp_count']} @conf={fp_src_c:.2f} | {d['tile_id']}")
        imwrite_png(fp_dir / f"{tag}_conf{fp_src_c:.2f}_{d['tile_id']}.png", vis)
        fp_saved += 1
    if fp_saved == 0:
        imwrite_png(fp_dir / "00_SUMMARY_ZERO_FP.png", _draw_zero_card(model_key, "FP", rec_conf, ["0 FP across all 6 thresholds."]))
        fp_saved = 1

    return {
        "fn_dir_relpath": f"error_book/{model_key}/FN",
        "fp_dir_relpath": f"error_book/{model_key}/FP",
        "fn_archived_files": fn_saved,
        "fp_archived_files": fp_saved,
        "fn_at_recommended_conf": int(rec_ev["total_fn"]),
        "fp_at_recommended_conf": int(rec_ev["total_fp"]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 4 v2: 6 档扫参 + 三区路由 + 错题本")
    parser.add_argument("--config", default=str(_DAY4_DIR / "waferYolo_day4_config.yaml"))
    parser.add_argument("--upstream", default=None)
    parser.add_argument("--model", default="both", choices=["both", "yolo11n_seg", "yolo26n_seg"])
    parser.add_argument("--exp", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY4_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    upstream_dir = resolve_project_path(args.upstream or cfg["upstream_dir"])
    up_m = load_json(upstream_dir / "manifest.json")
    assert_contract(up_m, "waferYolo_day3_manifest_v2")
    lineage = extract_yaml_lineage(up_m)

    d2_dir = Path(up_m["upstream_day2_dir"])
    d2_m = load_json(d2_dir / "manifest.json")
    tile_tags = {t["tile_id"]: t.get("instance_tags", []) for t in d2_m.get("tiles", [])}
    hn_wafers = {wid for wid, g in d2_m.get("wafer_geometries", {}).items() if g.get("is_hard_negative")}

    confs = [float(x) for x in cfg["conf_thresholds"]]
    iou_match = float(cfg.get("iou_match", 0.45))
    imgsz = int(cfg.get("imgsz", 640))
    max_err = int(cfg.get("max_error_images_per_bucket", 24))
    t_low = float(cfg.get("triage_policy", {}).get("t_low", 0.15))
    t_high = float(cfg.get("triage_policy", {}).get("t_high", 0.50))
    use_dev = 0 if torch.cuda.is_available() else "cpu"

    selected = ["yolo11n_seg", "yolo26n_seg"] if args.model == "both" else [args.model]
    sweep_rows, compare_rows = [], []
    recommended, triage_by_model, error_book_summary = {}, {}, {}

    for mkey in selected:
        wpath = upstream_dir / up_m["models"][mkey]["best_pt_relpath"]
        sweep_list, sweep_by_conf = [], {}
        for c in confs:
            ev = evaluate_model_on_val(
                weights_path=wpath,
                val_images_dir=d2_dir / "images" / "val",
                val_labels_dir=d2_dir / "labels" / "val",
                conf=c,
                iou_match=iou_match,
                imgsz=imgsz,
                device=use_dev,
                collect_details=True,
                tile_tags_by_id=tile_tags,
                hn_wafer_ids=hn_wafers,
            )
            all_confs = [p["conf"] for d in ev["details"] for p in (d["tps"] + d["fps"])]
            ev["mean_pred_conf"] = round(float(np.mean(all_confs)), 5) if all_confs else 0.0
            sweep_list.append(ev)
            sweep_by_conf[c] = ev

            pc = ev["per_class"]
            sweep_rows.append({
                "model": mkey,
                "head_type": ev["head_type"],
                "conf": f"{c:.2f}",
                "total_gt": ev["total_gt"],
                "total_pred": ev["total_pred"],
                "pred_to_gt_ratio": ev["pred_to_gt_ratio"],
                "total_tp": ev["total_tp"],
                "total_fp": ev["total_fp"],
                "total_fn": ev["total_fn"],
                "total_recall": ev["total_recall"],
                "total_precision": ev["total_precision"],
                "total_f1": ev["total_f1"],
                "void_recall": pc["void"]["recall"],
                "delam_recall": pc["delam"]["recall"],
                "white_bump_recall": pc["white_bump"]["recall"],
                "weak_recall": ev["weak_recall"],
                "cross_seam_recall": ev["cross_seam_recall"],
                "hard_neg_fp_boxes": ev["hard_neg_fp_boxes"],
                "fp_per_wafer": ev["fp_per_wafer"],
                "hn_fp_per_hn_wafer": ev["hn_fp_per_hn_wafer"],
                "mean_pred_conf": ev["mean_pred_conf"],
                "avg_infer_ms": ev["avg_infer_ms"],
            })
            print(
                f"[Day 4 v2 | {track} | {mkey} | conf={c:.2f}] R={ev['total_recall']:.4f} "
                f"weak_R={ev['weak_recall']:.3f} seam_R={ev['cross_seam_recall']:.3f} "
                f"P={ev['total_precision']:.4f} FP={ev['total_fp']} HN_FP={ev['hard_neg_fp_boxes']} "
                f"FP/Wafer={ev['fp_per_wafer']} {ev['avg_infer_ms']}ms"
            )

        rec = _select_recommended(sweep_list, cfg.get("recommend_policy", {}))
        recommended[mkey] = rec
        rec_c = rec["recommended_conf"]

        # 三区置信路由以最低扫参档（0.05）捕获的全量候选分数为底，按 t_low / t_high 精确切分 PASS / REVIEW / REJECT
        triage = _compute_three_zone_triage(sweep_by_conf[min(confs)], t_low=t_low, t_high=t_high)
        triage_by_model[mkey] = triage
        error_book_summary[mkey] = _archive_error_book(mkey, rec_c, sweep_by_conf, out_dir / "error_book", max_err)

        ev015 = sweep_by_conf.get(0.15, sweep_by_conf[rec_c])
        compare_rows.append({
            "model": mkey,
            "head_type": ev015["head_type"],
            "nms_mode": "NMS-free (end2end)" if ev015["head_type"] == "Segment26" else "Standard NMS",
            "recommended_conf": f"{rec_c:.2f}",
            "recall_at_015": ev015["total_recall"],
            "weak_recall_at_015": ev015["weak_recall"],
            "seam_recall_at_015": ev015["cross_seam_recall"],
            "precision_at_015": ev015["total_precision"],
            "fp_at_015": ev015["total_fp"],
            "fn_at_015": ev015["total_fn"],
            "hard_neg_fp_at_015": ev015["hard_neg_fp_boxes"],
            "fp_per_wafer_at_015": ev015["fp_per_wafer"],
            "triage_review_pct": triage["tile_level"]["human_review_workload_pct"],
            "triage_pass_escapes": triage["tile_level"]["pass_escape_tiles"],
            "avg_infer_ms": ev015["avg_infer_ms"],
            "fps": round(1000.0 / max(0.1, ev015["avg_infer_ms"]), 2),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "waferYolo_threshold_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    with (out_dir / "waferYolo_compare_models.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compare_rows[0].keys()))
        w.writeheader()
        w.writerows(compare_rows)

    save_json(
        out_dir / "waferYolo_recommended_thresholds.json",
        {
            "schema": "waferYolo_recommended_thresholds_v2",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "track": track,
            "l1_pixel_sha256": lineage["l1_pixel_sha256"],
            "models": recommended,
        },
    )

    save_json(
        out_dir / "waferYolo_triage_policy.json",
        {
            "schema": "waferYolo_triage_policy_v2",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "track": track,
            "description": "三区置信路由策略：PASS(<t_low 自动放行) / REVIEW([t_low, t_high) 人工复判与主动学习回流) / REJECT(>=t_high 自动拦截)",
            "t_low": t_low,
            "t_high": t_high,
            "models": triage_by_model,
        },
    )

    manifest = {
        "schema": "waferYolo_day4_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day3_dir": str(upstream_dir),
        "upstream_day2_dir": str(d2_dir),
        "pixel_size_um": float(up_m["pixel_size_um"]),
        **lineage,
        "conf_thresholds": confs,
        "models_evaluated": selected,
        "threshold_sweep_csv": "waferYolo_threshold_sweep.csv",
        "compare_models_csv": "waferYolo_compare_models.csv",
        "recommended_thresholds_json": "waferYolo_recommended_thresholds.json",
        "triage_policy_json": "waferYolo_triage_policy.json",
        "error_book": error_book_summary,
    }
    assert_contract(manifest, "waferYolo_day4_manifest_v2")
    save_json(out_dir / "manifest.json", manifest)

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 4 v2 | baseline] 已冻结基线指纹: {sha_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
