# -*- coding: utf-8 -*-
"""
waferYolo_eval_sweep.py — Day 4 防漏检 6 档扫参、FN/FP 错题本归档与双模型横评脚本

核心功能：
1. 读取 Day 3 双模型输出（支持 --upstream / --model / --exp），透传 preprocess_yaml_sha256。
2. 对每个模型实跑 6 档置信度阈值 [0.05, 0.10, 0.15, 0.25, 0.35, 0.50] 推理验证集，
   写出 waferYolo_threshold_sweep.csv（含总/三类 Recall、Precision、总预测数、硬负误杀数、均值置信度、耗时）。
3. 贯彻「宁可误杀绝不放过」原则筛选并写出推荐阈值 waferYolo_recommended_thresholds.json。
4. 按推荐阈值（并辅以全扫描边界档位兜底观察）生成带直观绿(GT)/红(FP)/黄(FN)框的 FN/FP 错题本目录
   error_book/<model>/{FN,FP}/。
5. 输出双模型横评表 waferYolo_compare_models.csv（横向对比召回率、总误杀、硬负误杀、单图耗时、FPS、检测头类型）。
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
    CLASS_NAMES,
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
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def _draw_error_tile(
    image_path: str | Path,
    detail: dict[str, Any],
    header: str,
) -> np.ndarray:
    """绘制错题图：绿框=正确命中(TP)、黄框=漏检真值(FN)、红框=误杀预测(FP)。"""
    gray = imread_gray_u8(image_path)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape[:2]

    # 画命中 TP（绿色细框）
    for tp in detail["tps"]:
        x1, y1, x2, y2 = [int(round(v)) for v in tp["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 220, 60), 1)
        cv2.putText(
            vis,
            f"TP:{tp['class_name']} {tp['conf']:.2f}",
            (x1, max(38, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (60, 220, 60),
            1,
            cv2.LINE_AA,
        )

    # 画漏检 FN（亮黄色粗框，最高优先级醒目提示）
    for fn in detail["fns"]:
        x1, y1, x2, y2 = [int(round(v)) for v in fn["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 255), 2)
        cv2.putText(
            vis,
            f"FN(MISS):{fn['class_name']}",
            (x1, min(h - 6, y2 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 230, 255),
            1,
            cv2.LINE_AA,
        )

    # 画误杀 FP（红色粗框）
    for fp in detail["fps"]:
        x1, y1, x2, y2 = [int(round(v)) for v in fp["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 40, 255), 2)
        cv2.putText(
            vis,
            f"FP:{fp['class_name']} {fp['conf']:.2f}",
            (x1, max(38, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (40, 40, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(vis, (0, 0), (w, 28), (18, 18, 18), -1)
    cv2.putText(vis, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    return vis


def _draw_zero_error_card(
    model_key: str,
    bucket: str,
    rec_conf: float,
    note_lines: list[str],
) -> np.ndarray:
    """当某档位实现 0 FN 或 0 FP 时，生成透明实事求是的零错题诊断卡片（不造假错题）。"""
    card = np.full((360, 640, 3), 24, dtype=np.uint8)
    color = (0, 220, 255) if bucket == "FN" else (80, 220, 120)
    cv2.rectangle(card, (10, 10), (630, 350), color, 2)
    cv2.putText(
        card,
        f"waferYolo_ Error Book Summary | {model_key} | {bucket}",
        (24, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        card,
        f"Recommended conf={rec_conf:.2f}: 0 {bucket} detected on val set.",
        (24, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    y = 140
    for ln in note_lines[:6]:
        cv2.putText(card, ln, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
        y += 32
    return card


def _select_recommended_threshold(
    sweep_list: list[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """
    按「宁可误杀绝不放过」原则在 6 档阈值中选择推荐阈值：
    1. 优先过滤满足硬底线（总Recall>=0.90, delam/wb>=0.90, void>=0.85, pred<=3*gt）的候选档位；
    2. 在合规候选里，按 (总Recall降序, 最小单类Recall降序, 硬负误杀数升序, Precision降序, conf升序偏好保守) 排序。
    """
    min_tot = float(policy.get("min_total_recall", 0.90))
    min_del = float(policy.get("min_delam_recall", 0.90))
    min_wb = float(policy.get("min_white_bump_recall", 0.90))
    min_void = float(policy.get("min_void_recall", 0.85))
    max_ratio = float(policy.get("max_pred_to_gt_ratio", 3.0))

    qualified = []
    for ev in sweep_list:
        pc = ev["per_class"]
        ok = (
            ev["total_recall"] >= min_tot
            and pc["delam"]["recall"] >= min_del
            and pc["white_bump"]["recall"] >= min_wb
            and pc["void"]["recall"] >= min_void
            and ev["pred_to_gt_ratio"] <= max_ratio
        )
        if ok:
            qualified.append(ev)

    pool = qualified if qualified else sweep_list
    best = max(
        pool,
        key=lambda ev: (
            ev["total_recall"],
            min(ev["per_class"][c]["recall"] for c in ("void", "delam", "white_bump")),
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
        "total_fp": best["total_fp"],
        "total_fn": best["total_fn"],
        "hard_neg_fp_boxes": best["hard_neg_fp_boxes"],
        "hard_neg_fp_tiles": best["hard_neg_fp_tiles"],
        "pred_to_gt_ratio": best["pred_to_gt_ratio"],
        "avg_infer_ms": best["avg_infer_ms"],
        "rationale": (
            f"在满足防漏检底线的前提下，conf={best['conf']:.2f} 达成最高总 Recall={best['total_recall']:.4f} "
            f"(void={best['per_class']['void']['recall']:.4f}, delam={best['per_class']['delam']['recall']:.4f}, "
            f"white_bump={best['per_class']['white_bump']['recall']:.4f})，同时硬负误杀={best['hard_neg_fp_boxes']} 框，"
            f"总 Precision={best['total_precision']:.4f}。"
        ),
    }


def _archive_error_book(
    model_key: str,
    rec_conf: float,
    sweep_by_conf: dict[float, dict[str, Any]],
    error_root: Path,
    max_per_bucket: int,
) -> dict[str, Any]:
    """归档 FN / FP 画框错题图；若推荐阈值下 0 错题，补充高/低边界档位敏感错题或透明零错题诊断卡。"""
    fn_dir = error_root / model_key / "FN"
    fp_dir = error_root / model_key / "FP"
    fn_dir.mkdir(parents=True, exist_ok=True)
    fp_dir.mkdir(parents=True, exist_ok=True)

    rec_ev = sweep_by_conf[rec_conf]
    sorted_confs = sorted(sweep_by_conf.keys())

    # 1. FN 归档：优先推荐阈值，其次向更高阈值查找最先出现漏检的薄弱样本
    fn_saved = 0
    fn_source_conf = rec_conf
    fn_candidates = [d for d in rec_ev["details"] if d["fn_count"] > 0]
    if not fn_candidates:
        for c in reversed(sorted_confs):
            cands = [d for d in sweep_by_conf[c]["details"] if d["fn_count"] > 0]
            if cands:
                fn_candidates = cands
                fn_source_conf = c
                break

    for d in fn_candidates[:max_per_bucket]:
        vis = _draw_error_tile(
            d["image_path"],
            d,
            f"{model_key} | FN={d['fn_count']} TP={d['tp_count']} FP={d['fp_count']} @conf={fn_source_conf:.2f} | {d['tile_id']}",
        )
        imwrite_png(fn_dir / f"FN_conf{fn_source_conf:.2f}_{d['tile_id']}.png", vis)
        fn_saved += 1

    if fn_saved == 0:
        # 即使在 0.50 仍实现 0 FN，实事求是保存零漏检总结卡 + 最低置信度边界关注图
        low_margin_tiles = []
        for d in rec_ev["details"]:
            if d["tps"]:
                min_c = min(tp["conf"] for tp in d["tps"])
                low_margin_tiles.append((min_c, d))
        low_margin_tiles.sort(key=lambda x: x[0])
        notes = [f"All 6 thresholds ({sorted_confs[0]:.2f}..{sorted_confs[-1]:.2f}) achieved 0 FN!"]
        for mc, d in low_margin_tiles[:3]:
            notes.append(f"Lowest-conf TP margin: {d['tile_id']} min_conf={mc:.3f}")
            vis = _draw_error_tile(
                d["image_path"],
                d,
                f"{model_key} | WATCHLIST(0 FN) min_conf={mc:.3f} @conf={rec_conf:.2f} | {d['tile_id']}",
            )
            imwrite_png(fn_dir / f"WATCH_LOW_CONF_{d['tile_id']}.png", vis)
            fn_saved += 1
        card = _draw_zero_error_card(model_key, "FN", rec_conf, notes)
        imwrite_png(fn_dir / "00_SUMMARY_ZERO_FN.png", card)
        fn_saved += 1

    # 2. FP 归档：优先推荐阈值（硬负误杀优先排前），其次向更低阈值 0.05 查找易误杀边界图
    fp_saved = 0
    fp_source_conf = rec_conf
    fp_candidates = [d for d in rec_ev["details"] if d["fp_count"] > 0]
    if not fp_candidates:
        for c in sorted_confs:
            cands = [d for d in sweep_by_conf[c]["details"] if d["fp_count"] > 0]
            if cands:
                fp_candidates = cands
                fp_source_conf = c
                break

    # 硬负空标签误杀图优先排在前面，便于重点攻关误杀
    fp_candidates.sort(key=lambda d: (not d["is_empty_gt"], -d["fp_count"]))
    for d in fp_candidates[:max_per_bucket]:
        tag = "HARD_NEG_FP" if d["is_empty_gt"] else "FP"
        vis = _draw_error_tile(
            d["image_path"],
            d,
            f"{model_key} | {tag}={d['fp_count']} TP={d['tp_count']} @conf={fp_source_conf:.2f} | {d['tile_id']}",
        )
        imwrite_png(fp_dir / f"{tag}_conf{fp_source_conf:.2f}_{d['tile_id']}.png", vis)
        fp_saved += 1

    if fp_saved == 0:
        card = _draw_zero_error_card(
            model_key,
            "FP",
            rec_conf,
            [f"All 6 thresholds ({sorted_confs[0]:.2f}..{sorted_confs[-1]:.2f}) achieved 0 FP!"],
        )
        imwrite_png(fp_dir / "00_SUMMARY_ZERO_FP.png", card)
        fp_saved += 1

    return {
        "fn_dir_relpath": f"error_book/{model_key}/FN",
        "fp_dir_relpath": f"error_book/{model_key}/FP",
        "fn_archived_files": fn_saved,
        "fp_archived_files": fp_saved,
        "fn_at_recommended_conf": int(rec_ev["total_fn"]),
        "fp_at_recommended_conf": int(rec_ev["total_fp"]),
        "fn_source_conf_used": float(fn_source_conf),
        "fp_source_conf_used": float(fp_source_conf),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 4: 6 档防漏检阈值扫参 + FN/FP 错题本 + 双模型横评")
    parser.add_argument(
        "--config",
        default=str(_DAY4_DIR / "waferYolo_day4_config.yaml"),
        help="Day 4 配置文件路径",
    )
    parser.add_argument("--upstream", default=None, help="覆盖上游 Day 3 训练输出目录")
    parser.add_argument(
        "--model",
        default="both",
        choices=["both", "yolo11n_seg", "yolo26n_seg"],
        help="选择评测模型（默认 both）",
    )
    parser.add_argument("--exp", default=None, help="实验轨名称（不传写 out/baseline；传值写 out/<exp>）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY4_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    upstream_dir = resolve_project_path(args.upstream or cfg["upstream_dir"])
    up_m = load_json(upstream_dir / "manifest.json")
    day2_dir = Path(up_m["upstream_day2_dir"])
    val_img_dir = day2_dir / "images" / "val"
    val_lbl_dir = day2_dir / "labels" / "val"

    confs = [float(x) for x in cfg["conf_thresholds"]]
    iou_match = float(cfg.get("iou_match", 0.45))
    imgsz = int(cfg.get("imgsz", 640))
    max_err_imgs = int(cfg.get("max_error_images_per_bucket", 24))
    policy = cfg.get("recommend_policy", {})
    use_dev = 0 if torch.cuda.is_available() else "cpu"

    selected_models = ["yolo11n_seg", "yolo26n_seg"] if args.model == "both" else [args.model]
    sweep_rows: list[dict[str, Any]] = []
    compare_rows: list[dict[str, Any]] = []
    recommended: dict[str, Any] = {}
    error_book_summary: dict[str, Any] = {}

    for mkey in selected_models:
        wpath = upstream_dir / up_m["models"][mkey]["best_pt_relpath"]
        if not wpath.is_file():
            raise FileNotFoundError(f"找不到模型权重: {wpath}")

        sweep_list: list[dict[str, Any]] = []
        sweep_by_conf: dict[float, dict[str, Any]] = {}

        for c in confs:
            ev = evaluate_model_on_val(
                weights_path=wpath,
                val_images_dir=val_img_dir,
                val_labels_dir=val_lbl_dir,
                conf=c,
                iou_match=iou_match,
                imgsz=imgsz,
                device=use_dev,
                collect_details=True,
            )
            # 计算所有预测框的平均置信度（准确反映阈值过滤的细粒度变化）
            all_confs = [
                p["conf"]
                for d in ev["details"]
                for p in (d["tps"] + d["fps"])
            ]
            mean_pred_conf = round(float(np.mean(all_confs)), 5) if all_confs else 0.0
            ev["mean_pred_conf"] = mean_pred_conf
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
                "hard_neg_fp_boxes": ev["hard_neg_fp_boxes"],
                "hard_neg_fp_tiles": ev["hard_neg_fp_tiles"],
                "mean_pred_conf": mean_pred_conf,
                "avg_infer_ms": ev["avg_infer_ms"],
            })
            print(
                f"[Day 4 | {track} | {mkey} | conf={c:.2f}] "
                f"R={ev['total_recall']:.4f} (void={pc['void']['recall']:.3f}, delam={pc['delam']['recall']:.3f}, wb={pc['white_bump']['recall']:.3f}) "
                f"P={ev['total_precision']:.4f} FP={ev['total_fp']} HN_FP={ev['hard_neg_fp_boxes']} "
                f"FN={ev['total_fn']} pred={ev['total_pred']} {ev['avg_infer_ms']}ms"
            )

        rec = _select_recommended_threshold(sweep_list, policy)
        recommended[mkey] = rec
        rec_c = rec["recommended_conf"]

        eb = _archive_error_book(
            model_key=mkey,
            rec_conf=rec_c,
            sweep_by_conf=sweep_by_conf,
            error_root=out_dir / "error_book",
            max_per_bucket=max_err_imgs,
        )
        error_book_summary[mkey] = eb

        # 在固定基准阈值 conf=0.15 及推荐阈值汇总横评行
        ev_015 = sweep_by_conf.get(0.15, sweep_by_conf[rec_c])
        compare_rows.append({
            "model": mkey,
            "head_type": ev_015["head_type"],
            "nms_mode": "NMS-free (end2end)" if ev_015["head_type"] == "Segment26" else "Standard NMS",
            "recommended_conf": f"{rec_c:.2f}",
            "recall_at_015": ev_015["total_recall"],
            "precision_at_015": ev_015["total_precision"],
            "fp_at_015": ev_015["total_fp"],
            "fn_at_015": ev_015["total_fn"],
            "hard_neg_fp_at_015": ev_015["hard_neg_fp_boxes"],
            "recall_at_rec": rec["total_recall"],
            "precision_at_rec": rec["total_precision"],
            "fp_at_rec": rec["total_fp"],
            "fn_at_rec": rec["total_fn"],
            "hard_neg_fp_at_rec": rec["hard_neg_fp_boxes"],
            "avg_infer_ms": ev_015["avg_infer_ms"],
            "fps": round(1000.0 / max(0.1, ev_015["avg_infer_ms"]), 2),
        })

    # 写出 6 档扫参 CSV
    sweep_csv = out_dir / "waferYolo_threshold_sweep.csv"
    sweep_csv.parent.mkdir(parents=True, exist_ok=True)
    with sweep_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    # 写出双模型横评 CSV
    compare_csv = out_dir / "waferYolo_compare_models.csv"
    with compare_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(compare_rows[0].keys()))
        writer.writeheader()
        writer.writerows(compare_rows)

    # 写出推荐阈值 JSON
    rec_json_path = out_dir / "waferYolo_recommended_thresholds.json"
    rec_payload = {
        "schema": "waferYolo_recommended_thresholds_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "policy_principle": "宁可误杀绝不放过（优先满足三类与总 Recall 硬底线，再优选硬负误杀更低的高置信度档位）",
        "preprocess_yaml_sha256": up_m["preprocess_yaml_sha256"],
        "models": recommended,
    }
    save_json(rec_json_path, rec_payload)

    # 写出 Day 4 manifest.json
    manifest = {
        "schema": "waferYolo_day4_manifest_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day3_dir": str(upstream_dir),
        "upstream_day2_dir": str(day2_dir),
        "pixel_size_um": float(up_m["pixel_size_um"]),
        "preprocess_yaml_path": up_m["preprocess_yaml_path"],
        "preprocess_yaml_sha256": up_m["preprocess_yaml_sha256"],
        "conf_thresholds": confs,
        "models_evaluated": selected_models,
        "threshold_sweep_csv": "waferYolo_threshold_sweep.csv",
        "compare_models_csv": "waferYolo_compare_models.csv",
        "recommended_thresholds_json": "waferYolo_recommended_thresholds.json",
        "error_book": error_book_summary,
    }
    save_json(out_dir / "manifest.json", manifest)

    base_m_path = _DAY4_DIR / "out" / "baseline" / "manifest.json"
    if track != "baseline" and base_m_path.is_file():
        bm = load_json(base_m_path)
        save_json(
            out_dir / "exp_vs_baseline.json",
            {
                "exp_track": track,
                "baseline_error_book": bm.get("error_book"),
                "exp_error_book": error_book_summary,
                "exp_recommended": recommended,
            },
        )

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 4 | baseline] 已冻结基线指纹: {sha_file}")

    print(
        f"[Day 4 | {track}] 完成！扫参表={sweep_csv.name}，横评表={compare_csv.name}，"
        f"推荐阈值={ {k: v['recommended_conf'] for k, v in recommended.items()} }"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
