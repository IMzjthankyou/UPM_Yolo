# -*- coding: utf-8 -*-
"""
waferYolo_quant_onnx.py — Day 5 v2（双 ONNX 导出 + 分级 YAML 锁 + 整片去重定量 + 影子运行漂移监控）

v2 核心升级：
1. 接入 waferYolo_yaml_policy 分级指纹核验：
   - L1 像素形态红线改动（如 usmAmount） -> RED_ABORT 硬熔断拒绝推理
   - 仅 L2 告警门禁黄线改动（如 bubbleAlertAreaPx） -> YELLOW_WARN 打黄牌审计日志，产线继续推理不停机！
2. 补齐整片晶圆级全局坐标拼回与去重定量（waferYolo_wafer_level_report.csv），量化对比未去重瓦片和与整片去重面积。
3. 新增 --shadow-mode（影子运行模式）：不中断产线，结合 Day 4 三区路由（PASS / REVIEW / REJECT）
   与输入图像分布漂移监测（均值/标准差 Z-Score），自动写出 waferYolo_shadow_audit.json 并将灰区图入队 shadow_review_queue/。
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

_DAY5_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY5_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    assert_baseline_not_frozen,
    compute_file_sha256,
    imread_gray_u8,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    write_baseline_sha256,
)
from waferYolo_bridge.waferYolo_schema import (
    assert_contract,
    extract_yaml_lineage,
    validate_pixel_size_ssot,
)
from waferYolo_bridge.waferYolo_yaml_policy import (
    TieredYamlCheckResult,
    verify_tiered_yaml_policy,
)
from waferYolo_day5_quant_onnx.waferYolo_wafer_stitch_quant import (
    stitch_and_quantify_wafers,
    write_wafer_level_report_csv,
)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.70) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thr]
    return keep


def inspect_onnx_decoder_mode(output0_shape: list[int], output1_shape: list[int], nc: int = 3) -> str:
    nm = int(output1_shape[1]) if len(output1_shape) == 4 else 32
    if len(output0_shape) == 3 and int(output0_shape[2]) == 6 + nm:
        return "nms_free_end2end"
    if len(output0_shape) == 3 and int(output0_shape[1]) == 4 + nc + nm:
        return "standard_nms"
    raise ValueError(f"无法识别的 ONNX 输出形状: out0={output0_shape}, out1={output1_shape}")


def decode_onnx_seg_outputs(
    outputs: list[np.ndarray],
    img_size: int = 640,
    conf: float = 0.15,
    iou_nms: float = 0.70,
    nc: int = 3,
    return_masks: bool = False,
) -> dict[str, Any]:
    out0 = outputs[0]
    proto = outputs[1][0]
    nm, ph, pw = proto.shape
    mode = inspect_onnx_decoder_mode(list(out0.shape), list(outputs[1].shape), nc=nc)

    if mode == "nms_free_end2end":
        det = out0[0]
        keep = det[det[:, 4] >= conf]
        boxes, scores, cls_ids, mcoeffs = keep[:, :4], keep[:, 4], keep[:, 5].astype(int), keep[:, 6:]
    else:
        arr = out0[0].T
        cls_probs = arr[:, 4 : 4 + nc]
        cls_ids_all = np.argmax(cls_probs, axis=1)
        scores_all = cls_probs[np.arange(len(arr)), cls_ids_all]
        mc = scores_all >= conf
        if not np.any(mc):
            empty_u = np.zeros((img_size, img_size), dtype=bool)
            res = {
                "decoder_mode": mode,
                "num_instances": 0,
                "max_conf": 0.0,
                "classes": [],
                "class_set": [],
                "total_area_px": 0,
                "per_class_area_px": {cname: 0 for cname in CLASS_NAMES.values()},
                "instances": [],
            }
            if return_masks:
                res["union_all_mask"] = empty_u
                res["union_cls_masks"] = {cid: empty_u.copy() for cid in CLASS_NAMES}
            return res
        arr_f = arr[mc]
        scores_f = scores_all[mc]
        cls_f = cls_ids_all[mc]
        xyxy = np.stack(
            [arr_f[:, 0] - arr_f[:, 2] * 0.5, arr_f[:, 1] - arr_f[:, 3] * 0.5, arr_f[:, 0] + arr_f[:, 2] * 0.5, arr_f[:, 1] + arr_f[:, 3] * 0.5],
            axis=1,
        )
        kidx = _nms_xyxy(xyxy + cls_f[:, None].astype(np.float32) * 4096.0, scores_f, iou_thr=iou_nms)
        boxes, scores, cls_ids, mcoeffs = xyxy[kidx], scores_f[kidx], cls_f[kidx], arr_f[kidx, 4 + nc :]

    union_all = np.zeros((img_size, img_size), dtype=bool)
    union_cls = {cid: np.zeros((img_size, img_size), dtype=bool) for cid in CLASS_NAMES}
    proto_flat = proto.reshape(nm, -1)
    instances = []

    for i in range(len(boxes)):
        cid = int(cls_ids[i])
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        logits_small = (mcoeffs[i] @ proto_flat).reshape(ph, pw)
        # 与 Ultralytics ops.process_mask 像素级对齐：先在 160x160 上做 sigmoid，再双线性上采样至 640x640，
        # 并使用与 PyTorch crop_mask (r >= x1 & r < x2) 完全一致的 ceil 边界切片
        prob_small = 1.0 / (1.0 + np.exp(-np.clip(logits_small, -30.0, 30.0)))
        prob_full = cv2.resize(prob_small, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        ix1, iy1 = max(0, int(np.ceil(x1))), max(0, int(np.ceil(y1)))
        ix2, iy2 = min(img_size, int(np.ceil(x2))), min(img_size, int(np.ceil(y2)))
        area_inst = 0
        if ix2 > ix1 and iy2 > iy1:
            sub = prob_full[iy1:iy2, ix1:ix2] > 0.5
            area_inst = int(sub.sum())
            union_all[iy1:iy2, ix1:ix2] |= sub
            if cid in union_cls:
                union_cls[cid][iy1:iy2, ix1:ix2] |= sub
        instances.append({
            "class_id": cid,
            "class_name": CLASS_NAMES.get(cid, str(cid)),
            "conf": round(float(scores[i]), 4),
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "area_px": area_inst,
        })

    out_dict = {
        "decoder_mode": mode,
        "num_instances": len(instances),
        "max_conf": round(float(scores.max()), 4) if len(scores) > 0 else 0.0,
        "classes": sorted(int(c) for c in cls_ids.tolist()),
        "class_set": sorted({int(c) for c in cls_ids.tolist()}),
        "total_area_px": int(union_all.sum()),
        "per_class_area_px": {CLASS_NAMES[cid]: int(union_cls[cid].sum()) for cid in CLASS_NAMES},
        "instances": instances,
    }
    if return_masks:
        out_dict["union_all_mask"] = union_all
        out_dict["union_cls_masks"] = union_cls
    return out_dict


def run_onnx_with_tiered_yaml_guard(
    meta_path: str | Path,
    model_key: str,
    image_path: str | Path,
    current_yaml_path: str | Path | None = None,
    conf: float = 0.15,
    iou_nms: float = 0.70,
    session: ort.InferenceSession | None = None,
    return_masks: bool = False,
    shadow_mode: bool = False,
) -> dict[str, Any]:
    """
    受分级 YAML 策略（L1 红牌熔断 / L2 黄牌告警放行）+ 输入尺寸安检保护的 ONNX 推理入口。
    """
    mp = Path(meta_path).resolve()
    meta = load_json(mp)
    yaml_to_check = current_yaml_path or meta["preprocess_yaml_path"]
    yaml_check: TieredYamlCheckResult = verify_tiered_yaml_policy(
        meta,
        yaml_to_check,
        raise_on_red=(not shadow_mode),
    )

    m_info = meta["models"][model_key]
    onnx_path = mp.parent / m_info["onnx_relpath"]
    imgsz = int(meta["imgsz"])
    pixel_size_um = float(meta["pixel_size_um"])
    um2_per_px = pixel_size_um * pixel_size_um

    img = imread_gray_u8(image_path)
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError(f"[输入格式熔断] 仅接受单通道 uint8，实际 {img.shape} {img.dtype}")
    if img.shape != (imgsz, imgsz):
        raise ValueError(f"[输入尺寸熔断] 期望 ({imgsz}, {imgsz})，实际 {img.shape}: {image_path}")

    # 输入分布漂移监测（与基线有效晶圆区灰度均值/标准差做 Z-Score 对比）
    active_pixels = img[img > 5]
    cur_mean = float(np.mean(active_pixels)) if len(active_pixels) > 0 else 0.0
    cur_std = float(np.std(active_pixels)) if len(active_pixels) > 0 else 0.0
    bstats = meta.get("baseline_input_stats", {})
    b_mean = float(bstats.get("active_gray_mean", cur_mean))
    b_mean_sd = max(2.0, float(bstats.get("active_gray_mean_std_across_tiles", 5.0)))
    drift_z = round(abs(cur_mean - b_mean) / b_mean_sd, 3)

    sess = session or ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rgb = np.stack([img, img, img], axis=0).astype(np.float32) / 255.0
    t0 = time.perf_counter()
    outs = sess.run(None, {sess.get_inputs()[0].name: rgb[None, ...]})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    dec = decode_onnx_seg_outputs(outs, img_size=imgsz, conf=conf, iou_nms=iou_nms, nc=len(CLASS_NAMES), return_masks=return_masks)
    total_px = dec["total_area_px"]
    wafer_px = max(1, int(len(active_pixels)))

    dec["yaml_policy_level"] = yaml_check.level
    dec["yaml_policy_message"] = yaml_check.message
    dec["yaml_changed_l1"] = yaml_check.changed_l1_keys
    dec["yaml_changed_l2"] = yaml_check.changed_l2_keys
    dec["input_drift"] = {
        "active_gray_mean": round(cur_mean, 2),
        "active_gray_std": round(cur_std, 2),
        "mean_drift_zscore": drift_z,
        "drift_alert": bool(drift_z > 3.0),
    }
    dec["elapsed_ms"] = round(elapsed_ms, 3)
    dec["pixel_size_um"] = pixel_size_um
    dec["total_area_um2"] = round(total_px * um2_per_px, 2)
    dec["per_class_area_um2"] = {cname: round(px * um2_per_px, 2) for cname, px in dec["per_class_area_px"].items()}
    dec["tile_area_ratio_pct"] = round(total_px / float(imgsz * imgsz) * 100.0, 4)
    dec["wafer_area_ratio_pct"] = round(total_px / float(wafer_px) * 100.0, 4)
    return dec


def _eval_pt_union_area(model: YOLO, image_path: Path, imgsz: int, conf: float, pixel_size_um: float) -> dict[str, Any]:
    r0 = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, verbose=False)[0]
    if r0.boxes is None or len(r0.boxes) == 0 or r0.masks is None:
        return {"classes": [], "class_set": [], "total_area_px": 0, "total_area_um2": 0.0}
    cls_list = sorted(r0.boxes.cls.detach().cpu().numpy().astype(int).tolist())
    union_px = int((r0.masks.data.detach().cpu().numpy() > 0.5).any(axis=0).sum())
    return {
        "classes": cls_list,
        "class_set": sorted(set(cls_list)),
        "total_area_px": union_px,
        "total_area_um2": round(union_px * (pixel_size_um ** 2), 2),
    }


def _export_single_onnx(
    pt_path: Path,
    dst_onnx: Path,
    model_key: str,
    imgsz: int,
    opset: int,
    yolo26_nms_align: bool = False,
) -> dict[str, Any]:
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"waferYolo_v2_export_{model_key}_") as td_str:
        tmp_pt = Path(td_str) / "best.pt"
        shutil.copy2(pt_path, tmp_pt)
        m = YOLO(str(tmp_pt))
        kw: dict[str, Any] = {"format": "onnx", "imgsz": imgsz, "opset": opset, "simplify": False, "dynamic": False}
        if model_key == "yolo26n_seg":
            # P0 根因修复：Ultralytics Segment26 训练/预测默认走 one2many 分支；
            # nms=True 导出端到端 [1,1000,38]（内置图内 NMS 且与 .pt 分数 0.0001 对齐），
            # nms=False 导出 one2one 分支 [1,1000,38]（兼容 baseline 复现）。
            kw["nms"] = bool(yolo26_nms_align)
        exported = Path(m.export(**kw))
        shutil.copy2(exported, dst_onnx)

    sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    in_info = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()]
    out_info = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]
    mode = inspect_onnx_decoder_mode(out_info[0]["shape"], out_info[1]["shape"], nc=len(CLASS_NAMES))
    return {
        "model_key": model_key,
        "source_pt_path": str(pt_path),
        "source_pt_sha256": compute_file_sha256(pt_path),
        "onnx_relpath": f"{model_key}/best.onnx",
        "onnx_sha256": compute_file_sha256(dst_onnx),
        "onnx_size_bytes": dst_onnx.stat().st_size,
        "inputs": in_info,
        "outputs": out_info,
        "decoder_mode": mode,
        "yolo26_nms_aligned": bool(yolo26_nms_align) if model_key == "yolo26n_seg" else False,
    }


def _compute_baseline_input_stats(val_img_paths: list[Path]) -> dict[str, float]:
    means, stds = [], []
    for p in val_img_paths:
        arr = imread_gray_u8(p)
        act = arr[arr > 5]
        if len(act) > 100:
            means.append(float(np.mean(act)))
            stds.append(float(np.std(act)))
    return {
        "active_gray_mean": round(float(np.mean(means)), 3) if means else 100.0,
        "active_gray_mean_std_across_tiles": round(float(np.std(means)), 3) if means else 5.0,
        "active_gray_std_median": round(float(np.median(stds)), 3) if stds else 15.0,
        "sample_tile_count": len(means),
    }


def run_shadow_audit(
    meta_path: Path,
    triage_path: Path,
    val_img_paths: list[Path],
    current_yaml_path: Path,
    out_dir: Path,
    model_key: str = "yolo26n_seg",
) -> Path:
    """影子运行模式（Shadow Mode）：只落盘审计与漂移报告，把灰区图入队待人工复判，绝不停产线。"""
    meta = load_json(meta_path)
    triage = load_json(triage_path)
    t_low = float(triage.get("t_low", 0.15))
    t_high = float(triage.get("t_high", 0.50))

    onnx_p = meta_path.parent / meta["models"][model_key]["onnx_relpath"]
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    queue_dir = out_dir / "shadow_review_queue"
    queue_dir.mkdir(parents=True, exist_ok=True)

    counts = {"PASS": 0, "REVIEW": 0, "REJECT": 0}
    drift_alerts = 0
    yaml_levels: set[str] = set()
    items = []

    for img_p in val_img_paths:
        res = run_onnx_with_tiered_yaml_guard(
            meta_path=meta_path,
            model_key=model_key,
            image_path=img_p,
            current_yaml_path=current_yaml_path,
            conf=min(0.05, t_low),
            iou_nms=float(meta["default_iou_nms"]),
            session=sess,
            shadow_mode=True,
        )
        yaml_levels.add(res["yaml_policy_level"])
        if res["input_drift"]["drift_alert"]:
            drift_alerts += 1
        mc = float(res["max_conf"])
        if mc < t_low:
            decision = "PASS"
        elif mc < t_high:
            decision = "REVIEW"
            shutil.copy2(img_p, queue_dir / img_p.name)
        else:
            decision = "REJECT"
        counts[decision] += 1
        items.append({
            "tile_id": img_p.stem,
            "decision": decision,
            "max_conf": mc,
            "num_instances": res["num_instances"],
            "total_area_um2": res["total_area_um2"],
            "drift_zscore": res["input_drift"]["mean_drift_zscore"],
            "yaml_policy_level": res["yaml_policy_level"],
        })

    audit_path = out_dir / "waferYolo_shadow_audit.json"
    save_json(
        audit_path,
        {
            "schema": "waferYolo_shadow_audit_v2",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "shadow_mode": True,
            "line_halted": False,
            "model_key": model_key,
            "t_low": t_low,
            "t_high": t_high,
            "yaml_policy_levels_seen": sorted(yaml_levels),
            "total_tiles": len(val_img_paths),
            "routing_counts": counts,
            "review_queue_count": counts["REVIEW"],
            "drift_alert_tiles": drift_alerts,
            "items": items,
        },
    )
    print(
        f"[Day 5 v2 | SHADOW MODE] 不停机审计完成 | model={model_key} | "
        f"routing={counts} | drift_alerts={drift_alerts} | yaml_levels={sorted(yaml_levels)} | audit={audit_path}"
    )
    return audit_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 5 v2: 整片去重定量 + 双 ONNX + 分级 YAML 锁 + 影子模式")
    parser.add_argument("--config", default=str(_DAY5_DIR / "waferYolo_day5_config.yaml"))
    parser.add_argument("--upstream-day3", default=None)
    parser.add_argument("--upstream-day4", default=None)
    parser.add_argument("--exp", default=None)
    parser.add_argument("--shadow-mode", action="store_true", help="仅运行影子模式审计（依托已有 baseline/exp 导出产物）")
    parser.add_argument("--yaml-override", default=None, help="影子模式时可传入待测 YAML 观察 L2 黄牌放行")
    parser.add_argument("--yolo26-nms-align", action="store_true", help="P0优化：yolo26n_seg 导出 nms=True 图内NMS端到端分支，与.pt精确对齐")
    parser.add_argument("--min-area-px", type=int, default=0, help="P0优化：整片去重后物理最小有效面积滤波门槛（像素，0=关闭）")
    parser.add_argument("--ssot-strict", action="store_true", help="P0优化：启用 pixel_size_um 与 YAML stepX/Y 单一信源强校验")
    parser.add_argument("--allow-step-override", action="store_true", help="仿真模式显式授权覆盖 YAML 步距（须配合 --override-reason）")
    parser.add_argument("--override-reason", default="", help="覆盖 YAML 步距的审计说明")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY5_DIR, args.exp)
    d3_dir = resolve_project_path(args.upstream_day3 or cfg["upstream_day3_dir"])
    d4_dir = resolve_project_path(args.upstream_day4 or cfg["upstream_day4_dir"])
    d3_m = load_json(d3_dir / "manifest.json")
    assert_contract(d3_m, "waferYolo_day3_manifest_v2")
    lineage = extract_yaml_lineage(d3_m)

    d2_dir = Path(d3_m["upstream_day2_dir"])
    d2_m = load_json(d2_dir / "manifest.json")
    assert_contract(d2_m, "waferYolo_day2_manifest_v2")
    d1_dir = Path(d2_m["upstream_day1_dir"])

    val_img_dir = d2_dir / "images" / "val"
    val_lbl_dir = d2_dir / "labels" / "val"
    all_val_tiles = sorted(val_img_dir.glob("*.png"))

    # 独立影子模式快捷入口（不触碰基线冻结文件，直接写进 --exp 目录或指定目录）
    if args.shadow_mode:
        base_meta = _DAY5_DIR / "out" / "baseline" / "waferYolo_model_meta.json"
        triage_p = d4_dir / "waferYolo_triage_policy.json"
        yaml_p = Path(args.yaml_override).resolve() if args.yaml_override else Path(lineage["preprocess_yaml_path"]).resolve()
        shadow_out = out_dir if track != "baseline" else (_DAY5_DIR / "out" / "exp_shadow_audit")
        shadow_out.mkdir(parents=True, exist_ok=True)
        run_shadow_audit(base_meta, triage_p, all_val_tiles, yaml_p, shadow_out, model_key="yolo26n_seg")
        return 0

    assert_baseline_not_frozen(out_dir, track)

    pixel_size_um = float(d3_m["pixel_size_um"])
    ssot_audit = None
    if args.ssot_strict:
        ssot_audit = validate_pixel_size_ssot(
            pixel_size_um=pixel_size_um,
            l1_snapshot=lineage.get("l1_snapshot", {}),
            allow_override=args.allow_step_override,
            override_reason=args.override_reason,
        )
        print(f"[Day 5 v2 | SSOT] {ssot_audit['status']} | yolo={pixel_size_um}um vs yaml=({ssot_audit['yaml_step_x_um']}, {ssot_audit['yaml_step_y_um']})um")

    imgsz = int(cfg.get("imgsz", 640))
    conf = float(cfg.get("conf", 0.15))
    iou_nms = float(cfg.get("iou_nms", 0.70))
    opset = int(cfg.get("opset", 17))
    pre_yaml_path = Path(lineage["preprocess_yaml_path"]).resolve()

    models_meta: dict[str, Any] = {}
    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        pt_p = d3_dir / d3_m["models"][mkey]["best_pt_relpath"]
        minfo = _export_single_onnx(
            pt_p,
            out_dir / mkey / "best.onnx",
            model_key=mkey,
            imgsz=imgsz,
            opset=opset,
            yolo26_nms_align=bool(args.yolo26_nms_align),
        )
        models_meta[mkey] = minfo
        print(f"[Day 5 v2 | {track}] 导出 {mkey}/best.onnx | outputs={[o['shape'] for o in minfo['outputs']]} | mode={minfo['decoder_mode']}")

    b_stats = _compute_baseline_input_stats(all_val_tiles)
    meta_path = out_dir / "waferYolo_model_meta.json"
    model_meta = {
        "schema": "waferYolo_model_meta_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "pixel_size_um": pixel_size_um,
        "imgsz": imgsz,
        "default_conf": conf,
        "default_iou_nms": iou_nms,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        **lineage,
        "baseline_input_stats": b_stats,
        "models": models_meta,
    }
    if ssot_audit is not None:
        model_meta["pixel_size_ssot"] = ssot_audit
    assert_contract(model_meta, "waferYolo_model_meta_v2")
    save_json(meta_path, model_meta)

    tile_origin_map = {t["tile_id"]: t["origin_xy"] for t in d2_m["tiles"]}
    wafer_geoms = d2_m["wafer_geometries"]

    quant_rows: list[dict[str, Any]] = []
    wafer_rows_all: list[dict[str, Any]] = []
    parity_summary: dict[str, Any] = {}

    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        pt_p = d3_dir / d3_m["models"][mkey]["best_pt_relpath"]
        onnx_p = out_dir / models_meta[mkey]["onnx_relpath"]
        m_pt = YOLO(str(pt_p))
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

        tot_pt_um2, tot_ox_um2 = 0.0, 0.0
        cls_matches, def_cnt, total_ms = 0, 0, 0.0
        wafer_tile_preds: list[dict[str, Any]] = []

        for img_p in all_val_tiles:
            stem = img_p.stem
            wid = stem.split("_r")[0]
            has_gt = (val_lbl_dir / f"{stem}.txt").stat().st_size > 0

            ox_res = run_onnx_with_tiered_yaml_guard(
                meta_path=meta_path,
                model_key=mkey,
                image_path=img_p,
                current_yaml_path=pre_yaml_path,
                conf=conf,
                iou_nms=iou_nms,
                session=sess,
                return_masks=True,
            )
            wafer_tile_preds.append({
                "wafer_id": wid,
                "tile_id": stem,
                "origin_xy": tile_origin_map[stem],
                "tile_size": imgsz,
                "tile_area_px": ox_res["total_area_px"],
                "union_all_mask": ox_res["union_all_mask"],
                "union_cls_masks": ox_res["union_cls_masks"],
            })

            if not has_gt:
                continue
            def_cnt += 1
            pt_res = _eval_pt_union_area(m_pt, img_p, imgsz=imgsz, conf=conf, pixel_size_um=pixel_size_um)
            pt_um2, ox_um2 = pt_res["total_area_um2"], ox_res["total_area_um2"]
            err_pct = abs(ox_um2 - pt_um2) / max(1.0, pt_um2) * 100.0
            cmatch = pt_res["class_set"] == ox_res["class_set"]
            if cmatch:
                cls_matches += 1
            tot_pt_um2 += pt_um2
            tot_ox_um2 += ox_um2
            total_ms += ox_res["elapsed_ms"]

            quant_rows.append({
                "model": mkey,
                "decoder_mode": ox_res["decoder_mode"],
                "tile_id": stem,
                "wafer_id": wid,
                "num_instances": ox_res["num_instances"],
                "classes_detected": ";".join(CLASS_NAMES[c] for c in ox_res["class_set"]),
                "void_area_um2": ox_res["per_class_area_um2"]["void"],
                "delam_area_um2": ox_res["per_class_area_um2"]["delam"],
                "white_bump_area_um2": ox_res["per_class_area_um2"]["white_bump"],
                "total_defect_area_px": ox_res["total_area_px"],
                "total_defect_area_um2": ox_um2,
                "tile_area_ratio_pct": ox_res["tile_area_ratio_pct"],
                "wafer_area_ratio_pct": ox_res["wafer_area_ratio_pct"],
                "pt_total_area_um2": pt_um2,
                "onnx_vs_pt_area_err_pct": round(err_pct, 3),
                "classes_match_pt": cmatch,
            })

        # 整片晶圆级坐标拼回与去重面积定量（支持 P0 最小有效面积滤波）！
        w_rows = stitch_and_quantify_wafers(
            model_key=mkey,
            wafer_geometries=wafer_geoms,
            tile_predictions=wafer_tile_preds,
            day1_dir=d1_dir,
            pixel_size_um=pixel_size_um,
            overlay_out_dir=out_dir / "wafer_overlays" / mkey,
            min_area_px=int(args.min_area_px),
        )
        wafer_rows_all.extend(w_rows)

        pos_w = [r for r in w_rows if not r["is_hard_negative"]]
        sum_gt_w = sum(r["gt_wafer_area_um2"] for r in pos_w)
        sum_dedup_w = sum(r["wafer_dedup_area_um2"] for r in pos_w)
        sum_naive_w = sum(r["naive_tile_sum_um2"] for r in pos_w)

        total_err_pct = abs(tot_ox_um2 - tot_pt_um2) / max(1.0, tot_pt_um2) * 100.0
        parity_summary[mkey] = {
            "decoder_mode": models_meta[mkey]["decoder_mode"],
            "defective_tiles_evaluated": def_cnt,
            "class_set_match_count": cls_matches,
            "class_set_match_rate": round(cls_matches / max(1, def_cnt), 4),
            "pt_total_area_um2": round(tot_pt_um2, 2),
            "onnx_total_area_um2": round(tot_ox_um2, 2),
            "total_area_err_pct": round(total_err_pct, 4),
            "avg_onnx_cpu_ms": round(total_ms / max(1, def_cnt), 2),
            "wafer_level_quant": {
                "positive_val_wafers": len(pos_w),
                "sum_gt_wafer_area_um2": round(sum_gt_w, 2),
                "sum_dedup_wafer_area_um2": round(sum_dedup_w, 2),
                "sum_naive_tile_sum_um2": round(sum_naive_w, 2),
                "naive_overcount_inflation_pct": round((sum_naive_w - sum_dedup_w) / max(1.0, sum_dedup_w) * 100.0, 2),
                "dedup_vs_gt_err_pct": round(abs(sum_dedup_w - sum_gt_w) / max(1.0, sum_gt_w) * 100.0, 2),
                "naive_vs_gt_err_pct": round(abs(sum_naive_w - sum_gt_w) / max(1.0, sum_gt_w) * 100.0, 2),
            },
        }
        wq = parity_summary[mkey]["wafer_level_quant"]
        print(
            f"[Day 5 v2 | {track} | {mkey}] ONNX vs .pt: err={total_err_pct:.3f}% cls={cls_matches}/{def_cnt} | "
            f"整片去重={wq['sum_dedup_wafer_area_um2']:.0f}um² vs 未去重瓦片和={wq['sum_naive_tile_sum_um2']:.0f}um² "
            f"(未去重虚高 +{wq['naive_overcount_inflation_pct']:.1f}%) vs GT={wq['sum_gt_wafer_area_um2']:.0f}um² "
            f"(去重误差 {wq['dedup_vs_gt_err_pct']:.2f}% vs 未去重误差 {wq['naive_vs_gt_err_pct']:.2f}%)"
        )

    with (out_dir / "waferYolo_quant_report.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(quant_rows[0].keys()))
        w.writeheader()
        w.writerows(quant_rows)

    write_wafer_level_report_csv(out_dir / "waferYolo_wafer_level_report.csv", wafer_rows_all)

    save_json(
        out_dir / "waferYolo_onnx_vs_pt.json",
        {
            "schema": "waferYolo_onnx_vs_pt_v2",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pixel_size_um": pixel_size_um,
            "conf": conf,
            "l1_pixel_sha256": lineage["l1_pixel_sha256"],
            "l2_alert_sha256": lineage["l2_alert_sha256"],
            "summary": parity_summary,
        },
    )

    manifest = {
        "schema": "waferYolo_day5_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day3_dir": str(d3_dir),
        "upstream_day4_dir": str(d4_dir),
        "upstream_day2_dir": str(d2_dir),
        "pixel_size_um": pixel_size_um,
        **lineage,
        "model_meta_json": "waferYolo_model_meta.json",
        "quant_report_csv": "waferYolo_quant_report.csv",
        "wafer_level_report_csv": "waferYolo_wafer_level_report.csv",
        "onnx_vs_pt_json": "waferYolo_onnx_vs_pt.json",
        "parity_summary": parity_summary,
        "p0_options": {
            "yolo26_nms_align": bool(args.yolo26_nms_align),
            "min_area_px": int(args.min_area_px),
            "pixel_size_ssot": ssot_audit,
        },
    }
    assert_contract(manifest, "waferYolo_day5_manifest_v2")
    save_json(out_dir / "manifest.json", manifest)

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 5 v2 | baseline] 已冻结基线指纹: {sha_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
