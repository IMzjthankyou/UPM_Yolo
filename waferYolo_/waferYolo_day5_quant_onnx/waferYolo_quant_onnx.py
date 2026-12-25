# -*- coding: utf-8 -*-
"""
waferYolo_quant_onnx.py — Day 5 物理面积定量、双 ONNX 导出与 YAML 指纹强绑定推理引擎

核心功能：
1. 导出双份 best.onnx：
   - yolo11n_seg -> out/<track>/yolo11n_seg/best.onnx（常规检测头，实测输出 (1, 39, 8400) + (1, 32, 160, 160)，需类感知 NMS）
   - yolo26n_seg -> out/<track>/yolo26n_seg/best.onnx（端到端免 NMS 头 nms=False，实测输出 (1, 1000, 38) + (1, 32, 160, 160)，免 NMS 直解）
2. 自动按实测 ONNX 输出张量 shape 分派对应解码器（standard_nms / nms_free_end2end）。
3. 生成 waferYolo_model_meta.json，将 preprocess_yaml_sha256 与两份 best.onnx 强绑定；
   提供 run_onnx_with_yaml_guard(...)：推理前强制重算当前预处理 YAML 的 SHA-256 指纹与输入尺寸校验，
   一旦 YAML 被改动（例如改了 usmAmount）或输入尺寸不合法，立即熔断报错拒绝推理！
4. 按 pixel_size_um (6.0 um/px -> 36.0 um²/px) 计算每张含缺陷验证图的分缺陷与总像素并集面积（um²）与占比，
   与各自 best.pt 实跑对比，写出 waferYolo_quant_report.csv、waferYolo_onnx_vs_pt.json 与 manifest.json。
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


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.70) -> list[int]:
    """纯 NumPy NMS（供常规多候选头 yolo11n_seg ONNX 解码使用）。"""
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
    """
    根据实测 ONNX 输出张量 shape 自动识别检测头类型：
    - 常规头 (YOLO11-Seg): output0=[1, 4+nc+nm, N] (例如 [1, 39, 8400]) -> standard_nms
    - 免 NMS 端到端头 (YOLO26-Seg): output0=[1, max_det, 6+nm] (例如 [1, 1000, 38]) -> nms_free_end2end
    """
    nm = int(output1_shape[1]) if len(output1_shape) == 4 else 32
    if len(output0_shape) == 3 and int(output0_shape[2]) == 6 + nm:
        return "nms_free_end2end"
    if len(output0_shape) == 3 and int(output0_shape[1]) == 4 + nc + nm:
        return "standard_nms"
    raise ValueError(f"无法识别的 YOLO-Seg ONNX 输出形状: out0={output0_shape}, out1={output1_shape}")


def decode_onnx_seg_outputs(
    outputs: list[np.ndarray],
    img_size: int = 640,
    conf: float = 0.15,
    iou_nms: float = 0.70,
    nc: int = 3,
) -> dict[str, Any]:
    """
    按实测输出张量形状分支解码 ONNX 分割结果：
    - standard_nms: 转 xyxy + 类感知偏移 NMS + 原型掩膜线性组合上采样
    - nms_free_end2end: 免 NMS 直接按置信度过滤 + 原型掩膜线性组合上采样
    面积按像素并集（union）计算，杜绝重叠掩膜二次重复计面积。
    """
    out0 = outputs[0]
    proto = outputs[1][0]  # [nm, ph, pw]
    nm, ph, pw = proto.shape
    mode = inspect_onnx_decoder_mode(list(out0.shape), list(outputs[1].shape), nc=nc)

    if mode == "nms_free_end2end":
        det = out0[0]  # [max_det, 6 + nm] -> [x1, y1, x2, y2, score, cls_id, mask_coeffs...]
        keep = det[det[:, 4] >= conf]
        boxes = keep[:, :4]
        scores = keep[:, 4]
        cls_ids = keep[:, 5].astype(int)
        mcoeffs = keep[:, 6:]
    else:
        arr = out0[0].T  # [8400, 4 + nc + nm]
        cls_probs = arr[:, 4 : 4 + nc]
        cls_ids_all = np.argmax(cls_probs, axis=1)
        scores_all = cls_probs[np.arange(len(arr)), cls_ids_all]
        mask_c = scores_all >= conf
        if not np.any(mask_c):
            return {
                "decoder_mode": mode,
                "num_instances": 0,
                "classes": [],
                "class_set": [],
                "total_area_px": 0,
                "per_class_area_px": {cname: 0 for cname in CLASS_NAMES.values()},
                "instances": [],
            }
        arr_f = arr[mask_c]
        scores_f = scores_all[mask_c]
        cls_f = cls_ids_all[mask_c]
        xyxy = np.stack(
            [
                arr_f[:, 0] - arr_f[:, 2] * 0.5,
                arr_f[:, 1] - arr_f[:, 3] * 0.5,
                arr_f[:, 0] + arr_f[:, 2] * 0.5,
                arr_f[:, 1] + arr_f[:, 3] * 0.5,
            ],
            axis=1,
        )
        # 类感知 NMS（与 Ultralytics 一致：不同类坐标加 4096 偏移互不抑制）
        offset = cls_f[:, None].astype(np.float32) * 4096.0
        kidx = _nms_xyxy(xyxy + offset, scores_f, iou_thr=iou_nms)
        boxes = xyxy[kidx]
        scores = scores_f[kidx]
        cls_ids = cls_f[kidx]
        mcoeffs = arr_f[kidx, 4 + nc :]

    union_all = np.zeros((img_size, img_size), dtype=bool)
    union_cls = {cid: np.zeros((img_size, img_size), dtype=bool) for cid in CLASS_NAMES}
    proto_flat = proto.reshape(nm, -1)
    instances: list[dict[str, Any]] = []

    for i in range(len(boxes)):
        cid = int(cls_ids[i])
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        logits_small = (mcoeffs[i] @ proto_flat).reshape(ph, pw)
        logits_full = cv2.resize(logits_small, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(img_size, int(round(x2))), min(img_size, int(round(y2)))
        area_inst = 0
        if ix2 > ix1 and iy2 > iy1:
            sub_mask = logits_full[iy1:iy2, ix1:ix2] > 0.0
            area_inst = int(sub_mask.sum())
            union_all[iy1:iy2, ix1:ix2] |= sub_mask
            if cid in union_cls:
                union_cls[cid][iy1:iy2, ix1:ix2] |= sub_mask
        instances.append({
            "class_id": cid,
            "class_name": CLASS_NAMES.get(cid, str(cid)),
            "conf": round(float(scores[i]), 4),
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "area_px": area_inst,
        })

    return {
        "decoder_mode": mode,
        "num_instances": len(instances),
        "classes": sorted(int(c) for c in cls_ids.tolist()),
        "class_set": sorted({int(c) for c in cls_ids.tolist()}),
        "total_area_px": int(union_all.sum()),
        "per_class_area_px": {CLASS_NAMES[cid]: int(union_cls[cid].sum()) for cid in CLASS_NAMES},
        "instances": instances,
    }


def verify_yaml_fingerprint_or_abort(meta: dict[str, Any], current_yaml_path: str | Path) -> str:
    """
    推理前强制核验当前预处理 YAML 的 SHA-256 与模型元数据强绑定指纹一致；
    若文件缺失或内容被修改（如修改 usmAmount），立即熔断抛异常。
    """
    yp = Path(current_yaml_path).resolve()
    if not yp.is_file():
        raise FileNotFoundError(f"[YAML指纹熔断] 预处理 YAML 文件不存在: {yp}")
    actual_sha = compute_file_sha256(yp)
    expected_sha = str(meta.get("preprocess_yaml_sha256", "")).lower()
    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeError(
            f"[YAML指纹熔断] 当前预处理 YAML 指纹不匹配，禁止执行 ONNX 推理！"
            f"\n  当前 YAML: {yp}"
            f"\n  实测 SHA-256: {actual_sha}"
            f"\n  绑定 SHA-256: {expected_sha}"
            f"\n  原因提示：预处理参数（如 usmAmount/bilateralSigmaColor）已被修改，请重跑同源预处理与训练后再上线。"
        )
    return actual_sha


def run_onnx_with_yaml_guard(
    meta_path: str | Path,
    model_key: str,
    image_path: str | Path,
    current_yaml_path: str | Path | None = None,
    conf: float = 0.15,
    iou_nms: float = 0.70,
    session: ort.InferenceSession | None = None,
) -> dict[str, Any]:
    """
    受 YAML 指纹锁与输入尺寸安检门保护的 ONNX Runtime 推理 + 物理面积定量入口。
    """
    mp = Path(meta_path).resolve()
    meta = load_json(mp)
    yaml_to_check = current_yaml_path or meta["preprocess_yaml_path"]
    verified_sha = verify_yaml_fingerprint_or_abort(meta, yaml_to_check)

    m_info = meta["models"][model_key]
    onnx_path = mp.parent / m_info["onnx_relpath"]
    if not onnx_path.is_file():
        raise FileNotFoundError(f"[ONNX缺失] 找不到模型文件: {onnx_path}")

    imgsz = int(meta["imgsz"])
    pixel_size_um = float(meta["pixel_size_um"])
    um2_per_px = pixel_size_um * pixel_size_um

    img = imread_gray_u8(image_path)
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError(
            f"[输入格式熔断] ONNX 推理仅接受单通道 uint8 检测图，实际 shape={img.shape}, dtype={img.dtype}: {image_path}"
        )
    if img.shape != (imgsz, imgsz):
        raise ValueError(
            f"[输入尺寸熔断] 期望输入尺寸 ({imgsz}, {imgsz})，实际为 {img.shape}: {image_path}"
        )

    sess = session or ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rgb = np.stack([img, img, img], axis=0).astype(np.float32) / 255.0
    t0 = time.perf_counter()
    outs = sess.run(None, {sess.get_inputs()[0].name: rgb[None, ...]})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    dec = decode_onnx_seg_outputs(outs, img_size=imgsz, conf=conf, iou_nms=iou_nms, nc=len(CLASS_NAMES))
    total_px = dec["total_area_px"]
    tile_pixels = imgsz * imgsz
    wafer_pixels = max(1, int(np.count_nonzero(img > 5)))

    dec["verified_yaml_sha256"] = verified_sha
    dec["elapsed_ms"] = round(elapsed_ms, 3)
    dec["pixel_size_um"] = pixel_size_um
    dec["total_area_um2"] = round(total_px * um2_per_px, 2)
    dec["per_class_area_um2"] = {
        cname: round(px * um2_per_px, 2) for cname, px in dec["per_class_area_px"].items()
    }
    dec["tile_area_ratio_pct"] = round(total_px / float(tile_pixels) * 100.0, 4)
    dec["wafer_area_ratio_pct"] = round(total_px / float(wafer_pixels) * 100.0, 4)
    return dec


def _eval_pt_union_area(model: YOLO, image_path: Path, imgsz: int, conf: float, pixel_size_um: float) -> dict[str, Any]:
    """用 .pt 模型跑单张图并按像素并集计算总面积（与 ONNX 口径严格对齐）。"""
    r0 = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, verbose=False)[0]
    if r0.boxes is None or len(r0.boxes) == 0 or r0.masks is None:
        return {"classes": [], "class_set": [], "total_area_px": 0, "total_area_um2": 0.0}
    cls_list = sorted(r0.boxes.cls.detach().cpu().numpy().astype(int).tolist())
    masks_bin = r0.masks.data.detach().cpu().numpy() > 0.5
    union_px = int(masks_bin.any(axis=0).sum())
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
) -> dict[str, Any]:
    """
    导出 ONNX 到独立目录（不污染 Day 3 out/baseline/）：
    - yolo11n_seg: 常规检测头，不强嵌 NMS（输出 [1, 39, 8400]）
    - yolo26n_seg: 启用端到端免 NMS 头 nms=False（输出 [1, 1000, 38]）
    """
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"waferYolo_export_{model_key}_") as td_str:
        td = Path(td_str)
        tmp_pt = td / "best.pt"
        shutil.copy2(pt_path, tmp_pt)
        m = YOLO(str(tmp_pt))
        exp_kwargs: dict[str, Any] = {
            "format": "onnx",
            "imgsz": imgsz,
            "opset": opset,
            "simplify": False,
            "dynamic": False,
        }
        if model_key == "yolo26n_seg":
            # 激活 Segment26 的 one2one 端到端免 NMS 输出分支 -> [1, 1000, 38]
            exp_kwargs["nms"] = False
        exported = Path(m.export(**exp_kwargs))
        shutil.copy2(exported, dst_onnx)

    sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    in_info = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()]
    out_info = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]
    decoder_mode = inspect_onnx_decoder_mode(out_info[0]["shape"], out_info[1]["shape"], nc=len(CLASS_NAMES))

    return {
        "model_key": model_key,
        "source_pt_path": str(pt_path),
        "source_pt_sha256": compute_file_sha256(pt_path),
        "onnx_relpath": f"{model_key}/best.onnx",
        "onnx_sha256": compute_file_sha256(dst_onnx),
        "onnx_size_bytes": dst_onnx.stat().st_size,
        "inputs": in_info,
        "outputs": out_info,
        "decoder_mode": decoder_mode,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 5: 物理面积定量 + 双 ONNX 导出与 YAML 指纹锁")
    parser.add_argument(
        "--config",
        default=str(_DAY5_DIR / "waferYolo_day5_config.yaml"),
        help="Day 5 配置文件路径",
    )
    parser.add_argument("--upstream-day3", default=None, help="覆盖上游 Day 3 输出目录")
    parser.add_argument("--upstream-day4", default=None, help="覆盖上游 Day 4 输出目录")
    parser.add_argument("--exp", default=None, help="实验轨名称（不传写 out/baseline；传值写 out/<exp>）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY5_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    d3_dir = resolve_project_path(args.upstream_day3 or cfg["upstream_day3_dir"])
    d4_dir = resolve_project_path(args.upstream_day4 or cfg["upstream_day4_dir"])
    d3_m = load_json(d3_dir / "manifest.json")
    d2_dir = Path(d3_m["upstream_day2_dir"])
    val_img_dir = d2_dir / "images" / "val"
    val_lbl_dir = d2_dir / "labels" / "val"

    pixel_size_um = float(d3_m["pixel_size_um"])
    imgsz = int(cfg.get("imgsz", 640))
    conf = float(cfg.get("conf", 0.15))
    iou_nms = float(cfg.get("iou_nms", 0.70))
    opset = int(cfg.get("opset", 17))
    pre_yaml_path = Path(d3_m["preprocess_yaml_path"]).resolve()
    pre_yaml_sha = str(d3_m["preprocess_yaml_sha256"]).lower()

    # 1. 导出双份 best.onnx 并自动识别各自输出张量形状与解码模式
    models_meta: dict[str, Any] = {}
    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        pt_p = d3_dir / d3_m["models"][mkey]["best_pt_relpath"]
        dst_onnx = out_dir / mkey / "best.onnx"
        minfo = _export_single_onnx(pt_p, dst_onnx, model_key=mkey, imgsz=imgsz, opset=opset)
        models_meta[mkey] = minfo
        print(
            f"[Day 5 | {track}] 导出 {mkey}/best.onnx 完成 | "
            f"outputs={[o['shape'] for o in minfo['outputs']]} | decoder_mode={minfo['decoder_mode']}"
        )

    # 2. 写出强绑定 YAML SHA-256 的模型元数据 waferYolo_model_meta.json
    meta_path = out_dir / "waferYolo_model_meta.json"
    model_meta = {
        "schema": "waferYolo_model_meta_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "pixel_size_um": pixel_size_um,
        "imgsz": imgsz,
        "default_conf": conf,
        "default_iou_nms": iou_nms,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "preprocess_exe_path": d3_m["preprocess_exe_path"],
        "preprocess_yaml_path": str(pre_yaml_path),
        "preprocess_yaml_sha256": pre_yaml_sha,
        "models": models_meta,
    }
    save_json(meta_path, model_meta)

    # 3. 使用 onnxruntime + YAML 指纹锁实跑全部含缺陷验证图，对比各自 best.pt 并产出物理面积定量报表
    defective_tiles = [
        p for p in sorted(val_img_dir.glob("*.png"))
        if (val_lbl_dir / f"{p.stem}.txt").is_file() and (val_lbl_dir / f"{p.stem}.txt").stat().st_size > 0
    ]
    if not defective_tiles:
        raise RuntimeError(f"验证集中未找到含缺陷图像: {val_img_dir}")

    quant_rows: list[dict[str, Any]] = []
    parity_summary: dict[str, Any] = {}

    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        pt_p = d3_dir / d3_m["models"][mkey]["best_pt_relpath"]
        onnx_p = out_dir / models_meta[mkey]["onnx_relpath"]
        m_pt = YOLO(str(pt_p))
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

        tot_pt_um2 = 0.0
        tot_ox_um2 = 0.0
        cls_set_matches = 0
        total_ox_ms = 0.0

        for img_p in defective_tiles:
            wid = img_p.stem.split("_r")[0]
            ox_res = run_onnx_with_yaml_guard(
                meta_path=meta_path,
                model_key=mkey,
                image_path=img_p,
                current_yaml_path=pre_yaml_path,
                conf=conf,
                iou_nms=iou_nms,
                session=sess,
            )
            pt_res = _eval_pt_union_area(m_pt, img_p, imgsz=imgsz, conf=conf, pixel_size_um=pixel_size_um)

            pt_um2 = pt_res["total_area_um2"]
            ox_um2 = ox_res["total_area_um2"]
            err_pct = abs(ox_um2 - pt_um2) / max(1.0, pt_um2) * 100.0
            cls_match = pt_res["class_set"] == ox_res["class_set"]
            if cls_match:
                cls_set_matches += 1

            tot_pt_um2 += pt_um2
            tot_ox_um2 += ox_um2
            total_ox_ms += ox_res["elapsed_ms"]

            quant_rows.append({
                "model": mkey,
                "decoder_mode": ox_res["decoder_mode"],
                "tile_id": img_p.stem,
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
                "classes_match_pt": cls_match,
            })

        total_err_pct = abs(tot_ox_um2 - tot_pt_um2) / max(1.0, tot_pt_um2) * 100.0
        parity_summary[mkey] = {
            "decoder_mode": models_meta[mkey]["decoder_mode"],
            "defective_tiles_evaluated": len(defective_tiles),
            "class_set_match_count": cls_set_matches,
            "class_set_match_rate": round(cls_set_matches / len(defective_tiles), 4),
            "pt_total_area_um2": round(tot_pt_um2, 2),
            "onnx_total_area_um2": round(tot_ox_um2, 2),
            "total_area_err_pct": round(total_err_pct, 4),
            "avg_onnx_cpu_ms": round(total_ox_ms / len(defective_tiles), 2),
        }
        print(
            f"[Day 5 | {track} | {mkey}] ONNX({models_meta[mkey]['decoder_mode']}) vs .pt | "
            f"cls_set_match={cls_set_matches}/{len(defective_tiles)} | "
            f"pt_area={tot_pt_um2:.1f} um² vs onnx_area={tot_ox_um2:.1f} um² | "
            f"total_err={total_err_pct:.3f}% | cpu_avg={parity_summary[mkey]['avg_onnx_cpu_ms']} ms"
        )

    # 4. 写出定量报表 CSV 与 ONNX 对照 JSON
    quant_csv = out_dir / "waferYolo_quant_report.csv"
    with quant_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(quant_rows[0].keys()))
        writer.writeheader()
        writer.writerows(quant_rows)

    onnx_vs_pt_path = out_dir / "waferYolo_onnx_vs_pt.json"
    save_json(
        onnx_vs_pt_path,
        {
            "schema": "waferYolo_onnx_vs_pt_v1",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pixel_size_um": pixel_size_um,
            "conf": conf,
            "preprocess_yaml_sha256": pre_yaml_sha,
            "summary": parity_summary,
        },
    )

    manifest = {
        "schema": "waferYolo_day5_manifest_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day3_dir": str(d3_dir),
        "upstream_day4_dir": str(d4_dir),
        "upstream_day2_dir": str(d2_dir),
        "pixel_size_um": pixel_size_um,
        "preprocess_yaml_path": str(pre_yaml_path),
        "preprocess_yaml_sha256": pre_yaml_sha,
        "model_meta_json": "waferYolo_model_meta.json",
        "quant_report_csv": "waferYolo_quant_report.csv",
        "onnx_vs_pt_json": "waferYolo_onnx_vs_pt.json",
        "parity_summary": parity_summary,
    }
    save_json(out_dir / "manifest.json", manifest)

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 5 | baseline] 已冻结基线指纹: {sha_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
