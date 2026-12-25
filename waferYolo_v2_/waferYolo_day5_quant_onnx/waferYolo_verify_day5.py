# -*- coding: utf-8 -*-
"""
waferYolo_verify_day5.py — Day 5 v2 整片去重定量 + 分级 YAML 锁验收脚本（写出即冻结指纹，严禁修改）
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import onnxruntime as ort
from ultralytics import YOLO

_DAY5_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY5_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import CLASS_NAMES, compute_file_sha256, load_json
from waferYolo_bridge.waferYolo_schema import validate_contract
from waferYolo_bridge.waferYolo_yaml_policy import verify_tiered_yaml_policy
from waferYolo_day5_quant_onnx.waferYolo_quant_onnx import (
    _eval_pt_union_area,
    inspect_onnx_decoder_mode,
    run_onnx_with_tiered_yaml_guard,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 5 v2 自动化验收脚本")
    parser.add_argument("--day5-dir", default=str(_DAY5_DIR / "out" / "baseline"))
    parser.add_argument("--yaml-override", default=None, help="覆盖当前预处理 YAML（测 L1 红牌熔断或 L2 黄牌放行）")
    parser.add_argument("--test-image-override", default=None, help="覆盖测试图（测错尺寸熔断）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d5_dir = Path(args.day5_dir).resolve()
    manifest_p = d5_dir / "manifest.json"
    meta_p = d5_dir / "waferYolo_model_meta.json"
    quant_p = d5_dir / "waferYolo_quant_report.csv"
    wafer_p = d5_dir / "waferYolo_wafer_level_report.csv"

    for p in (manifest_p, meta_p, quant_p, wafer_p):
        if not p.is_file():
            print(f"[FAIL] Day 5 v2 缺少文件: {p}")
            return 1

    manifest = load_json(manifest_p)
    meta = load_json(meta_p)
    errors = validate_contract(manifest, "waferYolo_day5_manifest_v2") + validate_contract(meta, "waferYolo_model_meta_v2")
    if errors:
        print("[FAIL] 契约校验失败:", "; ".join(errors))
        return 1

    # 1. 分级 YAML 校验（L1 变化直接红牌熔断退出 1；仅 L2 变化则打印 YELLOW_WARN 并放行继续）
    yaml_to_check = Path(args.yaml_override).resolve() if args.yaml_override else Path(meta["preprocess_yaml_path"]).resolve()
    try:
        yres = verify_tiered_yaml_policy(meta, yaml_to_check, raise_on_red=True)
    except Exception as e:
        print(f"[FAIL] {e}")
        return 1

    if yres.level == "YELLOW_WARN":
        print(f"[WARN] {yres.message}")

    expected_modes = {"yolo11n_seg": "standard_nms", "yolo26n_seg": "nms_free_end2end"}
    sessions: dict[str, ort.InferenceSession] = {}
    shas: dict[str, str] = {}
    for mk, emode in expected_modes.items():
        op = d5_dir / meta["models"][mk]["onnx_relpath"]
        shas[mk] = compute_file_sha256(op)
        if shas[mk] != meta["models"][mk]["onnx_sha256"]:
            errors.append(f"{mk}/best.onnx 指纹不匹配")
        sess = ort.InferenceSession(str(op), providers=["CPUExecutionProvider"])
        sessions[mk] = sess
        shapes = [list(o.shape) for o in sess.get_outputs()]
        if inspect_onnx_decoder_mode(shapes[0], shapes[1], nc=len(CLASS_NAMES)) != emode:
            errors.append(f"{mk} ONNX 头结构与预期 {emode} 不符")

    if shas["yolo11n_seg"] == shas["yolo26n_seg"]:
        errors.append("两份 best.onnx 相同")

    if args.test_image_override:
        for mk in ("yolo11n_seg", "yolo26n_seg"):
            try:
                _ = run_onnx_with_tiered_yaml_guard(meta_p, mk, args.test_image_override, yaml_to_check, session=sessions[mk])
            except Exception as e:
                print(f"[FAIL] {mk} 输入拦截: {e}")
                return 1

    # 抽检 12 张含缺陷 val 图实跑 ONNX vs .pt
    d2_dir = Path(manifest["upstream_day2_dir"])
    d3_dir = Path(manifest["upstream_day3_dir"])
    def_tiles = [
        p for p in sorted((d2_dir / "images" / "val").glob("*.png"))
        if (d2_dir / "labels" / "val" / f"{p.stem}.txt").stat().st_size > 0
    ]
    sample_tiles = def_tiles[:: max(1, len(def_tiles) // 12)][:12]
    px_um = float(meta["pixel_size_um"])
    conf = float(meta["default_conf"])
    iou_nms = float(meta["default_iou_nms"])

    live_parts = []
    for mk in ("yolo11n_seg", "yolo26n_seg"):
        m_pt = YOLO(str(d3_dir / mk / "best.pt"))
        tot_pt, tot_ox = 0.0, 0.0
        for p in sample_tiles:
            ox = run_onnx_with_tiered_yaml_guard(meta_p, mk, p, yaml_to_check, conf=conf, iou_nms=iou_nms, session=sessions[mk])
            pt = _eval_pt_union_area(m_pt, p, imgsz=640, conf=conf, pixel_size_um=px_um)
            if ox["total_area_um2"] <= 0.0 and pt["total_area_um2"] > 0.0:
                errors.append(f"{mk} 在 {p.name} 面积 <= 0")
            tot_pt += pt["total_area_um2"]
            tot_ox += ox["total_area_um2"]
        err = abs(tot_ox - tot_pt) / max(1.0, tot_pt) * 100.0
        if err > 5.0:
            errors.append(f"{mk} ONNX vs .pt 误差 {err:.3f}% > 5.0%")
        live_parts.append(f"{mk}: err={err:.3f}%")

    # 校验整片晶圆去重报表（断言去重有效消除滑窗重叠虚高）
    with wafer_p.open("r", encoding="utf-8", newline="") as f:
        wrows = list(csv.DictReader(f))
    if not wrows:
        errors.append("waferYolo_wafer_level_report.csv 为空")
    else:
        for mk in ("yolo11n_seg", "yolo26n_seg"):
            mpos = [r for r in wrows if r["model"] == mk and r["is_hard_negative"] == "False"]
            if not mpos:
                errors.append(f"整片报表缺少正样本晶圆 {mk}")
                continue
            sum_dedup = sum(float(r["wafer_dedup_area_um2"]) for r in mpos)
            sum_naive = sum(float(r["naive_tile_sum_um2"]) for r in mpos)
            sum_gt = sum(float(r["gt_wafer_area_um2"]) for r in mpos)
            if sum_dedup <= 0.0:
                errors.append(f"{mk} 整片去重面积 <= 0")
            if sum_naive <= sum_dedup:
                errors.append(f"{mk} 未检测到重叠带去重差值 (naive={sum_naive} <= dedup={sum_dedup})")
            dedup_err = abs(sum_dedup - sum_gt) / max(1.0, sum_gt) * 100.0
            naive_err = abs(sum_naive - sum_gt) / max(1.0, sum_gt) * 100.0
            if dedup_err >= naive_err:
                errors.append(f"{mk} 整片去重误差 {dedup_err:.2f}% 未优于未去重误差 {naive_err:.2f}%")

    if errors:
        print(f"[FAIL] Day 5 v2 验收失败，共 {len(errors)} 项：")
        for e in errors[:20]:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 5 v2 验收全部通过 | yaml_level={yres.level} | "
        + " | ".join(live_parts)
        + f" | wafer_dedup_quant=OK | L1_sha={yres.current_l1_sha256[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
