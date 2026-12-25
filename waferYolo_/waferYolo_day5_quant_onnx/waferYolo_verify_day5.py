# -*- coding: utf-8 -*-
"""
waferYolo_verify_day5.py — Day 5 定量与 ONNX 指纹锁自动化验收脚本（写出即冻结指纹，严禁修改）

验收项：
1. waferYolo_model_meta.json、waferYolo_quant_report.csv 及两份 best.onnx 完整存在，
   两份 best.onnx SHA-256 与元数据一致且互不相同。
2. 实测两份 ONNX 的输出张量结构分别对应常规头（standard_nms: [1,39,8400]）与免 NMS 头（nms_free_end2end: [1,1000,38]）。
3. 推理前强制核验预处理 YAML 指纹（支持 --yaml-override 传入修改过 usmAmount 的临时 YAML 触发熔断变红）。
4. 支持 --test-image-override 传入错尺寸图触发输入尺寸熔断变红。
5. 使用 onnxruntime 实跑两份 .onnx 对比各自 best.pt（含缺陷验证图）：
   - 类别集合完全一致
   - 总面积为正（> 0 um²）
   - 总面积相对误差 <= 5.0%
6. 定量报表 waferYolo_quant_report.csv 非空，全部含缺陷行面积 > 0，双模型汇总误差 <= 5.0%。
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
from waferYolo_day5_quant_onnx.waferYolo_quant_onnx import (
    _eval_pt_union_area,
    inspect_onnx_decoder_mode,
    run_onnx_with_yaml_guard,
    verify_yaml_fingerprint_or_abort,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 5 定量与 ONNX 指纹锁自动化验收脚本")
    parser.add_argument(
        "--day5-dir",
        default=str(_DAY5_DIR / "out" / "baseline"),
        help="待验收的 Day 5 输出目录（默认 out/baseline）",
    )
    parser.add_argument(
        "--yaml-override",
        default=None,
        help="可选覆盖当前预处理 YAML 路径（用于反向验证：传入改动过 usmAmount 的临时 YAML 应熔断变红）",
    )
    parser.add_argument(
        "--test-image-override",
        default=None,
        help="可选传入单张测试图（用于反向验证：传入错尺寸图应熔断变红）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d5_dir = Path(args.day5_dir).resolve()
    manifest_p = d5_dir / "manifest.json"
    meta_p = d5_dir / "waferYolo_model_meta.json"
    quant_p = d5_dir / "waferYolo_quant_report.csv"

    for p in (manifest_p, meta_p, quant_p):
        if not p.is_file():
            print(f"[FAIL] Day 5 缺少关键产物: {p}")
            return 1

    manifest = load_json(manifest_p)
    meta = load_json(meta_p)

    # 1. 最高优先级：推理前强制 YAML SHA-256 指纹核验（熔断测试入口）
    yaml_to_check = Path(args.yaml_override).resolve() if args.yaml_override else Path(meta["preprocess_yaml_path"]).resolve()
    try:
        verified_sha = verify_yaml_fingerprint_or_abort(meta, yaml_to_check)
    except Exception as e:
        print(f"[FAIL] {e}")
        return 1

    errors: list[str] = []

    # 2. 双份 ONNX 存在性、指纹一致性、非冒充与双头结构实测校验
    expected_modes = {
        "yolo11n_seg": "standard_nms",
        "yolo26n_seg": "nms_free_end2end",
    }
    onnx_shas: dict[str, str] = {}
    sessions: dict[str, ort.InferenceSession] = {}

    for mkey, exp_mode in expected_modes.items():
        minfo = meta.get("models", {}).get(mkey)
        if not minfo:
            errors.append(f"model_meta 缺少 {mkey}")
            continue
        onnx_p = d5_dir / minfo["onnx_relpath"]
        if not onnx_p.is_file():
            errors.append(f"缺少 ONNX 文件: {onnx_p}")
            continue
        sha = compute_file_sha256(onnx_p)
        onnx_shas[mkey] = sha
        if sha != str(minfo.get("onnx_sha256", "")).lower():
            errors.append(f"{mkey}/best.onnx SHA-256 与 model_meta 不一致")

        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        sessions[mkey] = sess
        outs_shapes = [list(o.shape) for o in sess.get_outputs()]
        actual_mode = inspect_onnx_decoder_mode(outs_shapes[0], outs_shapes[1], nc=len(CLASS_NAMES))
        if actual_mode != exp_mode:
            errors.append(f"{mkey} ONNX 解码模式不符: got {actual_mode} ({outs_shapes[0]}), expected {exp_mode}")

    if len(onnx_shas) == 2 and onnx_shas["yolo11n_seg"] == onnx_shas["yolo26n_seg"]:
        errors.append("[防作弊熔断] 两份 best.onnx 指纹相同，禁止复制冒充！")

    if errors:
        print(f"[FAIL] Day 5 结构校验失败：")
        for e in errors:
            print(f"  - {e}")
        return 1

    # 3. 若传入 --test-image-override，立即用双模型实跑单图校验（错尺寸图将触发熔断变红）
    if args.test_image_override:
        test_img = Path(args.test_image_override).resolve()
        for mkey in ("yolo11n_seg", "yolo26n_seg"):
            try:
                _ = run_onnx_with_yaml_guard(
                    meta_path=meta_p,
                    model_key=mkey,
                    image_path=test_img,
                    current_yaml_path=yaml_to_check,
                    conf=float(meta["default_conf"]),
                    iou_nms=float(meta["default_iou_nms"]),
                    session=sessions[mkey],
                )
            except Exception as e:
                print(f"[FAIL] {mkey} 推理拦截: {e}")
                return 1

    # 4. 实跑两份 .onnx 对比各自 .pt（抽检 12 张含缺陷 val 图，覆盖全部分布）
    d2_dir = Path(manifest["upstream_day2_dir"])
    d3_dir = Path(manifest["upstream_day3_dir"])
    val_img_dir = d2_dir / "images" / "val"
    val_lbl_dir = d2_dir / "labels" / "val"
    def_tiles = [
        p for p in sorted(val_img_dir.glob("*.png"))
        if (val_lbl_dir / f"{p.stem}.txt").is_file() and (val_lbl_dir / f"{p.stem}.txt").stat().st_size > 0
    ]
    sample_tiles = def_tiles[:: max(1, len(def_tiles) // 12)][:12]
    pixel_size_um = float(meta["pixel_size_um"])
    imgsz = int(meta["imgsz"])
    conf = float(meta["default_conf"])
    iou_nms = float(meta["default_iou_nms"])

    live_report_parts: list[str] = []
    for mkey in ("yolo11n_seg", "yolo26n_seg"):
        pt_p = d3_dir / mkey / "best.pt"
        m_pt = YOLO(str(pt_p))
        tot_pt_um2 = 0.0
        tot_ox_um2 = 0.0
        for img_p in sample_tiles:
            ox = run_onnx_with_yaml_guard(
                meta_path=meta_p,
                model_key=mkey,
                image_path=img_p,
                current_yaml_path=yaml_to_check,
                conf=conf,
                iou_nms=iou_nms,
                session=sessions[mkey],
            )
            pt = _eval_pt_union_area(m_pt, img_p, imgsz=imgsz, conf=conf, pixel_size_um=pixel_size_um)
            if ox["total_area_um2"] <= 0.0:
                errors.append(f"{mkey} ONNX 在含缺陷图 {img_p.name} 测得面积 <= 0")
            if ox["class_set"] != pt["class_set"]:
                errors.append(
                    f"{mkey} 在 {img_p.name} 上 ONNX 类别 {ox['class_set']} != .pt 类别 {pt['class_set']}"
                )
            tot_pt_um2 += pt["total_area_um2"]
            tot_ox_um2 += ox["total_area_um2"]

        err_pct = abs(tot_ox_um2 - tot_pt_um2) / max(1.0, tot_pt_um2) * 100.0
        if err_pct > 5.0:
            errors.append(f"{mkey} ONNX 与 .pt 实跑总面积误差 {err_pct:.3f}% > 5.0%")
        live_report_parts.append(
            f"{mkey}({expected_modes[mkey]}): err={err_pct:.3f}% area={tot_ox_um2:.0f}um²"
        )

    # 5. 核验全量定量 CSV 报表
    with quant_p.open("r", encoding="utf-8", newline="") as f:
        qrows = list(csv.DictReader(f))
    if len(qrows) == 0:
        errors.append("waferYolo_quant_report.csv 为空")
    else:
        for mkey in ("yolo11n_seg", "yolo26n_seg"):
            mrows = [r for r in qrows if r["model"] == mkey]
            if not mrows:
                errors.append(f"定量报表缺少 {mkey}")
                continue
            if any(float(r["total_defect_area_um2"]) <= 0.0 for r in mrows):
                errors.append(f"定量报表 {mkey} 存在面积 <= 0 的含缺陷记录")
            sum_pt = sum(float(r["pt_total_area_um2"]) for r in mrows)
            sum_ox = sum(float(r["total_defect_area_um2"]) for r in mrows)
            all_err = abs(sum_ox - sum_pt) / max(1.0, sum_pt) * 100.0
            if all_err > 5.0:
                errors.append(f"定量报表 {mkey} 全量总面积误差 {all_err:.3f}% > 5.0%")

    if errors:
        print(f"[FAIL] Day 5 验收失败，共 {len(errors)} 项问题：")
        for e in errors[:20]:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 5 验收全部通过 | live_check({len(sample_tiles)} defective val tiles): "
        + " | ".join(live_report_parts)
        + f" | yaml_guard_sha256={verified_sha}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
