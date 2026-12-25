# -*- coding: utf-8 -*-
"""
waferYolo_verify_day1.py — Day 1 自动化验收脚本（写出即冻结指纹，严禁修改）

验收项：
1. manifest.json 存在且字段完整（pixel_size_um、classes、preprocess_yaml_sha256 与真实 YAML 一致）。
2. 所有样本均为经 C++ v2.5 同源预处理的单通道 uint8 PNG（1280x1280），零几何偏移（|stage1_shift_px| < 0.05），
   且禁止取用羽化展示图 wafer_display_8bit.png。
3. 3 类缺陷（0:void, 1:delam, 2:white_bump）实例数均 > 0。
4. 空 .txt 硬负样本占比 >= 20%，且所有标记 is_hard_negative=True 的样本标签必须严格为空。
5. 所有多边形标签类别合法、顶点数 >= 3、全部归一化坐标严格落在 [0.0, 1.0]。
6. 假分层（copper_frame_false_delam）与暗边（dark_edge）区域内无任何正标签重叠框。
7. 桥接热插拔实测：同时实跑外部单图（fixtures/fixture_01_void.png）与 4 路拼接目录（fixtures/sample_4ch/），
   确认切换成功、输出单通道 uint8 wafer_detect_8bit.png 且写对 preprocess_yaml_sha256。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_DAY1_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY1_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    DEFAULT_V25_YAML,
    compute_file_sha256,
    imread_gray_u8,
    load_json,
)


def _bbox_iou_positive(a: list[float], b: list[float]) -> bool:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return (ix2 > ix1) and (iy2 > iy1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 1 自动化验收脚本")
    parser.add_argument(
        "--data-dir",
        default=str(_DAY1_DIR / "out" / "baseline"),
        help="待验收的 Day 1 数据输出目录（默认 out/baseline）",
    )
    parser.add_argument(
        "--yaml",
        default=None,
        help="可选覆盖桥接实测所用的预处理 YAML 路径（传缺失路径用于反向验证报错）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"[FAIL] 缺少 manifest.json: {manifest_path}")
        return 1

    manifest = load_json(manifest_path)
    errors: list[str] = []

    # 1. 校验元信息与 YAML SHA-256 指纹
    yaml_path = Path(args.yaml) if args.yaml else Path(manifest.get("preprocess_yaml_path", str(DEFAULT_V25_YAML)))
    if not yaml_path.is_file():
        print(f"[FAIL] 预处理 YAML 文件不存在（触发同源熔断）: {yaml_path}")
        return 1

    actual_yaml_sha = compute_file_sha256(yaml_path)
    manifest_yaml_sha = str(manifest.get("preprocess_yaml_sha256", "")).lower()
    if manifest_yaml_sha != actual_yaml_sha:
        errors.append(f"manifest 的 preprocess_yaml_sha256 ({manifest_yaml_sha}) != 真实 YAML ({actual_yaml_sha})")

    if float(manifest.get("pixel_size_um", 0.0)) <= 0.0:
        errors.append("manifest.pixel_size_um 必须 > 0")

    classes_map = manifest.get("classes", {})
    for cid, cname in CLASS_NAMES.items():
        if classes_map.get(str(cid)) != cname:
            errors.append(f"类别映射不一致: expected {cid}:{cname}, got {classes_map.get(str(cid))}")

    records = manifest.get("images", [])
    if not records:
        errors.append("manifest.images 为空")

    class_counts = {0: 0, 1: 0, 2: 0}
    empty_label_count = 0
    total_images = len(records)

    # 2~6. 逐图核验单通道 uint8 PNG、同源溯源、标签合法性、硬负为空、干扰区零正框
    for rec in records:
        wid = rec["wafer_id"]
        img_p = data_dir / rec["image_relpath"]
        lbl_p = data_dir / rec["label_relpath"]

        if not img_p.is_file():
            errors.append(f"缺失图像文件: {img_p}")
            continue
        if not lbl_p.is_file():
            errors.append(f"缺失标签文件: {lbl_p}")
            continue

        # 核验同源 C++ 处理记录
        cpp_info = rec.get("cpp_preprocess", {})
        if not cpp_info.get("used_cpp_bridge"):
            errors.append(f"{wid} 未经过 C++ 桥接预处理")
        if cpp_info.get("source_output_file") != "wafer_detect_8bit.png":
            errors.append(f"{wid} 来源不是 wafer_detect_8bit.png: {cpp_info.get('source_output_file')}")
        if int(cpp_info.get("status_code", -1)) not in (0, 3001, 3002):
            errors.append(f"{wid} C++ 预处理状态码异常: {cpp_info.get('status_code')}")
        if abs(float(cpp_info.get("stage1_shift_px", 99.0))) >= 0.05:
            errors.append(f"{wid} 存在几何偏移 stage1_shift_px={cpp_info.get('stage1_shift_px')}")

        # 核验实际图像为单通道 uint8 PNG
        if img_p.suffix.lower() != ".png":
            errors.append(f"{wid} 非 PNG 格式: {img_p.name}")
        img = imread_gray_u8(img_p)
        if img.ndim != 2 or img.dtype != np.uint8:
            errors.append(f"{wid} 非单通道 uint8: shape={img.shape}, dtype={img.dtype}")
            continue
        h, w = img.shape
        expected_sz = int(manifest.get("image_size", 1280))
        if (h, w) != (expected_sz, expected_sz):
            errors.append(f"{wid} 尺寸不匹配: got {(h, w)}, expected {(expected_sz, expected_sz)}")

        # 读取并校验 YOLO-Seg 标签
        raw_txt = lbl_p.read_text(encoding="utf-8").strip()
        lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
        is_hn = bool(rec.get("is_hard_negative", False))
        if len(lines) == 0:
            empty_label_count += 1
        elif is_hn:
            errors.append(f"[硬负污染] 硬负样本 {wid} 出现非空标签（{len(lines)} 行）！")

        distractors = rec.get("distractors", [])
        for li, ln in enumerate(lines):
            parts = ln.split()
            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                errors.append(f"{wid} 第 {li+1} 行多边形格式非法（字段数={len(parts)}）")
                continue
            try:
                cid = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                errors.append(f"{wid} 第 {li+1} 行存在非数字字段")
                continue
            if cid not in CLASS_NAMES:
                errors.append(f"{wid} 第 {li+1} 行类别 ID 非法: {cid}")
                continue
            class_counts[cid] += 1

            xs = coords[0::2]
            ys = coords[1::2]
            if any(x < 0.0 or x > 1.0 for x in xs) or any(y < 0.0 or y > 1.0 for y in ys):
                errors.append(f"{wid} 第 {li+1} 行坐标越界不在 [0, 1]")
                continue

            poly_bbox_px = [min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h]
            for dist in distractors:
                if dist.get("type") in ("copper_frame_false_delam", "dark_edge"):
                    if _bbox_iou_positive(poly_bbox_px, dist["bbox"]):
                        errors.append(
                            f"{wid} 第 {li+1} 行正标签框与干扰区 {dist['type']}({dist['bbox']}) 发生重叠！"
                        )

    # 汇总统计校验
    for cid, cname in CLASS_NAMES.items():
        if class_counts[cid] <= 0:
            errors.append(f"类别 {cid}:{cname} 实例数为 0")

    empty_ratio = empty_label_count / max(1, total_images)
    if empty_ratio < 0.20:
        errors.append(f"空 .txt 硬负样本占比不足 20%: {empty_label_count}/{total_images} ({empty_ratio*100:.1f}%)")

    # 7. 桥接热插拔实测：外部单图 + 4 路目录切换成功且写对 YAML 指纹
    bridge_script = _PROJECT_ROOT / "waferYolo_bridge" / "waferYolo_preprocess_bridge.py"
    fixtures_dir = _DAY1_DIR / "fixtures"
    single_fixture = fixtures_dir / "fixture_01_void.png"
    ch4_fixture = fixtures_dir / "sample_4ch"
    if not single_fixture.is_file() or not ch4_fixture.is_dir():
        errors.append(f"缺少 fixtures 热插拔测试样例: {single_fixture} 或 {ch4_fixture}")
    else:
        with tempfile.TemporaryDirectory(prefix="waferYolo_verify_d1_bridge_") as td_str:
            td = Path(td_str)
            for test_name, mode, inp in [
                ("single_file", "single_file", single_fixture),
                ("four_channel_dir", "four_channel_dir", ch4_fixture),
            ]:
                out_sub = td / test_name
                cmd = [
                    sys.executable,
                    str(bridge_script),
                    "--mode",
                    mode,
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out_sub),
                    "--yaml",
                    str(yaml_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if proc.returncode != 0:
                    errors.append(
                        f"桥接热插拔测试 ({mode}) 失败 rc={proc.returncode}: {proc.stderr.strip()[:240]}"
                    )
                    continue
                det_png = out_sub / "wafer_detect_8bit.png"
                disp_png = out_sub / "wafer_display_8bit.png"
                meta_p = out_sub / "bridge_meta.json"
                if not det_png.is_file():
                    errors.append(f"桥接 ({mode}) 未输出 wafer_detect_8bit.png")
                if disp_png.is_file():
                    errors.append(f"桥接 ({mode}) 违规输出了羽化展示图 wafer_display_8bit.png")
                if not meta_p.is_file():
                    errors.append(f"桥接 ({mode}) 未输出 bridge_meta.json")
                else:
                    bmeta = load_json(meta_p)
                    if bmeta.get("preprocess_yaml_sha256") != actual_yaml_sha:
                        errors.append(
                            f"桥接 ({mode}) 记录的 YAML 指纹不一致: {bmeta.get('preprocess_yaml_sha256')} != {actual_yaml_sha}"
                        )
                if det_png.is_file():
                    bimg = imread_gray_u8(det_png)
                    if bimg.ndim != 2 or bimg.dtype != np.uint8:
                        errors.append(f"桥接 ({mode}) 输出非单通道 uint8: {bimg.shape} {bimg.dtype}")

    if errors:
        print(f"[FAIL] Day 1 验收失败，共 {len(errors)} 项问题：")
        for e in errors[:20]:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 1 验收全部通过 | data_dir={data_dir} | total={total_images} | "
        f"empty_hard_neg={empty_label_count} ({empty_ratio*100:.1f}%) | "
        f"class_counts={{void:{class_counts[0]}, delam:{class_counts[1]}, white_bump:{class_counts[2]}}} | "
        f"bridge_hotswap(single_file+four_channel_dir)=OK | yaml_sha256={actual_yaml_sha}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
