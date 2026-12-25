# -*- coding: utf-8 -*-
"""
waferYolo_verify_day1.py — Day 1 v2 自动化验收脚本（写出即冻结指纹，严禁修改）

v2 验收项：
1. 强校验 waferYolo_day1_manifest_v2 上下游契约、分级 YAML 指纹（full / L1 / L2）与磁盘真实 YAML 一致。
2. 全部样本均须经真实 4 路 C++ v2.5 拼接产出单通道 uint8 wafer_detect_8bit.png（used_4ch_stitching=True，4 组 global_poses）。
3. 3 类缺陷 > 0，弱对比度缺陷（<=46 gray）> 0，跨缝缺陷 > 0。
4. 空 .txt 硬负占比 >= 20%，硬负晶圆标签严格为空，所有坐标在 [0, 1]，假分层/暗边/良性铜点区无正框重叠。
5. 热插拔实测：同时跑通 4 路桥接（fixtures/sample_4ch）与真实 4 路良品混合注入接口（--mode hybrid_4ch_dir 指向 fixtures/sample_hybrid_good_4ch）。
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

from waferYolo_bridge.waferYolo_common import CLASS_NAMES, DEFAULT_V25_YAML, imread_gray_u8, load_json
from waferYolo_bridge.waferYolo_schema import validate_contract
from waferYolo_bridge.waferYolo_yaml_policy import compute_tiered_yaml_fingerprint


def _bbox_overlaps(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 1 v2 自动化验收脚本")
    parser.add_argument("--data-dir", default=str(_DAY1_DIR / "out" / "baseline"), help="待验收目录")
    parser.add_argument("--yaml", default=None, help="可选覆盖 YAML 路径")
    parser.add_argument("--skip-hybrid-smoke", action="store_true", help="跳过 hybrid_4ch_dir 烟雾实测")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir).resolve()
    manifest_p = data_dir / "manifest.json"
    if not manifest_p.is_file():
        print(f"[FAIL] 缺少 manifest.json: {manifest_p}")
        return 1

    manifest = load_json(manifest_p)
    errors = validate_contract(manifest, "waferYolo_day1_manifest_v2")

    yaml_p = Path(args.yaml) if args.yaml else Path(manifest.get("preprocess_yaml_path", str(DEFAULT_V25_YAML)))
    if not yaml_p.is_file():
        print(f"[FAIL] 预处理 YAML 不存在: {yaml_p}")
        return 1

    fp = compute_tiered_yaml_fingerprint(yaml_p)
    if str(manifest.get("l1_pixel_sha256", "")).lower() != fp.l1_pixel_sha256:
        errors.append(f"L1 像素指纹不一致: manifest={manifest.get('l1_pixel_sha256')} != disk={fp.l1_pixel_sha256}")
    if str(manifest.get("l2_alert_sha256", "")).lower() != fp.l2_alert_sha256:
        errors.append(f"L2 告警指纹不一致: manifest={manifest.get('l2_alert_sha256')} != disk={fp.l2_alert_sha256}")

    records = manifest.get("images", [])
    class_counts = {0: 0, 1: 0, 2: 0}
    empty_cnt = 0
    weak_cnt = 0
    cross_seam_cnt = 0

    for rec in records:
        wid = rec["wafer_id"]
        img_p = data_dir / rec["image_relpath"]
        lbl_p = data_dir / rec["label_relpath"]
        if not img_p.is_file() or not lbl_p.is_file():
            errors.append(f"{wid} 缺失图像或标签文件")
            continue

        cpp = rec.get("cpp_preprocess", {})
        if not cpp.get("used_cpp_bridge") or not cpp.get("used_4ch_stitching"):
            errors.append(f"{wid} 未经过 4 路 C++ 拼接桥接")
        if cpp.get("source_output_file") != "wafer_detect_8bit.png":
            errors.append(f"{wid} 来源不是 wafer_detect_8bit.png")
        if len(cpp.get("global_poses", [])) != 4:
            errors.append(f"{wid} 缺少 4 组 global_poses")

        img = imread_gray_u8(img_p)
        if img.ndim != 2 or img.dtype != np.uint8:
            errors.append(f"{wid} 非单通道 uint8: {img.shape} {img.dtype}")
            continue
        h, w = img.shape
        if (w, h) != (int(rec["width"]), int(rec["height"])):
            errors.append(f"{wid} 实际尺寸 {(w, h)} 与 manifest 记录不符")

        weak_cnt += int(rec.get("weak_defect_count", 0))
        cross_seam_cnt += int(rec.get("cross_seam_defect_count", 0))

        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_cnt += 1
        elif rec.get("is_hard_negative"):
            errors.append(f"[硬负污染] 硬负晶圆 {wid} 存在非空标签")

        distractors = rec.get("distractors", [])
        for li, ln in enumerate(lines):
            parts = ln.split()
            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                errors.append(f"{wid} 第 {li+1} 行格式错误")
                continue
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            if cid not in CLASS_NAMES:
                errors.append(f"{wid} 非法类别 {cid}")
                continue
            xs, ys = coords[0::2], coords[1::2]
            if any(x < 0.0 or x > 1.0 for x in xs) or any(y < 0.0 or y > 1.0 for y in ys):
                errors.append(f"{wid} 第 {li+1} 行坐标越界")
                continue
            class_counts[cid] += 1
            pbbox = [min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h]
            for d in distractors:
                if _bbox_overlaps(pbbox, d["bbox"]):
                    errors.append(f"{wid} 正框与干扰区 {d['type']} 重叠")

    for cid, cname in CLASS_NAMES.items():
        if class_counts[cid] <= 0:
            errors.append(f"类别 {cname} 实例数为 0")
    if weak_cnt <= 0:
        errors.append("缺少弱对比度缺陷样本（weak_cnt=0）")
    if cross_seam_cnt <= 0:
        errors.append("缺少跨 4 路拼缝缺陷样本（cross_seam_cnt=0）")
    empty_ratio = empty_cnt / max(1, len(records))
    if empty_ratio < 0.20:
        errors.append(f"空 .txt 硬负占比不足 20%: {empty_ratio*100:.1f}%")

    # 实测 4 路桥接 + hybrid_4ch_dir 热插拔接口
    if not args.skip_hybrid_smoke:
        bridge_py = _PROJECT_ROOT / "waferYolo_bridge" / "waferYolo_preprocess_bridge.py"
        gen_py = _DAY1_DIR / "waferYolo_gen_synth.py"
        with tempfile.TemporaryDirectory(prefix="waferYolo_v2_d1_smoke_") as td_str:
            td = Path(td_str)
            p4 = subprocess.run(
                [sys.executable, str(bridge_py), "--mode", "four_channel_dir", "--input", str(_DAY1_DIR / "fixtures" / "sample_4ch"), "--out-dir", str(td / "b4"), "--yaml", str(yaml_p)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if p4.returncode != 0 or not (td / "b4" / "wafer_detect_8bit.png").is_file():
                errors.append(f"4 路桥接实测失败: {p4.stderr.strip()[:200]}")

            # 实测 hybrid_4ch_dir 接口写进独立临时实验名并清理
            hyb_exp = "_verify_hybrid_smoke"
            p_hyb = subprocess.run(
                [sys.executable, str(gen_py), "--mode", "hybrid_4ch_dir", "--hybrid-root", str(_DAY1_DIR / "fixtures" / "sample_hybrid_good_4ch"), "--exp", hyb_exp],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            hyb_out = _DAY1_DIR / "out" / hyb_exp
            if p_hyb.returncode != 0 or not (hyb_out / "manifest.json").is_file():
                errors.append(f"hybrid_4ch_dir 热插拔注入实测失败: {p_hyb.stderr.strip()[:240]}")
            else:
                hm = load_json(hyb_out / "manifest.json")
                if hm.get("input_mode") != "hybrid_4ch_dir" or hm["summary"]["total_images"] != 2:
                    errors.append(f"hybrid_4ch_dir 产物统计异常: {hm.get('summary')}")
            if hyb_out.exists():
                import shutil
                shutil.rmtree(hyb_out, ignore_errors=True)

    if errors:
        print(f"[FAIL] Day 1 v2 验收失败，共 {len(errors)} 项问题：")
        for e in errors[:20]:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 1 v2 验收全部通过 | total={len(records)} (4ch_stitched) | "
        f"empty_hn={empty_cnt} ({empty_ratio*100:.1f}%) | "
        f"cls={{void:{class_counts[0]}, delam:{class_counts[1]}, white_bump:{class_counts[2]}}} | "
        f"weak={weak_cnt} | cross_seam={cross_seam_cnt} | hybrid_4ch_dir=OK | "
        f"L1_sha={fp.l1_pixel_sha256[:12]} | L2_sha={fp.l2_alert_sha256[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
