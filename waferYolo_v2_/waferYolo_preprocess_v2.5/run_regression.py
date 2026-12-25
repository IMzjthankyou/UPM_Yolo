# -*- coding: utf-8 -*-
"""
4 通道晶圆超声 C 扫描预处理自动化回归验收脚本（对接规范第一部分 T01 ~ T08）
自动调用 wafer_preprocess_cli.exe 跑通 regression_cases/ 全部考题并输出定量红线验收总表。
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def measure_residual_zigzag_px(img_u8: np.ndarray, active_thresh: float = 10.0) -> float:
    """独立测算输出图像中残余的奇偶行水平错位量（单位：像素）。"""
    f = img_u8.astype(np.float32)
    h, w = f.shape
    even = f[0::2, :]
    odd = f[1::2, :]
    pair_rows = min(even.shape[0] - 1, odd.shape[0] - 1)
    if pair_rows < 8:
        return 0.0
    even_a = even[1:1 + pair_rows, :]
    odd_a = 0.5 * (odd[0:pair_rows, :] + odd[1:1 + pair_rows, :])

    col_max = f.max(axis=0)
    xs = np.where(col_max > active_thresh)[0]
    if len(xs) < 64:
        return 0.0
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    num_blocks = 5
    bw = (x1 - x0) // num_blocks
    shifts = []
    for b in range(num_blocks):
        bx = x0 + b * bw
        bx1 = x1 if b == num_blocks - 1 else bx + bw
        eb = even_a[:, bx:bx1]
        ob = odd_a[:, bx:bx1]
        if eb.max() <= active_thresh:
            continue
        eg = cv2.Sobel(eb, cv2.CV_64F, 1, 0, ksize=3)
        og = cv2.Sobel(ob, cv2.CV_64F, 1, 0, ksize=3)
        hann = cv2.createHanningWindow((og.shape[1], og.shape[0]), cv2.CV_64F)
        (sx, _), resp = cv2.phaseCorrelate(og, eg, hann)
        if resp >= 0.05:
            shifts.append(float(sx))
    if not shifts:
        return 0.0
    return float(np.median(shifts))


def measure_circular_defect(
    img_u8: np.ndarray,
    center_xy: tuple[float, float],
    radius_px: int,
) -> dict:
    """使用 50% 半高宽 (FWHM) 准则测量圆形缺陷面积与连通域数。"""
    h, w = img_u8.shape
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    pad = radius_px + 18
    x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
    y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
    roi = img_u8[y0:y1, x0:x1].astype(np.float32)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)

    core_mask = dist <= max(3.0, radius_px * 0.5)
    ring_mask = (dist >= radius_px + 6.0) & (dist <= radius_px + 14.0) & (roi > 40.0)
    gate_mask = dist <= (radius_px + 8.0)

    peak = float(np.median(roi[core_mask])) if np.any(core_mask) else 0.0
    bg = float(np.median(roi[ring_mask])) if np.any(ring_mask) else 0.0
    thr = 0.5 * (peak + bg)

    bw = ((roi >= thr) & gate_mask).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    valid_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_labels) if stats[i, cv2.CC_STAT_AREA] >= 12]
    total_area = sum(valid_areas)
    return {
        "bg_meas": round(bg, 2),
        "peak_meas": round(peak, 2),
        "fwhm_thr": round(thr, 2),
        "area_px": int(total_area),
        "num_components": len(valid_areas),
    }


def measure_channel_bg_means(img_u8: np.ndarray, channel_y_ranges: list[list[float]]) -> list[float]:
    """在拼接结果图各通道非重叠核心区独立测算 4 通道有效硅片背景均值。"""
    h, w = img_u8.shape
    means = []
    # 计算每个通道避开重叠带的核心 Y 区间
    for i in range(4):
        y0 = int(round(channel_y_ranges[i][0]))
        y1 = int(round(channel_y_ranges[i][1]))
        if i > 0:
            y0 = max(y0, int(round(channel_y_ranges[i - 1][1])) + 5)
        if i < 3:
            y1 = min(y1, int(round(channel_y_ranges[i + 1][0])) - 5)
        y0 = max(0, min(h - 1, y0))
        y1 = max(y0 + 1, min(h, y1))
        band = img_u8[y0:y1, :]
        # 选取有效硅片与正常 Die 背景像素（排除纯黑水槽、极暗切割道边缘及强饱和缺陷）
        valid = band[(band >= 30) & (band <= 210)]
        means.append(round(float(np.mean(valid)), 2) if valid.size > 0 else 0.0)
    return means


def measure_weak_void_contrasts(img_u8: np.ndarray, weak_defects: list[dict]) -> list[dict]:
    """测算 T06 每个弱对比度微空洞的处理后局部对比度及相对输入/真值的降幅 (%)。"""
    h, w = img_u8.shape
    results = []
    for d in weak_defects:
        dx, dy, dr = int(d["x"]), int(d["y"]), int(d["r"])
        pad = dr + 10
        x0, x1 = max(0, dx - pad), min(w, dx + pad + 1)
        y0, y1 = max(0, dy - pad), min(h, dy + pad + 1)
        patch = img_u8[y0:y1, x0:x1].astype(np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist = np.hypot(xx - dx, yy - dy)

        core_mask = dist <= max(2.0, dr - 2.0)
        ring_mask = (dist >= dr + 3.0) & (dist <= dr + 8.0) & (patch > 75.0)
        core_mean = float(np.mean(patch[core_mask])) if np.any(core_mask) else 0.0
        bg_med = float(np.median(patch[ring_mask])) if np.any(ring_mask) else 0.0
        meas_c = core_mean - bg_med
        ref_c = float(d["ref_contrast"])
        raw_c = float(d.get("raw_contrast", ref_c))
        drop_vs_raw = (raw_c - meas_c) / max(1e-3, raw_c) * 100.0
        drop_vs_gt = (ref_c - meas_c) / max(1e-3, ref_c) * 100.0
        results.append({
            "name": d["name"],
            "near_street": bool(d.get("near_street", False)),
            "ref_contrast": round(ref_c, 2),
            "raw_contrast": round(raw_c, 2),
            "meas_contrast": round(meas_c, 2),
            "drop_vs_raw_pct": round(drop_vs_raw, 2),
            "drop_vs_gt_pct": round(drop_vs_gt, 2),
        })
    return results


def parse_cli_logs(stdout_text: str, stderr_text: str) -> dict:
    """从旧版/新版 CLI 标准输出中解析关键诊断信息（作为无 --diag-json 时的兼容解析器）。"""
    text = stdout_text + "\n" + stderr_text
    stage1_shifts = []
    for m in re.finditer(r"\[Stage 1\]\s*Ch(\d+)\s+奇偶行校正量=([+-]?\d+(?:\.\d+)?)\s*px", text):
        stage1_shifts.append((int(m.group(1)), float(m.group(2))))
    stage1_shifts.sort(key=lambda x: x[0])

    stage2_offsets = []
    stage2_fallbacks = []
    for m in re.finditer(
        r"\[Stage 2\]\s*Ch(\d+)-Ch(\d+)\s+偏移=\(([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\).*?(?:\[回退静态标定\])?",
        text,
    ):
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_end = text.find("\n", m.end())
        line = text[line_start:(line_end if line_end != -1 else len(text))]
        stage2_offsets.append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
        stage2_fallbacks.append("回退静态标定" in line)
    stage2_offsets.sort(key=lambda x: x[0])

    elapsed_ms = None
    m_time = re.search(r"总耗时=([0-9.]+)\s*ms", text)
    if m_time:
        elapsed_ms = float(m_time.group(1))

    has_quality_warn = ("WARN_NEED_REVIEW" in text) or ("质量告警" in text) or ("气泡" in text and "WARN" in text)
    return {
        "stage1_shifts": [v for _, v in stage1_shifts],
        "stage2_offsets": [[dx, dy] for _, dx, dy in stage2_offsets],
        "stage2_fallbacks": stage2_fallbacks,
        "elapsed_ms": elapsed_ms,
        "quality_warning": has_quality_warn,
    }


def check_cli_supports_diag_json(cli_exe: Path, env: dict) -> bool:
    proc = subprocess.run(
        [str(cli_exe), "--help"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )
    return "--diag-json" in (proc.stdout + proc.stderr)


def imread_unicode_gray(path: Path) -> np.ndarray | None:
    """兼容 Windows 中文路径的 8-bit 灰度图像读取。"""
    if not path.exists():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def evaluate_case(
    case_dir: Path,
    cli_exe: Path,
    config_path: Path,
    out_root: Path,
    supports_diag_json: bool,
    env: dict,
) -> dict:
    gt = json.loads((case_dir / "ground_truth.json").read_text(encoding="utf-8"))
    case_id = gt.get("case_id", case_dir.name)
    out_dir = out_root / case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_json_path = out_dir / "diag.json"
    if diag_json_path.exists():
        diag_json_path.unlink()

    ch_paths = [str(case_dir / f"ch{i}.png") for i in range(4)]
    cmd = [str(cli_exe), "--config", str(config_path), "--out", str(out_dir)]
    if supports_diag_json:
        cmd.extend(["--diag-json", str(diag_json_path)])
    cmd.extend(ch_paths)

    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )
    parsed = parse_cli_logs(proc.stdout, proc.stderr)
    diag = None
    if supports_diag_json and diag_json_path.exists():
        diag = json.loads(diag_json_path.read_text(encoding="utf-8"))

    status_code = diag["status_code"] if diag else (0 if proc.returncode == 0 else proc.returncode)
    elapsed_ms = diag["elapsed_ms"] if diag else parsed["elapsed_ms"]
    stage1_shifts = diag["stage1_shifts"] if diag else parsed["stage1_shifts"]
    stage2_offsets = diag["stage2_offsets"] if diag else parsed["stage2_offsets"]
    stage2_fallbacks = diag["stage2_fallbacks"] if diag else parsed["stage2_fallbacks"]
    quality_warning = bool(diag["quality_warning"]) if diag else parsed["quality_warning"]
    status_name = diag["status_name"] if diag else ("OK" if proc.returncode == 0 else f"EXIT_{proc.returncode}")

    failures = []
    metrics = {
        "status_code": status_code,
        "status_name": status_name,
        "exit_code": proc.returncode,
        "elapsed_ms": round(elapsed_ms, 1) if elapsed_ms is not None else None,
    }

    expected_status = gt["expected_status"]

    # 1. REJECT 类考题（T08 必拒判）
    if expected_status == "REJECT":
        exp_code = gt.get("expected_error_code")
        if status_code == 0 or proc.returncode == 0:
            failures.append(f"必拒判挂科：返回了 0 (期望错误码 {exp_code})")
        elif exp_code is not None and status_code != exp_code:
            failures.append(f"错误码不匹配：实际 {status_code} ({status_name})，期望 {exp_code}")
        return {
            "case_id": case_id,
            "passed": len(failures) == 0,
            "expected": f"REJECT({exp_code})",
            "metrics": metrics,
            "failures": failures,
        }

    # 2. PASS / WARN 类考题
    if expected_status == "PASS":
        if status_code != 0:
            failures.append(f"期望状态 0 (WAFER_OK)，实际 {status_code} ({status_name})")
    elif expected_status == "WARN":
        exp_code = gt.get("expected_error_code", 3001)
        if status_code != exp_code and not quality_warning:
            failures.append(f"未触发质量告警：实际状态 {status_code} ({status_name})，期望 {exp_code}")
        elif exp_code is not None and status_code != exp_code:
            failures.append(f"告警状态码不符：实际 {status_code} ({status_name})，期望 {exp_code}")
        if gt.get("expect_quality_warning") and not quality_warning:
            failures.append("诊断未标记 quality_warning=true")

    det_path = out_dir / "wafer_detect_8bit.png"
    if not det_path.exists():
        failures.append("未生成输出检测图 wafer_detect_8bit.png")
        return {
            "case_id": case_id,
            "passed": False,
            "expected": expected_status,
            "metrics": metrics,
            "failures": failures,
        }

    det_img = imread_unicode_gray(det_path)
    if det_img is None or det_img.size == 0:
        failures.append("输出检测图读取失败或为空")
        return {
            "case_id": case_id,
            "passed": False,
            "expected": expected_status,
            "metrics": metrics,
            "failures": failures,
        }

    # 检查奇偶行对齐残余误差
    if "injected_odd_row_shift_px" in gt and "max_allowed_align_err_px" in gt:
        resid_zz = measure_residual_zigzag_px(det_img)
        metrics["residual_zigzag_px"] = round(resid_zz, 3)
        metrics["stage1_shifts"] = [round(x, 3) for x in stage1_shifts]
        if abs(resid_zz) > float(gt["max_allowed_align_err_px"]):
            failures.append(
                f"奇偶行残余错位超红线：{resid_zz:+.3f} px (上限 ±{gt['max_allowed_align_err_px']} px, Stage1={metrics['stage1_shifts']})"
            )

    # 检查通道配准偏移误差
    if "true_offsets" in gt and "max_allowed_offset_err_px" in gt:
        true_offs = gt["true_offsets"]
        if len(stage2_offsets) != len(true_offs):
            failures.append(f"Stage 2 偏移数量异常：得到 {len(stage2_offsets)} 组")
        else:
            errs = []
            for idx, ((ex, ey), (tx, ty)) in enumerate(zip(stage2_offsets, true_offs)):
                err_mag = float(np.hypot(ex - tx, ey - ty))
                errs.append(round(err_mag, 3))
            max_off_err = max(errs) if errs else 999.0
            metrics["offset_errs_px"] = errs
            metrics["max_offset_err_px"] = round(max_off_err, 3)
            if any(stage2_fallbacks):
                failures.append(f"Stage 2 发生意外静态回退: {stage2_fallbacks}")
            if max_off_err > float(gt["max_allowed_offset_err_px"]):
                failures.append(
                    f"通道配准偏移误差超红线：max={max_off_err:.3f} px (上限 {gt['max_allowed_offset_err_px']} px, 逐对={errs})"
                )

    # 检查缺陷像素面积与跨缝完整性
    if "defect_spec" in gt and "injected_defect_area_px" in gt:
        dspec = gt["defect_spec"]
        dmeas = measure_circular_defect(det_img, (dspec["x"], dspec["y"]), int(dspec["r"]))
        gt_area = int(gt["injected_defect_area_px"])
        area_err_pct = abs(dmeas["area_px"] - gt_area) / max(1, gt_area) * 100.0
        dmeas["gt_area_px"] = gt_area
        dmeas["area_err_pct"] = round(area_err_pct, 2)
        metrics["defect_meas"] = dmeas
        max_pct = float(gt.get("max_defect_area_err_pct", 5.0))
        if area_err_pct > max_pct:
            failures.append(
                f"缺陷面积误差超红线：{area_err_pct:.2f}% (实测 {dmeas['area_px']} vs 真值 {gt_area}, 上限 {max_pct}%)"
            )
        exp_comp = gt.get("expected_defect_components")
        if exp_comp is not None and dmeas["num_components"] != exp_comp:
            failures.append(
                f"跨缝缺陷连通域异常：检测到 {dmeas['num_components']} 个分量 (期望 {exp_comp} 个，禁止切裂)"
            )

    # 检查 4 通道归一化后背景均值极差
    if "max_channel_mean_spread" in gt and "channel_y_ranges" in gt:
        ch_means = measure_channel_bg_means(det_img, gt["channel_y_ranges"])
        spread = max(ch_means) - min(ch_means)
        metrics["ch_bg_means"] = ch_means
        metrics["ch_mean_spread"] = round(spread, 2)
        if diag and "ch_mean" in diag:
            metrics["diag_ch_mean"] = [round(v, 2) for v in diag["ch_mean"]]
        if spread > float(gt["max_channel_mean_spread"]):
            failures.append(
                f"4 通道背景均值极差超红线：{spread:.2f} 灰阶 (均值={ch_means}, 上限 {gt['max_channel_mean_spread']})"
            )

    # 检查 T06 弱对比度微空洞局部对比度降幅（同时卡控单空洞相对输入降幅 <= 10% 与整体相对真值均降 <= 10%）
    if "weak_defects" in gt and "max_contrast_drop_pct" in gt:
        wres = measure_weak_void_contrasts(det_img, gt["weak_defects"])
        max_drop_raw = max(r["drop_vs_raw_pct"] for r in wres)
        mean_drop_raw = float(np.mean([r["drop_vs_raw_pct"] for r in wres]))
        mean_drop_gt = float(np.mean([r["drop_vs_gt_pct"] for r in wres]))
        metrics["weak_voids"] = wres
        metrics["max_contrast_drop_pct"] = round(max_drop_raw, 2)
        metrics["mean_contrast_drop_raw_pct"] = round(mean_drop_raw, 2)
        metrics["mean_contrast_drop_gt_pct"] = round(mean_drop_gt, 2)
        limit_pct = float(gt["max_contrast_drop_pct"])
        if max_drop_raw > limit_pct:
            failures.append(
                f"弱空洞相对输入局部对比度降幅超红线：最大降幅 {max_drop_raw:.2f}% (均降 {mean_drop_raw:.2f}%, 上限 {limit_pct}%)"
            )
        if mean_drop_gt > limit_pct:
            failures.append(
                f"弱空洞整体相对无噪真值对比度均降超红线：{mean_drop_gt:.2f}% (上限 {limit_pct}%)"
            )

    if diag and "quality_warning" in diag:
        metrics["quality_warning"] = diag["quality_warning"]
        if "bubble_area_px" in diag:
            metrics["bubble_area_px"] = diag["bubble_area_px"]
        if "saturated_area_px" in diag:
            metrics["saturated_area_px"] = diag["saturated_area_px"]

    return {
        "case_id": case_id,
        "passed": len(failures) == 0,
        "expected": expected_status,
        "metrics": metrics,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="4 通道晶圆超声 C 扫描预处理自动化回归验收脚本")
    parser.add_argument("--cases-dir", type=str, default="regression_cases", help="考题目录")
    parser.add_argument("--cli", type=str, default=None, help="CLI 可执行文件路径（默认优先使用 build_mcp/wafer_preprocess_cli.exe）")
    parser.add_argument("--config", type=str, default="config/wafer_preprocess.yaml", help="YAML 配置文件路径")
    parser.add_argument("--out-dir", type=str, default="regression_out", help="回归输出目录")
    parser.add_argument("--opencv-bin", type=str, default=r"D:\opencv\build\x64\vc16\bin", help="OpenCV DLL 目录")
    parser.add_argument("--report-json", type=str, default=None, help="可选：保存结构化 JSON 报告路径")
    args = parser.parse_args()

    if args.cli:
        cli_exe = Path(args.cli)
    else:
        candidates = [
            Path("build_mcp/wafer_preprocess_cli.exe"),
            Path("build/Release/wafer_preprocess_cli.exe"),
            Path("build/wafer_preprocess_cli"),
            Path("build_mcp/wafer_preprocess_cli"),
        ]
        cli_exe = next((p for p in candidates if p.exists()), candidates[1])
    config_path = Path(args.config)
    cases_dir = Path(args.cases_dir)
    out_root = Path(args.out_dir)

    if not cli_exe.exists():
        print(f"[ERROR] 找不到 CLI 可执行文件: {cli_exe}", file=sys.stderr)
        return 2

    env = os.environ.copy()
    if args.opencv_bin and Path(args.opencv_bin).exists():
        env["PATH"] = f"{args.opencv_bin}{os.pathsep}{env.get('PATH', '')}"

    supports_diag_json = check_cli_supports_diag_json(cli_exe, env)
    case_dirs = sorted([p for p in cases_dir.iterdir() if p.is_dir() and (p / "ground_truth.json").exists()])
    if not case_dirs:
        print(f"[ERROR] 在 {cases_dir} 中未找到任何有效考题目录", file=sys.stderr)
        return 2

    print("=" * 92)
    print(f"回归验收执行: CLI={cli_exe.name} | Config={config_path.name} | DiagJSON={supports_diag_json}")
    print("=" * 92)

    results = []
    for cdir in case_dirs:
        res = evaluate_case(cdir, cli_exe, config_path, out_root, supports_diag_json, env)
        results.append(res)
        tag = "PASS" if res["passed"] else "FAIL"
        m = res["metrics"]
        summary_parts = [f"code={m['status_code']}"]
        if m.get("elapsed_ms") is not None:
            summary_parts.append(f"{m['elapsed_ms']:.1f}ms")
        if "residual_zigzag_px" in m:
            summary_parts.append(f"zz={m['residual_zigzag_px']:+.3f}px")
        if "max_offset_err_px" in m:
            summary_parts.append(f"offErr={m['max_offset_err_px']:.3f}px")
        if "defect_meas" in m:
            dm = m["defect_meas"]
            summary_parts.append(f"areaErr={dm['area_err_pct']:.2f}%(comp={dm['num_components']})")
        if "ch_mean_spread" in m:
            summary_parts.append(f"meanSpread={m['ch_mean_spread']:.2f}")
        if "max_contrast_drop_pct" in m:
            summary_parts.append(f"maxDrop={m['max_contrast_drop_pct']:.2f}%")
        if "bubble_area_px" in m or "saturated_area_px" in m:
            summary_parts.append(f"warn={m.get('quality_warning')}(bub={m.get('bubble_area_px',0)},sat={m.get('saturated_area_px',0)})")

        print(f"[{tag}] {res['case_id']:<24} | {' | '.join(summary_parts)}")
        for fmsg in res["failures"]:
            print(f"       -> {fmsg}")

    passed_cnt = sum(1 for r in results if r["passed"])
    total_cnt = len(results)
    print("=" * 92)
    print(f"回归汇总: {passed_cnt}/{total_cnt} PASS")
    print("=" * 92)

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0 if passed_cnt == total_cnt else 1


if __name__ == "__main__":
    sys.exit(main())
