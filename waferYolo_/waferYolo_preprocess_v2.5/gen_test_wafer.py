# -*- coding: utf-8 -*-
"""
超声 C-scan 晶圆仿真测试图生成器（V2.3 综合压测版）
支持通过 --scenario 一键切换第一梯队全部压力测试场景与 T01~T08 回归压测集，适配 C++ V2.3 预处理流水线：
  - baseline           : 标准异质探头基准（增益/偏置/焦斑/白噪声散斑/锯齿）
  - tilt               : 探头阵列微倾斜（Ch2 注入 +0.22 deg 旋转，测 Stage 2 倾斜角诊断）
  - water_shading      : 各探头独立水距衰减斜坡（测 Stage 2 梯度匹配与 Stage 3 鲁棒性）
  - overlap_artifacts  : 重叠区大面积饱和分层 + 耦合黑气泡 + 大横向错位
  - weak_defects       : 弱对比度微小空洞(+18~+26 gray)与微裂纹（测双边滤波保弱缺陷能力）
  - correlated_speckle : 焦斑尺度空间相关声学散斑（测 Stage 3.5 估噪与自适应均衡）
  - full_stress        : 综合终极压测（上述 5 项物理退化全部叠加）
  - all                : 一次性生成上述全部 7 套场景至 test_data/<scenario>/
  - regression         : 按规范第一部分生成 T01~T08 极端物理边界压力测试集至 regression_cases/
"""
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np


SCENARIO_NAMES = [
    "baseline",
    "tilt",
    "water_shading",
    "overlap_artifacts",
    "weak_defects",
    "correlated_speckle",
    "full_stress",
]


def inject_zigzag_shift(img: np.ndarray, odd_row_shift_px: int) -> np.ndarray:
    """模拟往复弓字形扫描的奇偶行水平错位（奇数行整体水平平移）。"""
    out = img.copy()
    if odd_row_shift_px != 0:
        out[1::2, :] = np.roll(out[1::2, :], shift=odd_row_shift_px, axis=1)
    return out


def inject_channel_decay(ch_img: np.ndarray, gain: float, bias: float) -> np.ndarray:
    """模拟单个探头通道增益衰减与基线漂移（保留纯黑水槽底噪或模拟直流偏置漂移）。"""
    decayed = ch_img.astype(np.float32) * gain + bias
    return np.clip(np.round(decayed), 0, 255).astype(np.uint8)


def inject_circular_defect(
    img: np.ndarray,
    center: tuple[int, int],
    radius_px: int,
    intensity: float,
) -> int:
    """注入已知精确像素面积的圆形缺陷，返回真实像素面积。"""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(center[0]), int(center[1])), int(radius_px), 255, thickness=-1)
    img[mask > 0] = intensity
    return int(np.count_nonzero(mask))


def imwrite_unicode_png(path: Path, img: np.ndarray) -> None:
    """兼容 Windows 中文路径的 PNG 图像保存。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {path}")
    buf.tofile(str(path))


def save_case(
    out_root: Path,
    case_name: str,
    channels: list[np.ndarray],
    gt: dict,
    gt_ref: np.ndarray | None = None,
) -> None:
    """保存 4 通道 8-bit 灰度输入图与对应的真值考核标准。"""
    case_dir = out_root / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    for idx, ch in enumerate(channels):
        imwrite_unicode_png(case_dir / f"ch{idx}.png", ch)
    if gt_ref is not None:
        imwrite_unicode_png(case_dir / "gt_wafer_ref.png", gt_ref)
    with open(case_dir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2, ensure_ascii=False)


def make_base_wafer(
    size: int = 1200,
    seed: int = 42,
    focal_sigma: float = 1.8,
    add_overlap_artifacts: bool = False,
    add_weak_defects: bool = False,
    seam_ys=(320, 600, 880),
):
    rng = np.random.default_rng(seed)
    h = w = size
    cy, cx, r = h // 2, w // 2, int(size * 0.44)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)

    # 圆形晶圆 + 底部 V 型 Notch
    wafer = (dist <= r) & ~((yy > cy + r - 18) & (np.abs(xx - cx) < (yy - (cy + r - 18)) * 0.9))
    img = np.zeros((h, w), dtype=np.float32)
    img[wafer] = (88.0 + 7.0 * (xx - cx) / r - 5.0 * (yy - cy) / r)[wafer]

    # Die 网格 + 微凸点 + 每颗 Die 独特的 L 形 RDL 走线
    pitch = 96
    for y0 in range(0, h, pitch):
        img[y0:min(h, y0 + 5), :] = np.where(wafer[y0:min(h, y0 + 5), :], 55.0, 0.0)
    for x0 in range(0, w, pitch):
        img[:, x0:min(w, x0 + 5)] = np.where(wafer[:, x0:min(w, x0 + 5)], 55.0, 0.0)

    for iy, y0 in enumerate(range(12, h - 12, pitch)):
        for ix, x0 in enumerate(range(12, w - 12, pitch)):
            y1, x1 = min(h, y0 + pitch - 18), min(w, x0 + pitch - 18)
            sub = wafer[y0:y1, x0:x1]
            if not np.any(sub):
                continue
            img[y0:y1, x0:x1][sub] = float(rng.uniform(96.0, 114.0))
            for by in range(y0 + 10, y1 - 6, 16):
                for bx in range(x0 + 10, x1 - 6, 16):
                    if wafer[by, bx]:
                        cv2.circle(img, (bx, by), 3, 136.0, -1)
            rx = x0 + 10 + ((ix * 13 + iy * 7) % 28)
            ry = y0 + 10 + ((ix * 5 + iy * 11) % 28)
            if ry + 16 < y1 and rx + 18 < x1 and wafer[ry + 8, rx + 8]:
                cv2.line(img, (rx, ry), (rx + 18, ry), 146.0, 2)
                cv2.line(img, (rx, ry), (rx, ry + 16), 146.0, 2)

    defects_meta = []

    # 常规高对比度空洞（含跨缝空洞）与 45° 斜裂纹
    std_voids = [
        (cx - 180, cy - 120, 16, 220.0, "void_interior_1"),
        (cx + 140, cy - 40,  12, 215.0, "void_interior_2"),
        (cx - 130, seam_ys[0], 15, 222.0, "void_cross_seam_01"),
        (cx + 80,  seam_ys[1], 18, 225.0, "void_cross_seam_12"),
        (cx - 50,  seam_ys[2], 14, 218.0, "void_cross_seam_23"),
    ]
    for vx, vy, vr, val, name in std_voids:
        cv2.circle(img, (int(vx), int(vy)), int(vr), float(val), -1)
        defects_meta.append({"name": name, "type": "void_strong", "x": int(vx), "y": int(vy), "r": int(vr), "gray": val})

    cv2.line(img, (cx + 100, cy + 80), (cx + 220, cy + 200), 230.0, 3)
    defects_meta.append({"name": "crack_strong", "type": "crack", "p1": [cx + 100, cy + 80], "p2": [cx + 220, cy + 200]})

    # 第一梯队压测项：弱对比度微小空洞（比周围局部背景仅亮 +18 ~ +26 gray）与细微裂纹
    if add_weak_defects:
        def snap_to_die_center(x_approx: int, y_approx: int):
            gx = int(round((x_approx - 48) / pitch)) * pitch + 48
            gy = int(round((y_approx - 48) / pitch)) * pitch + 48
            return gx, gy

        weak_specs = [
            (*snap_to_die_center(cx - 170, cy - 350), 7, 24.0, "weak_void_ch0_delta24"),   # 落在 Ch0（高噪通道）
            (*snap_to_die_center(cx - 70,  cy - 170), 6, 20.0, "weak_void_ch1_delta20"),   # 落在 Ch1（干净基准）
            (*snap_to_die_center(cx + 210, cy + 120), 8, 22.0, "weak_void_ch2_delta22"),   # 落在 Ch2（中噪通道）
            (*snap_to_die_center(cx - 170, cy + 310), 7, 26.0, "weak_void_ch3_delta26"),   # 落在 Ch3（极高噪通道）
            (*snap_to_die_center(cx + 120, cy - 170), 5, 18.0, "weak_micro_void_delta18"), # 极小弱空洞 (r=5, +18)
        ]
        for wx, wy, wr, delta_g, wname in weak_specs:
            # 在无微凸点的平坦区或局部基底上直接抬升固定对比度，确保真值对比度精确可控
            if not wafer[wy, wx]:
                continue
            patch_loc = img[wy - wr - 6:wy + wr + 7, wx - wr - 6:wx + wr + 7]
            bg_local = float(np.median(patch_loc[patch_loc > 65.0])) if np.any(patch_loc > 65.0) else 105.0
            target_g = min(235.0, bg_local + delta_g)
            # 先把该缺陷外围极小邻域铺成平滑硅片基底再画弱空洞，便于定量测对比度保留率
            cv2.circle(img, (wx, wy), wr + 6, bg_local, -1)
            cv2.circle(img, (wx, wy), wr, target_g, -1)
            defects_meta.append({
                "name": wname, "type": "void_weak",
                "x": wx, "y": wy, "r": wr,
                "bg_gray": round(bg_local, 2), "delta_gray": delta_g, "peak_gray": round(target_g, 2)
            })

        # 弱对比度微裂纹（宽度 2 px，仅比局部背景亮 +24）
        p1, p2 = (cx - 230, cy + 70), (cx - 150, cy + 135)
        bg_c = float(np.median(img[p1[1]:p2[1], p1[0]:p2[0]]))
        cv2.line(img, p1, p2, min(235.0, bg_c + 24.0), 2)
        defects_meta.append({"name": "weak_crack_delta24", "type": "crack_weak", "p1": list(p1), "p2": list(p2), "delta_gray": 24.0})

    # 第一梯队压测项：重叠区极端干扰（大面积饱和分层 + 耦合气泡黑斑）
    if add_overlap_artifacts:
        # Ch1-Ch2 重叠带：大面积强饱和分层（灰度 252）
        cv2.ellipse(img, (cx - 200, seam_ys[1]), (78, 25), 8, 0, 360, 252.0, -1)
        defects_meta.append({"name": "overlap_saturated_delam", "type": "delam_sat", "x": cx - 200, "y": seam_ys[1], "axes": [78, 25], "gray": 252.0})
        # Ch2-Ch3 重叠带：大面积无耦合空气气泡（灰度 3）
        cv2.circle(img, (cx + 165, seam_ys[2]), 34, 3.0, -1)
        defects_meta.append({"name": "overlap_coupling_bubble", "type": "bubble_dark", "x": cx + 165, "y": seam_ys[2], "r": 34, "gray": 3.0})

    img[~wafer] = 0.0
    if focal_sigma > 0.05:
        blurred = cv2.GaussianBlur(img, (0, 0), focal_sigma)
        blurred[~wafer] = 0.0
        return blurred, defects_meta
    return img, defects_meta


def generate_correlated_speckle(shape, corr_sigma: float, rng: np.random.Generator) -> np.ndarray:
    """生成零均值、单位标准差的空间相关声学散斑场（颗粒尺度与探头焦斑相关）"""
    white = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    if corr_sigma <= 0.15:
        return white
    corr = cv2.GaussianBlur(white, (0, 0), corr_sigma)
    std = float(np.std(corr))
    if std > 1e-6:
        corr /= std
    return corr


def apply_probe_degradation(
    img_f: np.ndarray,
    backlash_x: float,
    gain: float,
    bias: float,
    gauss_sigma: float,
    speckle_sigma: float,
    speckle_corr_sigma: float,
    shading_slope_x: float,
    shading_slope_y: float,
    rng: np.random.Generator,
) -> np.ndarray:
    h, w = img_f.shape
    out = img_f.copy()

    active_pre = out > 1.5
    rad = np.zeros_like(out)

    # 1. 探头独立水距衰减斜坡 + 灵敏度增益/偏置
    if abs(shading_slope_x) > 1e-5 or abs(shading_slope_y) > 1e-5:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - 0.5 * w) / max(1.0, 0.5 * w)   # [-1, +1]
        yn = (yy - 0.5 * h) / max(1.0, 0.5 * h)   # [-1, +1]
        atten = np.clip(1.0 + shading_slope_x * xn + shading_slope_y * yn, 0.65, 1.35)
        rad[active_pre] = out[active_pre] * atten[active_pre] * gain + bias
    else:
        rad[active_pre] = out[active_pre] * gain + bias

    # 2. 物理声学散斑（源于晶圆内部微观散射体与探头焦斑相干干涉，随晶圆物理位置一起经历往复回程错位）
    speckle_field = generate_correlated_speckle(out.shape, speckle_corr_sigma, rng)
    speckle = speckle_field * speckle_sigma * (rad / 100.0)
    acoustic = np.where(active_pre, rad + speckle, 0.0).astype(np.float32)

    # 3. 往复弓字形偶数行反向间隙错位
    if abs(backlash_x) > 1e-6:
        M = np.array([[1.0, 0.0, backlash_x], [0.0, 1.0, 0.0]], dtype=np.float64)
        acoustic[0::2, :] = cv2.warpAffine(
            acoustic[0::2, :], M, (w, acoustic[0::2, :].shape[0]),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )

    # 4. 接收机电子高斯白噪声（采样采集端产生，独立于机械回程）与水槽背景底噪
    active_post = acoustic > 1.5
    gauss = rng.normal(0.0, gauss_sigma, size=out.shape).astype(np.float32)
    water = np.clip(rng.normal(0.8, 0.6, size=out.shape), 0.0, 3.0).astype(np.float32)

    noisy = np.where(active_post, acoustic + gauss, water)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def get_scenario_spec(name: str) -> dict:
    # 基础异质探头配置（与 V2.2 一致）
    spec = {
        "name": name,
        "size": 1200,
        "nominal_ov_y": 80,
        "true_offsets": [(6.4, -3.2), (-8.3, 4.6), (5.2, -2.5)],
        "true_backlash": [3.4, -2.6, 4.1, -1.8],
        "true_gb": [(0.82, 10.0), (1.00, 0.0), (1.18, -14.0), (0.86, 8.0)],
        "probe_focal": [2.0, 1.7, 1.8, 2.1],
        "probe_gauss": [6.8, 2.5, 4.8, 8.0],
        "probe_speckle": [4.0, 1.5, 2.8, 4.5],
        "probe_tilt_deg": [0.0, 0.0, 0.0, 0.0],
        "probe_shading_xy": [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        "speckle_corr_sigma": [0.0, 0.0, 0.0, 0.0],
        "add_overlap_artifacts": False,
        "add_weak_defects": False,
    }

    if name == "baseline":
        return spec
    elif name == "tilt":
        # Ch2 注入 +0.22° 物理安装微旋转角（跨 1200px 宽两端 Y 差约 4.6 px）
        spec["probe_tilt_deg"] = [0.0, 0.0, 0.22, 0.0]
    elif name == "water_shading":
        # 各探头叠加独立的单侧水距衰减（最高 ±15% 亮度倾斜）
        spec["probe_shading_xy"] = [(-0.14, 0.04), (0.05, -0.02), (0.15, 0.05), (-0.12, -0.04)]
    elif name == "overlap_artifacts":
        # 重叠区放饱和分层 + 黑气泡，并加大横向安装错位测试边缘缺口
        spec["true_offsets"] = [(14.6, -6.8), (-11.3, 5.4), (9.5, -4.2)]
        spec["add_overlap_artifacts"] = True
    elif name == "weak_defects":
        # 加入 +18 ~ +26 gray 低对比度微空洞与微裂纹
        spec["add_weak_defects"] = True
    elif name == "correlated_speckle":
        # 将声学散斑升级为焦斑尺度空间相关散斑（sigma_corr = 0.8 ~ 1.2 px）
        spec["probe_gauss"] = [2.2, 1.2, 1.8, 2.5]
        spec["probe_speckle"] = [7.8, 2.6, 5.2, 8.8]
        spec["speckle_corr_sigma"] = [1.1, 0.8, 0.9, 1.2]
    elif name == "full_stress":
        # 第一梯队 5 项退化全部叠加的终极综合压力测试
        spec["true_offsets"] = [(13.5, -5.8), (-10.6, 5.2), (8.4, -3.6)]
        spec["probe_tilt_deg"] = [0.0, 0.0, 0.20, 0.0]
        spec["probe_shading_xy"] = [(-0.12, 0.03), (0.04, -0.02), (0.13, 0.04), (-0.10, -0.03)]
        spec["probe_gauss"] = [3.5, 1.5, 2.5, 4.0]
        spec["probe_speckle"] = [6.5, 2.2, 4.5, 7.5]
        spec["speckle_corr_sigma"] = [1.0, 0.8, 0.9, 1.1]
        spec["add_overlap_artifacts"] = True
        spec["add_weak_defects"] = True
    else:
        raise ValueError(f"未知场景名: {name}，可选: {', '.join(SCENARIO_NAMES)}")
    return spec


def generate_scenario(name: str, out_dir: Path, seed: int = 2026) -> dict:
    spec = get_scenario_spec(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    size = spec["size"]
    nominal_ov_y = spec["nominal_ov_y"]
    true_offsets = spec["true_offsets"]
    true_backlash = spec["true_backlash"]
    true_gb = spec["true_gb"]

    ch_h, ch_w = (size + 3 * nominal_ov_y) // 4 + 20, size
    gpos = [[0.0, 0.0] for _ in range(4)]
    for i in range(1, 4):
        gpos[i][0] = gpos[i - 1][0] + true_offsets[i - 1][0]
        gpos[i][1] = gpos[i - 1][1] + ch_h - nominal_ov_y + true_offsets[i - 1][1]

    pad = 80
    base_x = pad - min(p[0] for p in gpos)
    base_y = pad - min(p[1] for p in gpos)

    # 计算三条接缝在 GT 坐标系下的近似 Y 位置，用于精准投放跨缝缺陷与重叠干扰
    seam_ys = tuple(
        int(round(0.5 * ((gpos[i][1] + ch_h) + gpos[i + 1][1]) - min(p[1] for p in gpos)))
        for i in range(3)
    )

    defects_meta = []
    for i in range(4):
        gt_i, defects_meta = make_base_wafer(
            size=size,
            seed=42,
            focal_sigma=spec["probe_focal"][i],
            add_overlap_artifacts=spec["add_overlap_artifacts"],
            add_weak_defects=spec["add_weak_defects"],
            seam_ys=seam_ys,
        )
        if i == 1:
            # 保存基准焦斑无噪 GT 供验收对照
            imwrite_unicode_png(out_dir / "gt_wafer_ref.png", np.clip(np.round(gt_i), 0, 255).astype(np.uint8))

        padded = cv2.copyMakeBorder(gt_i, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
        sx = base_x + gpos[i][0]
        sy = base_y + gpos[i][1]

        # 支持探头阵列微倾斜旋转（绕通道中心旋转 tilt_deg）
        cx_ch, cy_ch = ch_w * 0.5, ch_h * 0.5
        ang = math.radians(spec["probe_tilt_deg"][i])
        ca, sa = math.cos(ang), math.sin(ang)
        M = np.array([
            [ca, -sa, sx + cx_ch - ca * cx_ch + sa * cy_ch],
            [sa,  ca, sy + cy_ch - sa * cx_ch - ca * cy_ch],
        ], dtype=np.float64)

        ch_f = cv2.warpAffine(
            padded, M, (ch_w, ch_h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )

        g, b = true_gb[i]
        sh_x, sh_y = spec["probe_shading_xy"][i]
        ch_u8 = apply_probe_degradation(
            ch_f,
            backlash_x=true_backlash[i],
            gain=g,
            bias=b,
            gauss_sigma=spec["probe_gauss"][i],
            speckle_sigma=spec["probe_speckle"][i],
            speckle_corr_sigma=spec["speckle_corr_sigma"][i],
            shading_slope_x=sh_x,
            shading_slope_y=sh_y,
            rng=rng,
        )
        imwrite_unicode_png(out_dir / f"ch{i}.png", ch_u8)

    # 同步生成单张测试图（带弱对比度缺陷与空间相关散斑）
    gt_single, _ = make_base_wafer(
        size=1000, seed=99, focal_sigma=1.8,
        add_overlap_artifacts=False, add_weak_defects=spec["add_weak_defects"],
    )
    single_u8 = apply_probe_degradation(
        gt_single,
        backlash_x=3.25,
        gain=1.0,
        bias=0.0,
        gauss_sigma=spec["probe_gauss"][2],
        speckle_sigma=spec["probe_speckle"][2],
        speckle_corr_sigma=spec["speckle_corr_sigma"][2],
        shading_slope_x=spec["probe_shading_xy"][2][0],
        shading_slope_y=spec["probe_shading_xy"][2][1],
        rng=rng,
    )
    imwrite_unicode_png(out_dir / "wafer_single_raw.png", single_u8)

    # 保存场景真值清单 manifest.json，便于程序化核对误差
    manifest = {
        "scenario": name,
        "seed": seed,
        "ch_shape": [ch_h, ch_w],
        "nominal_ov_y": nominal_ov_y,
        "true_backlash": true_backlash,
        "true_offsets": [list(p) for p in true_offsets],
        "true_gb": [list(p) for p in true_gb],
        "expected_norm_gb": [[round(1.0 / g, 4), round(-b / g, 2)] for g, b in true_gb],
        "probe_tilt_deg": spec["probe_tilt_deg"],
        "probe_shading_xy": [list(p) for p in spec["probe_shading_xy"]],
        "speckle_corr_sigma": spec["speckle_corr_sigma"],
        "gt_origin_offset_in_ch_canvas": [round(min(p[0] for p in gpos), 3), round(min(p[1] for p in gpos), 3)],
        "seam_ys_gt": list(seam_ys),
        "defects": defects_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _make_stress_base_wafer(
    size: int = 1200,
    seed: int = 42,
    focal_sigma: float = 1.5,
    wafer_cy: int | None = None,
    wafer_r: int | None = None,
    notch_depth: int = 18,
    notch_half_w: float = 16.0,
    uniform_bg: bool = False,
    custom_defects: list[dict] | None = None,
    bubbles: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """生成用于 Part 1 压力测试集的底层晶圆图（返回 模糊后浮点图、晶圆掩码、缺陷真值清单）。"""
    rng = np.random.default_rng(seed)
    h = w = size
    cx = w // 2
    cy = h // 2 if wafer_cy is None else wafer_cy
    r = int(size * 0.44) if wafer_r is None else wafer_r
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)

    notch_top_y = cy + r - notch_depth
    slope_notch = notch_half_w / max(1.0, float(notch_depth))
    notch_mask = (yy > notch_top_y) & (np.abs(xx - cx) < (yy - notch_top_y) * slope_notch)
    wafer = (dist <= r) & ~notch_mask

    img = np.zeros((h, w), dtype=np.float32)
    if uniform_bg:
        img[wafer] = 92.0
    else:
        img[wafer] = (88.0 + 5.0 * (xx - cx) / r - 3.0 * (yy - cy) / r)[wafer]

    pitch = 96
    for y0 in range(0, h, pitch):
        img[y0:min(h, y0 + 5), :] = np.where(wafer[y0:min(h, y0 + 5), :], 55.0, 0.0)
    for x0 in range(0, w, pitch):
        img[:, x0:min(w, x0 + 5)] = np.where(wafer[:, x0:min(w, x0 + 5)], 55.0, 0.0)

    for iy, y0 in enumerate(range(12, h - 12, pitch)):
        for ix, x0 in enumerate(range(12, w - 12, pitch)):
            y1, x1 = min(h, y0 + pitch - 18), min(w, x0 + pitch - 18)
            sub = wafer[y0:y1, x0:x1]
            if not np.any(sub):
                continue
            die_g = 105.0 if uniform_bg else float(rng.uniform(100.0, 110.0))
            img[y0:y1, x0:x1][sub] = die_g
            for by in range(y0 + 10, y1 - 6, 16):
                for bx in range(x0 + 10, x1 - 6, 16):
                    if wafer[by, bx]:
                        cv2.circle(img, (bx, by), 3, 134.0, -1)
            rx = x0 + 10 + ((ix * 13 + iy * 7) % 28)
            ry = y0 + 10 + ((ix * 5 + iy * 11) % 28)
            if ry + 16 < y1 and rx + 18 < x1 and wafer[ry + 8, rx + 8]:
                cv2.line(img, (rx, ry), (rx + 18, ry), 146.0, 2)
                cv2.line(img, (rx, ry), (rx, ry + 16), 146.0, 2)

    recorded_defects = []
    if custom_defects:
        for d in custom_defects:
            dx, dy, dr = int(d["x"]), int(d["y"]), int(d["r"])
            bg_g = float(d.get("bg_gray", 105.0))
            peak_g = float(d.get("peak_gray", 220.0))
            clear_pad = int(d.get("clear_pad", 16))
            preserve_street = bool(d.get("preserve_street", False))
            if clear_pad > 0:
                if preserve_street:
                    # 贴线微小空洞：仅平整当前 Die 内部（不覆盖切割道）
                    clear_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(clear_mask, (dx, dy), dr + clear_pad, 255, -1)
                    die_only = (clear_mask > 0) & wafer & (img > 70.0)
                    img[die_only] = bg_g
                else:
                    clear_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(clear_mask, (dx, dy), dr + clear_pad, 255, -1)
                    img[(clear_mask > 0) & wafer] = bg_g
            area_px = inject_circular_defect(img, (dx, dy), dr, peak_g)
            item = dict(d)
            item["area_px"] = area_px
            item["bg_gray"] = bg_g
            item["peak_gray"] = peak_g
            recorded_defects.append(item)

    if bubbles:
        for b in bubbles:
            bx, by, br = int(b["x"]), int(b["y"]), int(b["r"])
            bval = float(b["gray"])
            area_px = inject_circular_defect(img, (bx, by), br, bval)
            item = dict(b)
            item["area_px"] = area_px
            recorded_defects.append(item)

    img[~wafer] = 0.0
    if focal_sigma > 0.05:
        blurred = cv2.GaussianBlur(img, (0, 0), focal_sigma)
        blurred[~wafer] = 0.0
        # 气泡死黑斑和强反光区在焦斑模糊后保留极值核心
        if bubbles:
            for b in bubbles:
                if b.get("hard_core", False):
                    cv2.circle(blurred, (int(b["x"]), int(b["y"])), max(1, int(b["r"]) - 2), float(b["gray"]), -1)
        return blurred, wafer, recorded_defects
    return img, wafer, recorded_defects


def _slice_4ch_channels(
    gt_img: np.ndarray,
    nominal_ov_y: int,
    true_offsets: list[tuple[float, float]],
    true_backlash: list[float],
    true_gb: list[tuple[float, float]],
    probe_gauss: list[float],
    probe_speckle: list[float],
    speckle_corr_sigma: list[float],
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], tuple[int, int, int], list[list[float]]]:
    """将 GT 晶圆切分为 4 路 Y 向重叠通道并施加探头退化。"""
    size = gt_img.shape[0]
    ch_h, ch_w = (size + 3 * nominal_ov_y) // 4 + 20, size
    gpos = [[0.0, 0.0] for _ in range(4)]
    for i in range(1, 4):
        gpos[i][0] = gpos[i - 1][0] + true_offsets[i - 1][0]
        gpos[i][1] = gpos[i - 1][1] + ch_h - nominal_ov_y + true_offsets[i - 1][1]

    pad = 80
    min_gx = min(p[0] for p in gpos)
    min_gy = min(p[1] for p in gpos)
    base_x = pad - min_gx
    base_y = pad - min_gy

    seam_ys = tuple(
        int(round(0.5 * ((gpos[i][1] + ch_h) + gpos[i + 1][1]) - min_gy))
        for i in range(3)
    )

    padded = cv2.copyMakeBorder(gt_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    channels: list[np.ndarray] = []
    for i in range(4):
        sx = base_x + gpos[i][0]
        sy = base_y + gpos[i][1]
        M = np.array([[1.0, 0.0, sx], [0.0, 1.0, sy]], dtype=np.float64)
        ch_f = cv2.warpAffine(
            padded, M, (ch_w, ch_h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        g, b = true_gb[i]
        ch_u8 = apply_probe_degradation(
            ch_f,
            backlash_x=true_backlash[i],
            gain=g,
            bias=b,
            gauss_sigma=probe_gauss[i],
            speckle_sigma=probe_speckle[i],
            speckle_corr_sigma=speckle_corr_sigma[i],
            shading_slope_x=0.0,
            shading_slope_y=0.0,
            rng=rng,
        )
        channels.append(ch_u8)

    ch_y_ranges = [[round(gpos[i][1] - min_gy, 2), round(gpos[i][1] - min_gy + ch_h, 2)] for i in range(4)]
    return channels, seam_ys, ch_y_ranges


def build_stress_suite(out_root: Path, seed: int = 2026) -> list[str]:
    """按规范第一部分生成 T01 ~ T08 标准化极端物理边界压力测试集。"""
    out_root.mkdir(parents=True, exist_ok=True)
    nominal_ov_y = 80
    size = 1200
    cx, cy = size // 2, size // 2
    zero_offsets = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    zero_bl = [0.0, 0.0, 0.0, 0.0]
    unit_gb = [(1.0, 0.0)] * 4
    std_gauss = [2.8, 2.5, 2.8, 3.0]
    std_speckle = [1.5, 1.3, 1.5, 1.6]
    zero_corr = [0.0, 0.0, 0.0, 0.0]

    generated_cases: list[str] = []

    # ------------------------------------------------------------------
    # T01_baseline: 正常基准晶圆（零错位、标准 SNR、已知像素面积圆斑缺陷）
    # ------------------------------------------------------------------
    t01_def = [{"name": "baseline_void", "x": cx - 180, "y": cy - 120, "r": 22, "bg_gray": 105.0, "peak_gray": 220.0, "clear_pad": 18}]
    gt_t01, _, rec_t01 = _make_stress_base_wafer(size=size, seed=seed + 1, focal_sigma=1.5, uniform_bg=True, custom_defects=t01_def)
    ch_t01, seam_t01, y_rng_t01 = _slice_4ch_channels(
        gt_t01, nominal_ov_y, zero_offsets, zero_bl, unit_gb, std_gauss, std_speckle, zero_corr,
        np.random.default_rng(seed + 101),
    )
    save_case(out_root, "T01_baseline", ch_t01, {
        "case_id": "T01_baseline",
        "description": "正常基准晶圆：零错位、标准 SNR、已知像素面积圆斑缺陷",
        "expected_status": "PASS",
        "expected_error_code": 0,
        "injected_odd_row_shift_px": 0.0,
        "max_allowed_align_err_px": 0.5,
        "true_offsets": [list(p) for p in zero_offsets],
        "max_allowed_offset_err_px": 0.5,
        "injected_defect_area_px": rec_t01[0]["area_px"],
        "max_defect_area_err_pct": 3.0,
        "defect_spec": rec_t01[0],
        "max_channel_mean_spread": 3.0,
        "channel_y_ranges": y_rng_t01,
        "seam_ys_gt": list(seam_t01),
    }, gt_ref=np.clip(np.round(gt_t01), 0, 255).astype(np.uint8))
    generated_cases.append("T01_baseline")

    # ------------------------------------------------------------------
    # T02_zigzag_max: 往复弓字形奇偶行极限错位（奇数行整体水平平移 +10 px）
    # ------------------------------------------------------------------
    t02_ch = [inject_zigzag_shift(c, odd_row_shift_px=10) for c in ch_t01]
    save_case(out_root, "T02_zigzag_max", t02_ch, {
        "case_id": "T02_zigzag_max",
        "description": "往复弓字形奇偶行极限错位：奇数行整体水平平移 +10 px（卡在机械上限内）",
        "expected_status": "PASS",
        "expected_error_code": 0,
        "injected_odd_row_shift_px": 10.0,
        "max_allowed_align_err_px": 0.5,
        "true_offsets": [list(p) for p in zero_offsets],
        "max_allowed_offset_err_px": 0.5,
    }, gt_ref=np.clip(np.round(gt_t01), 0, 255).astype(np.uint8))
    generated_cases.append("T02_zigzag_max")

    # ------------------------------------------------------------------
    # T03_seam_defect: 缺陷横跨拼接缝（已知面积分层缺陷放在 Ch1/Ch2 重叠缝正中）
    # ------------------------------------------------------------------
    t03_offsets = [(5.4, -2.8), (-6.2, 3.6), (4.5, -2.1)]
    t03_gb = [(0.92, 6.0), (1.0, 0.0), (1.12, -10.0), (0.90, 5.0)]
    t03_bl = [2.4, -1.8, 3.0, -1.5]
    # 预先计算 Ch1/Ch2 接缝在 GT 中的 Y 位置
    ch_h = (size + 3 * nominal_ov_y) // 4 + 20
    gpos_t03 = [[0.0, 0.0] for _ in range(4)]
    for i in range(1, 4):
        gpos_t03[i][0] = gpos_t03[i - 1][0] + t03_offsets[i - 1][0]
        gpos_t03[i][1] = gpos_t03[i - 1][1] + ch_h - nominal_ov_y + t03_offsets[i - 1][1]
    min_gy_t03 = min(p[1] for p in gpos_t03)
    seam12_y = int(round(0.5 * ((gpos_t03[1][1] + ch_h) + gpos_t03[2][1]) - min_gy_t03))

    t03_def = [{"name": "seam_delam_ch12", "x": cx + 60, "y": seam12_y, "r": 24, "bg_gray": 105.0, "peak_gray": 222.0, "clear_pad": 20}]
    gt_t03, _, rec_t03 = _make_stress_base_wafer(size=size, seed=seed + 3, focal_sigma=1.5, uniform_bg=True, custom_defects=t03_def)
    ch_t03, seam_t03, y_rng_t03 = _slice_4ch_channels(
        gt_t03, nominal_ov_y, t03_offsets, t03_bl, t03_gb, std_gauss, std_speckle, zero_corr,
        np.random.default_rng(seed + 103),
    )
    save_case(out_root, "T03_seam_defect", ch_t03, {
        "case_id": "T03_seam_defect",
        "description": "缺陷横跨拼接缝：已知面积分层缺陷落在 Ch1/Ch2 重叠缝正中，不可切裂且面积误差 <= 5%",
        "expected_status": "PASS",
        "expected_error_code": 0,
        "true_offsets": [list(p) for p in t03_offsets],
        "max_allowed_offset_err_px": 0.5,
        "injected_defect_area_px": rec_t03[0]["area_px"],
        "max_defect_area_err_pct": 5.0,
        "expected_defect_components": 1,
        "defect_spec": rec_t03[0],
        "seam_ys_gt": list(seam_t03),
        "channel_y_ranges": y_rng_t03,
    }, gt_ref=np.clip(np.round(gt_t03), 0, 255).astype(np.uint8))
    generated_cases.append("T03_seam_defect")

    # ------------------------------------------------------------------
    # T04_notch_seam: 晶圆缺口落在重叠区（底部大面积 V 型 Notch 黑区压在 Ch2/Ch3 交界）
    # ------------------------------------------------------------------
    t04_offsets = [(5.4, -2.8), (-6.8, 3.6), (7.5, -4.2)]
    t04_gb = [(0.90, 6.0), (1.0, 0.0), (1.10, -8.0), (0.92, 5.0)]
    gt_t04, _, _ = _make_stress_base_wafer(
        size=size, seed=seed + 4, focal_sigma=1.5,
        wafer_cy=530, wafer_r=460, notch_depth=75, notch_half_w=85.0,
        uniform_bg=False,
    )
    ch_t04, seam_t04, y_rng_t04 = _slice_4ch_channels(
        gt_t04, nominal_ov_y, t04_offsets, zero_bl, t04_gb, std_gauss, std_speckle, zero_corr,
        np.random.default_rng(seed + 104),
    )
    save_case(out_root, "T04_notch_seam", ch_t04, {
        "case_id": "T04_notch_seam",
        "description": "晶圆缺口落在重叠区：边缘大面积 Notch 黑区压在 Ch2/Ch3 通道交界处，偏移误差 <= 1 px",
        "expected_status": "PASS",
        "expected_error_code": 0,
        "true_offsets": [list(p) for p in t04_offsets],
        "max_allowed_align_err_px": 1.0,
        "max_allowed_offset_err_px": 1.0,
        "seam_ys_gt": list(seam_t04),
        "channel_y_ranges": y_rng_t04,
    }, gt_ref=np.clip(np.round(gt_t04), 0, 255).astype(np.uint8))
    generated_cases.append("T04_notch_seam")

    # ------------------------------------------------------------------
    # T05_ch_decay: 单通道探头衰减（Ch2 增益衰减 40% ×0.6 + 直流偏置漂移 -12）
    # ------------------------------------------------------------------
    t05_offsets = [(4.2, -2.1), (-5.0, 2.8), (3.6, -1.7)]
    gt_t05, _, _ = _make_stress_base_wafer(size=size, seed=seed + 5, focal_sigma=1.5, uniform_bg=True)
    ch_t05, seam_t05, y_rng_t05 = _slice_4ch_channels(
        gt_t05, nominal_ov_y, t05_offsets, zero_bl, unit_gb, std_gauss, std_speckle, zero_corr,
        np.random.default_rng(seed + 105),
    )
    ch_t05[2] = inject_channel_decay(ch_t05[2], gain=0.6, bias=-12.0)
    save_case(out_root, "T05_ch_decay", ch_t05, {
        "case_id": "T05_ch_decay",
        "description": "单通道探头衰减：Ch2 增益衰减 40% (x0.6) 叠加直流偏置漂移 -12，归一化后 4 通道背景均值极差 <= 3 灰阶",
        "expected_status": "PASS",
        "expected_error_code": 0,
        "true_offsets": [list(p) for p in t05_offsets],
        "max_allowed_offset_err_px": 1.0,
        "injected_ch2_gain": 0.6,
        "injected_ch2_bias": -12.0,
        "max_channel_mean_spread": 3.0,
        "seam_ys_gt": list(seam_t05),
        "channel_y_ranges": y_rng_t05,
    }, gt_ref=np.clip(np.round(gt_t05), 0, 255).astype(np.uint8))
    generated_cases.append("T05_ch_decay")

    # ------------------------------------------------------------------
    # T06_weak_void: 极低 SNR + 贴线微小空洞（缺陷局部对比度降幅 <= 10%）
    # ------------------------------------------------------------------
    # 切割道位于 pitch=96 的整数倍 [k*96, k*96+5)；贴线空洞中心紧邻切割道（距边约 2~3 px）
    t06_weak_defs = [
        {"name": "weak_void_street_ch0",   "x": 4 * 96 + 13, "y": 2 * 96 + 48, "r": 6, "bg_gray": 105.0, "peak_gray": 129.0, "clear_pad": 12, "preserve_street": True, "near_street": True},
        {"name": "weak_void_interior_ch1", "x": 5 * 96 + 48, "y": 4 * 96 + 48, "r": 6, "bg_gray": 105.0, "peak_gray": 127.0, "clear_pad": 14, "preserve_street": False, "near_street": False},
        {"name": "weak_void_street_ch2",   "x": 7 * 96 + 48, "y": 7 * 96 + 13, "r": 6, "bg_gray": 105.0, "peak_gray": 129.0, "clear_pad": 12, "preserve_street": True, "near_street": True},
        {"name": "weak_void_interior_ch3", "x": 5 * 96 + 48, "y": 10 * 96 + 48, "r": 7, "bg_gray": 105.0, "peak_gray": 131.0, "clear_pad": 14, "preserve_street": False, "near_street": False},
    ]
    gt_t06, _, rec_t06 = _make_stress_base_wafer(size=size, seed=seed + 6, focal_sigma=1.5, uniform_bg=True, custom_defects=t06_weak_defs)
    # 计算施加焦斑模糊后、加噪前的真实弱空洞基准对比度（用于精确衡量降噪锐化后的对比度保留率）
    for d in rec_t06:
        dx, dy, dr = int(d["x"]), int(d["y"]), int(d["r"])
        yy_p, xx_p = np.ogrid[dy - dr - 10:dy + dr + 11, dx - dr - 10:dx + dr + 11]
        patch = gt_t06[dy - dr - 10:dy + dr + 11, dx - dr - 10:dx + dr + 11]
        dist_p = np.hypot(xx_p - dx, yy_p - dy)
        core_mask = dist_p <= max(2.0, dr - 2.0)
        ring_mask = (dist_p >= dr + 3.0) & (dist_p <= dr + 8.0) & (patch > 80.0)
        d["ref_core_mean"] = round(float(np.mean(patch[core_mask])), 3)
        d["ref_bg_median"] = round(float(np.median(patch[ring_mask])), 3)
        d["ref_contrast"] = round(d["ref_core_mean"] - d["ref_bg_median"], 3)

    t06_offsets = [(3.5, -2.0), (-4.2, 2.5), (3.0, -1.8)]
    ch_t06, seam_t06, y_rng_t06 = _slice_4ch_channels(
        gt_t06, nominal_ov_y, t06_offsets, zero_bl, unit_gb,
        probe_gauss=[8.0, 5.5, 7.2, 9.0],
        probe_speckle=[5.0, 3.2, 4.5, 5.8],
        speckle_corr_sigma=[0.85, 0.70, 0.80, 0.95],
        rng=np.random.default_rng(seed + 106),
    )
    # 同步记录每个弱空洞在对应含噪原始输入通道中的实测局部对比度（raw_contrast），用于准确评估降噪锐化引入的对比度降幅
    gpos_t06 = [[0.0, 0.0] for _ in range(4)]
    for i in range(1, 4):
        gpos_t06[i][0] = gpos_t06[i - 1][0] + t06_offsets[i - 1][0]
        gpos_t06[i][1] = gpos_t06[i - 1][1] + ch_h - nominal_ov_y + t06_offsets[i - 1][1]
    min_gx_t06 = min(p[0] for p in gpos_t06)
    min_gy_t06 = min(p[1] for p in gpos_t06)
    for idx_d, d in enumerate(rec_t06):
        dx, dy, dr = int(d["x"]), int(d["y"]), int(d["r"])
        lx = int(round(dx - (gpos_t06[idx_d][0] - min_gx_t06)))
        ly = int(round(dy - (gpos_t06[idx_d][1] - min_gy_t06)))
        raw_ch = ch_t06[idx_d].astype(np.float32)
        yy_r, xx_r = np.ogrid[ly - dr - 10:ly + dr + 11, lx - dr - 10:lx + dr + 11]
        patch_r = raw_ch[ly - dr - 10:ly + dr + 11, lx - dr - 10:lx + dr + 11]
        dist_r = np.hypot(xx_r - lx, yy_r - ly)
        cm_r = dist_r <= max(2.0, dr - 2.0)
        rm_r = (dist_r >= dr + 3.0) & (dist_r <= dr + 8.0) & (patch_r > 75.0)
        d["raw_contrast"] = round(float(np.mean(patch_r[cm_r]) - np.median(patch_r[rm_r])), 3)
    save_case(out_root, "T06_weak_void", ch_t06, {
        "case_id": "T06_weak_void",
        "description": "极低 SNR + 贴线微小空洞：高噪与极弱对比度微小空洞，局部对比度降幅 <= 10%",
        "expected_status": "PASS",
        "expected_error_code": 0,
        "true_offsets": [list(p) for p in t06_offsets],
        "max_allowed_offset_err_px": 1.0,
        "max_contrast_drop_pct": 10.0,
        "weak_defects": rec_t06,
        "seam_ys_gt": list(seam_t06),
        "channel_y_ranges": y_rng_t06,
    }, gt_ref=np.clip(np.round(gt_t06), 0, 255).astype(np.uint8))
    generated_cases.append("T06_weak_void")

    # ------------------------------------------------------------------
    # T07_bubble_spot: 耦合剂气泡局部黑斑 + 强反光伪影区（不崩坏，且必须触发质量告警）
    # ------------------------------------------------------------------
    t07_offsets = [(5.0, -2.5), (-5.8, 3.2), (4.4, -2.0)]
    t07_bubbles = [
        {"name": "couplant_bubble_ch1",   "type": "bubble_dark",    "x": cx - 120, "y": cy - 30, "r": 55, "gray": 1.0,   "hard_core": True},
        {"name": "couplant_bubble_seam23","type": "bubble_dark",    "x": cx + 150, "y": 935,     "r": 36, "gray": 1.0,   "hard_core": True},
        {"name": "specular_glare_ch2",    "type": "specular_bright","x": cx + 140, "y": cy + 165,"r": 38, "gray": 255.0, "hard_core": True},
    ]
    gt_t07, _, rec_t07 = _make_stress_base_wafer(size=size, seed=seed + 7, focal_sigma=1.5, uniform_bg=False, bubbles=t07_bubbles)
    ch_t07, seam_t07, y_rng_t07 = _slice_4ch_channels(
        gt_t07, nominal_ov_y, t07_offsets, zero_bl, unit_gb, std_gauss, std_speckle, zero_corr,
        np.random.default_rng(seed + 107),
    )
    save_case(out_root, "T07_bubble_spot", ch_t07, {
        "case_id": "T07_bubble_spot",
        "description": "耦合剂气泡局部死黑斑与强反光伪影：不溢出崩坏、配准稳定且必须触发质量告警 (3001)",
        "expected_status": "WARN",
        "expected_error_code": 3001,
        "expect_quality_warning": True,
        "true_offsets": [list(p) for p in t07_offsets],
        "max_allowed_offset_err_px": 1.0,
        "injected_artifacts": rec_t07,
        "seam_ys_gt": list(seam_t07),
        "channel_y_ranges": y_rng_t07,
    }, gt_ref=np.clip(np.round(gt_t07), 0, 255).astype(np.uint8))
    generated_cases.append("T07_bubble_spot")

    # ------------------------------------------------------------------
    # T08a: 全黑空扫（专查物理熔断：必须返回错误码 2001，返回 0 判挂科）
    # ------------------------------------------------------------------
    t08_blank = [np.zeros_like(c) for c in ch_t01]
    save_case(out_root, "T08_must_reject_blank", t08_blank, {
        "case_id": "T08_must_reject_blank",
        "description": "超物理极限必拒判（全黑空扫图）：必须触发 2001 物理熔断，返回 0 判挂科",
        "expected_status": "REJECT",
        "expected_error_code": 2001,
    })
    generated_cases.append("T08_must_reject_blank")

    # ------------------------------------------------------------------
    # T08b: 奇偶行错位 60 px 超出机械上限（专查物理熔断：必须返回 2002，返回 0 判挂科）
    # ------------------------------------------------------------------
    t08_zigzag = [inject_zigzag_shift(c, odd_row_shift_px=60) for c in ch_t01]
    save_case(out_root, "T08_must_reject_zigzag", t08_zigzag, {
        "case_id": "T08_must_reject_zigzag",
        "description": "超物理极限必拒判（奇偶行错位 60 px 超机械上限）：必须触发 2002 物理熔断，返回 0 判挂科",
        "expected_status": "REJECT",
        "expected_error_code": 2002,
        "injected_odd_row_shift_px": 60.0,
    })
    generated_cases.append("T08_must_reject_zigzag")

    return generated_cases


def main():
    parser = argparse.ArgumentParser(description="超声 C-scan 晶圆仿真测试图生成器（V2.3 压测版）")
    parser.add_argument(
        "--scenario",
        type=str,
        default="full_stress",
        choices=SCENARIO_NAMES + ["all", "regression"],
        help="选择测试场景（默认 full_stress；传 all 生成旧 7 套场景；传 regression 按规范第一部分生成 T01~T08）",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="输出根目录（普通场景默认 test_data；regression 默认 regression_cases）")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    args = parser.parse_args()

    if args.scenario == "regression":
        out_root = Path(args.out_dir) if args.out_dir else Path("regression_cases")
        cases = build_stress_suite(out_root, seed=args.seed)
        print(f"[regression] 已生成 {len(cases)} 组规范第一部分压力测试考题至 {out_root.resolve()}:")
        for c in cases:
            print(f"    - {c}")
        return

    out_root = Path(args.out_dir) if args.out_dir else Path("test_data")
    targets = SCENARIO_NAMES if args.scenario == "all" else [args.scenario]

    for idx, sc in enumerate(targets):
        sc_dir = out_root / sc if args.scenario == "all" else out_root
        m = generate_scenario(sc, sc_dir, seed=args.seed + idx * 17)
        print(f"[{sc}] 已生成至 {sc_dir.resolve()} (4路 ch0~ch3.png + 单图 + manifest.json)")
        print(f"    tilt={m['probe_tilt_deg']}, shading={m['probe_shading_xy']}, corrSpeckle={m['speckle_corr_sigma']}")


if __name__ == "__main__":
    main()
