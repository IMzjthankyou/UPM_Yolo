# -*- coding: utf-8 -*-
"""
waferYolo_gen_synth.py — Day 1 同源合成超声晶圆 C-scan 数据集生成器

特性：
1. 生成 48 张 1280x1280 uint8 单通道原始晶圆超声 C-scan 灰阶图（6.0 um/px）：
   - 三类真缺陷：0:void（空洞）、1:delam（分层）、2:white_bump（虚焊/白凸点）
   - 真缺陷呈亮白核心 + 细黑声学干涉线紧贴 50% 过渡带，标注多边形沿精确 50% 过渡带提取
   - >=20%（默认 25%，12/48）纯硬负样本（含铜框假分层、暗边衰减、空间相关散斑），配严格空 .txt
   - 正样本晶圆上也共存铜框假分层/暗边/散斑干扰，且保证真缺陷绝不与干扰区重叠
2. 逐张原始图通过 waferYolo_preprocess_bridge.py 走单图模式过只读 C++ v2.5 预处理，
   强制只取 wafer_detect_8bit.png，验证 Stage 1 零几何偏移（|shift| < 0.05 px）确保像素级标签 100% 对齐。
3. 支持 --exp <实验名> 写入独立实验区 out/<实验名>/ 并自动产出与 out/baseline/ 的对比摘要；
   写入 out/baseline/ 后自动生成 baseline_sha256.json 锁定基线指纹。
4. 同时产出 4 张 fixtures/ 标准单图样例与 fixtures/sample_4ch/ 四路拼接样例，供热插拔桥接实测。
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_DAY1_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY1_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    assert_baseline_not_frozen,
    compute_file_sha256,
    imwrite_png,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    write_baseline_sha256,
)
from waferYolo_bridge.waferYolo_preprocess_bridge import WaferPreprocessCLIBridge


def _bbox_intersects(a: list[float], b: list[float], margin: float = 0.0) -> bool:
    """判断两个 [x1, y1, x2, y2] 矩形框在附加 margin 缓冲后是否相交。"""
    return not (
        a[2] + margin <= b[0]
        or b[2] + margin <= a[0]
        or a[3] + margin <= b[1]
        or b[3] + margin <= a[1]
    )


def _extract_polygon_from_mask(mask_bin: np.ndarray, img_w: int, img_h: int, max_pts: int = 40) -> list[float]:
    """从精确 50% 过渡带二值掩膜提取 YOLO-Seg 归一化多边形坐标 [x1, y1, ...]，严格裁剪在 [0, 1]。"""
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 12.0:
        return []
    peri = cv2.arcLength(cnt, True)
    eps = max(0.6, 0.008 * peri)
    approx = cv2.approxPolyDP(cnt, eps, True)
    while len(approx) > max_pts and eps < 8.0:
        eps *= 1.25
        approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 4:
        approx = cv2.approxPolyDP(cnt, 0.4, True)
    if len(approx) < 3:
        return []

    coords: list[float] = []
    for pt in approx.reshape(-1, 2):
        xn = float(np.clip(pt[0] / float(img_w), 0.0, 1.0))
        yn = float(np.clip(pt[1] / float(img_h), 0.0, 1.0))
        coords.extend([round(xn, 6), round(yn, 6)])
    return coords


def _apply_bright_defect_with_dark_rim(
    canvas: np.ndarray,
    wafer_mask: np.ndarray,
    core_mask_u8: np.ndarray,
    peak_gray: float,
    focal_sigma: float,
    dark_rim_strength: float,
    rng: np.random.Generator,
    internal_texture_std: float = 2.5,
) -> tuple[np.ndarray, list[int]]:
    """
    将真缺陷以「亮白核心 + 细黑声学干涉线沿 50% 过渡带贴合」渲染到画布上，
    并返回精确的 50% 过渡带二值掩膜与像素级 bbox [x1, y1, x2, y2]。
    """
    h, w = canvas.shape
    ys, xs = np.nonzero(core_mask_u8)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.uint8), [0, 0, 0, 0]

    pad = int(math.ceil(focal_sigma * 4.5)) + 8
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)

    roi_core = (core_mask_u8[y0:y1, x0:x1] > 0).astype(np.float32)
    # 高斯焦斑模糊得到连续物理过渡带 alpha ∈ [0, 1]
    soft_alpha = cv2.GaussianBlur(roi_core, (0, 0), sigmaX=focal_sigma, sigmaY=focal_sigma)
    max_a = float(soft_alpha.max())
    if max_a > 1e-6:
        soft_alpha = np.clip(soft_alpha / max_a, 0.0, 1.0)

    # 精确 50% 过渡带掩膜（半高宽轮廓）
    half_mask = (soft_alpha >= 0.5).astype(np.uint8) * 255

    # 细黑声学干涉线：紧贴 50% 过渡带外侧约 1.5~2.2 px 窄环（声阻抗失配相位反转特征）
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(half_mask, k_rim, iterations=1)
    rim_ring = ((dilated > 0) & (half_mask == 0)).astype(np.float32)
    rim_soft = cv2.GaussianBlur(rim_ring, (0, 0), sigmaX=0.75, sigmaY=0.75)
    rim_max = float(rim_soft.max())
    if rim_max > 1e-6:
        rim_soft = rim_soft / rim_max

    roi_canvas = canvas[y0:y1, x0:x1].copy()
    roi_wafer = wafer_mask[y0:y1, x0:x1]

    # 先压低外侧细黑线（限制不低于 28，避免被误判为死黑耦合气泡）
    darkened = np.maximum(28.0, roi_canvas - dark_rim_strength * rim_soft)
    # 内部叠加轻微超声回波纹理
    tex = rng.normal(0.0, internal_texture_std, size=roi_canvas.shape).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=1.2)
    bright_target = np.clip(peak_gray + tex, 180.0, 240.0)

    blended = darkened * (1.0 - soft_alpha) + bright_target * soft_alpha
    roi_canvas[roi_wafer] = blended[roi_wafer]
    canvas[y0:y1, x0:x1] = roi_canvas

    full_half = np.zeros((h, w), dtype=np.uint8)
    full_half[y0:y1, x0:x1] = half_mask
    full_half[~wafer_mask] = 0

    hys, hxs = np.nonzero(full_half)
    if len(hxs) == 0:
        return full_half, [x0, y0, x1, y1]
    return full_half, [int(hxs.min()), int(hys.min()), int(hxs.max()), int(hys.max())]


def _build_wafer_base(
    size: int,
    rng: np.random.Generator,
    cfg_synth: dict[str, Any],
    is_hard_negative: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[tuple[int, int]], list[dict[str, Any]]]:
    """
    构建 1280x1280 原始晶圆底图（含 Die 网格、微凸点阵、RDL 走线、声学散斑、暗边、铜框假分层干扰）。
    返回：(raw_float_img, wafer_mask, die_rects, bump_centers, distractors)
    """
    h = w = size
    cy, cx = h // 2, w // 2
    r = int(round(size * float(cfg_synth.get("wafer_radius_ratio", 0.445))))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)

    # 圆形晶圆 + 底部 V 型 Notch（水槽外纯黑 0）
    notch = (yy > cy + r - 20) & (np.abs(xx - cx) < (yy - (cy + r - 20)) * 0.92)
    wafer_mask = (dist <= r) & (~notch)

    img = np.zeros((h, w), dtype=np.float32)
    # 轻微水距/超声入射角全局灰度梯度
    base_level = float(rng.uniform(86.0, 100.0))
    gx = float(rng.uniform(-9.0, 9.0))
    gy = float(rng.uniform(-8.0, 8.0))
    shading = base_level + gx * (xx - cx) / r + gy * (yy - cy) / r
    img[wafer_mask] = shading[wafer_mask]

    pitch = int(cfg_synth.get("die_pitch_px", 104))
    bump_pitch = int(cfg_synth.get("bump_pitch_px", 18))

    # 切割道（Die Street）
    for y0 in range(0, h, pitch):
        sl = wafer_mask[y0:min(h, y0 + 5), :]
        img[y0:min(h, y0 + 5), :][sl] = float(rng.uniform(50.0, 60.0))
    for x0 in range(0, w, pitch):
        sl = wafer_mask[:, x0:min(w, x0 + 5)]
        img[:, x0:min(w, x0 + 5)][sl] = float(rng.uniform(50.0, 60.0))

    die_rects: list[dict[str, Any]] = []
    bump_centers: list[tuple[int, int]] = []

    for iy, y0 in enumerate(range(10, h - 10, pitch)):
        for ix, x0 in enumerate(range(10, w - 10, pitch)):
            y1 = min(h - 2, y0 + pitch - 15)
            x1 = min(w - 2, x0 + pitch - 15)
            if y1 - y0 < 56 or x1 - x0 < 56:
                continue
            sub = wafer_mask[y0:y1, x0:x1]
            if float(np.mean(sub)) < 0.85:
                continue
            die_gray = float(rng.uniform(96.0, 112.0))
            img[y0:y1, x0:x1][sub] = die_gray

            # 微凸点阵列（规则格点，便于区分真实 white_bump 虚焊凸点）
            die_bumps: list[tuple[int, int]] = []
            for by in range(y0 + 16, y1 - 12, bump_pitch):
                for bx in range(x0 + 16, x1 - 12, bump_pitch):
                    if wafer_mask[by, bx] and math.hypot(bx - cx, by - cy) < r * 0.82:
                        cv2.circle(img, (bx, by), 4, float(rng.uniform(128.0, 140.0)), -1)
                        die_bumps.append((bx, by))
                        bump_centers.append((bx, by))

            # 每颗 Die 的浅灰 L 形 RDL 走线
            rx = x0 + 10 + ((ix * 11 + iy * 7) % 18)
            ry = y0 + 10 + ((ix * 5 + iy * 13) % 18)
            if ry + 18 < y1 and rx + 20 < x1 and wafer_mask[ry + 8, rx + 8]:
                cv2.line(img, (rx, ry), (rx + 18, ry), 144.0, 2)
                cv2.line(img, (rx, ry), (rx, ry + 16), 144.0, 2)

            die_rects.append({
                "ix": ix, "iy": iy,
                "bbox": [x0, y0, x1, y1],
                "bumps": die_bumps,
                "cx": (x0 + x1) // 2,
                "cy": (y0 + y1) // 2,
                "dist_center": math.hypot((x0 + x1) * 0.5 - cx, (y0 + y1) * 0.5 - cy),
            })

    distractors: list[dict[str, Any]] = []

    # 1. 硬负干扰：暗边（晶圆外环倒角声学衰减带，灰度压至 28~54，避免 <=5 触发气泡告警）
    if is_hard_negative or rng.random() < 0.65:
        bevel_inner = r * float(rng.uniform(0.87, 0.91))
        bevel_mask = wafer_mask & (dist >= bevel_inner)
        atten = np.clip((dist - bevel_inner) / max(1.0, (r - bevel_inner)), 0.0, 1.0)
        dark_band = img * (1.0 - 0.62 * atten)
        img[bevel_mask] = np.maximum(24.0, dark_band[bevel_mask])
        # 记录上下左右四个暗边扇区框用于验收检查（真缺陷禁止落入暗边）
        bevel_w = int(r - bevel_inner) + 6
        distractors.extend([
            {"type": "dark_edge", "bbox": [cx - 120, cy - r, cx + 120, cy - r + bevel_w]},
            {"type": "dark_edge", "bbox": [cx - 120, cy + r - bevel_w, cx + 120, cy + r]},
            {"type": "dark_edge", "bbox": [cx - r, cy - 120, cx - r + bevel_w, cy + 120]},
            {"type": "dark_edge", "bbox": [cx + r - bevel_w, cy - 120, cx + r, cy + 120]},
        ])

    # 2. 硬负干扰：铜框假分层（几何规整的高反射铜框/导引框，无真缺陷声学细黑线！）
    inner_dies = [d for d in die_rects if d["dist_center"] < r * 0.80]
    rng.shuffle(inner_dies)
    n_copper = int(rng.integers(4, 7)) if is_hard_negative else int(rng.integers(1, 3))
    for d in inner_dies[:n_copper]:
        x0, y0, x1, y1 = d["bbox"]
        # 画清晰规整的亮灰铜框（矩形边框 + 角落铜焊盘，灰度 168~192，无声学干涉细黑线）
        frame_gray = float(rng.uniform(166.0, 190.0))
        thick = int(rng.integers(5, 8))
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), frame_gray, thickness=thick)
        # 铜框角落加规整实心直角块（模拟真实引线框架/铜环强反射假分层）
        pad_sz = int(rng.integers(14, 22))
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x0 + 3 + pad_sz, y0 + 3 + pad_sz), frame_gray + 6.0, -1)
        cv2.rectangle(img, (x1 - 3 - pad_sz, y1 - 3 - pad_sz), (x1 - 3, y1 - 3), frame_gray + 6.0, -1)
        distractors.append({
            "type": "copper_frame_false_delam",
            "bbox": [x0, y0, x1, y1],
        })

    # 3. 声学空间相关散斑噪声（全晶圆均匀覆盖，硬负样本适当加强散斑挑战）
    sp_min = float(cfg_synth.get("speckle_sigma_min", 2.2))
    sp_max = float(cfg_synth.get("speckle_sigma_max", 4.8))
    speckle_sigma = float(rng.uniform(sp_min * 1.15, sp_max * 1.25)) if is_hard_negative else float(rng.uniform(sp_min, sp_max))
    raw_noise = rng.normal(0.0, speckle_sigma * 2.1, size=(h, w)).astype(np.float32)
    corr_speckle = cv2.GaussianBlur(raw_noise, (0, 0), sigmaX=1.35)
    fine_noise = rng.normal(0.0, speckle_sigma * 0.45, size=(h, w)).astype(np.float32)
    img[wafer_mask] = np.clip(img[wafer_mask] + corr_speckle[wafer_mask] + fine_noise[wafer_mask], 14.0, 232.0)

    # 轻度焦斑 PSF 统一成像质感（外侧水槽严格归零）
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.85)
    img[~wafer_mask] = 0.0

    return img, wafer_mask, die_rects, bump_centers, distractors


def _make_void_mask(h: int, w: int, cx: int, cy: int, rng: np.random.Generator) -> np.ndarray:
    """生成圆润/微椭圆空洞掩膜（直径约 30~56 px，与单微凸点及大片不规则分层清晰可分）。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    rx = float(rng.uniform(15.0, 27.0))
    ry = rx * float(rng.uniform(0.80, 1.22))
    ang = float(rng.uniform(0.0, math.pi))
    a2 = float(rng.uniform(-0.08, 0.08))
    a3 = float(rng.uniform(-0.06, 0.06))
    p2 = float(rng.uniform(0.0, 2 * math.pi))
    p3 = float(rng.uniform(0.0, 2 * math.pi))

    pts = []
    for k in range(48):
        th = 2.0 * math.pi * k / 48.0
        scale = 1.0 + a2 * math.cos(2 * th + p2) + a3 * math.cos(3 * th + p3)
        lx = rx * scale * math.cos(th)
        ly = ry * scale * math.sin(th)
        px = cx + lx * math.cos(ang) - ly * math.sin(ang)
        py = cy + lx * math.sin(ang) + ly * math.cos(ang)
        pts.append([int(round(px)), int(round(py))])
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    return mask


def _make_delam_mask(h: int, w: int, cx: int, cy: int, rng: np.random.Generator) -> np.ndarray:
    """生成大片不规则/多叶瓣/新月形分层掩膜（跨度约 62~132 px）。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    n_lobes = int(rng.integers(3, 6))
    base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    # 沿主剥离轴叠加多个不规则叶瓣，形成典型超声分层形态
    for i in range(n_lobes):
        t = (i - (n_lobes - 1) / 2.0) / max(1.0, (n_lobes - 1) / 2.0)
        offset_main = t * float(rng.uniform(22.0, 42.0))
        offset_perp = float(rng.uniform(-18.0, 18.0))
        lx = int(round(cx + offset_main * math.cos(base_ang) - offset_perp * math.sin(base_ang)))
        ly = int(round(cy + offset_main * math.sin(base_ang) + offset_perp * math.cos(base_ang)))
        ax1 = int(rng.integers(18, 34))
        ax2 = int(rng.integers(12, 24))
        lobe_deg = float(np.degrees(base_ang) + rng.uniform(-40.0, 40.0))
        cv2.ellipse(mask, (lx, ly), (ax1, ax2), lobe_deg, 0, 360, 255, -1)
    # 轻微闭运算消除内部小孔，保证单连通轮廓
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _make_white_bump_mask(h: int, w: int, bx: int, by: int, rng: np.random.Generator) -> np.ndarray:
    """生成位于规则微凸点格点上的虚焊/白凸点掩膜（紧凑高亮圆点 r=8.0~9.8 px）。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    r_b = int(round(float(rng.uniform(8.0, 9.8))))
    cv2.circle(mask, (bx, by), r_b, 255, -1)
    return mask


def generate_single_raw_wafer(
    size: int,
    seed: int,
    cfg_synth: dict[str, Any],
    is_hard_negative: bool,
    force_classes: list[int] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    生成单张 1280x1280 原始灰阶图、标注列表与干扰区清单。
    """
    rng = np.random.default_rng(seed)
    canvas, wafer_mask, die_rects, bump_centers, distractors = _build_wafer_base(
        size=size, rng=rng, cfg_synth=cfg_synth, is_hard_negative=is_hard_negative
    )
    annotations: list[dict[str, Any]] = []
    if is_hard_negative:
        raw_u8 = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
        return raw_u8, annotations, distractors

    h = w = size
    cx_w, cy_w = w // 2, h // 2
    r_w = int(round(size * float(cfg_synth.get("wafer_radius_ratio", 0.445))))
    safe_r = r_w * 0.80  # 严格远离外环暗边区（暗边从 0.87*r 开始）

    focal_sigma = float(cfg_synth.get("focal_spot_sigma_px", 1.55))
    dark_rim = float(cfg_synth.get("dark_rim_strength", 24.0))

    forbidden_bboxes = [d["bbox"] for d in distractors]
    placed_bboxes: list[list[float]] = []

    if force_classes is not None:
        plan_classes = list(force_classes)
    else:
        # 每张正样本保证至少包含全部 3 类各 2 个，总计 6~9 个缺陷
        n_void = int(rng.integers(2, 4))
        n_delam = int(rng.integers(2, 4))
        n_wb = int(rng.integers(2, 4))
        plan_classes = [1] * n_delam + [0] * n_void + [2] * n_wb  # 先放大分层，再放空洞与白凸点

    # 为 void 选择远离铜框的安全候选 Die（并在局部铺平微凸点，突出孤立空洞物理特征）
    safe_dies = [
        d for d in die_rects
        if d["dist_center"] < safe_r - 40
        and not any(_bbox_intersects(d["bbox"], fb, margin=12) for fb in forbidden_bboxes)
    ]

    for cls_id in plan_classes:
        placed = False
        for _attempt in range(90):
            if cls_id == 1:
                # delam: 大片不规则分层
                ang = float(rng.uniform(0, 2 * math.pi))
                rad = float(rng.uniform(35.0, safe_r - 78.0))
                px = int(round(cx_w + rad * math.cos(ang)))
                py = int(round(cy_w + rad * math.sin(ang)))
                cand_mask = _make_delam_mask(h, w, px, py, rng)
                peak = float(rng.uniform(210.0, 236.0))
                tex_std = 4.5
            elif cls_id == 0:
                # void: 孤立圆润空洞
                ang = float(rng.uniform(0, 2 * math.pi))
                rad = float(rng.uniform(25.0, safe_r - 36.0))
                px = int(round(cx_w + rad * math.cos(ang)))
                py = int(round(cy_w + rad * math.sin(ang)))
                cand_mask = _make_void_mask(h, w, px, py, rng)
                peak = float(rng.uniform(202.0, 234.0))
                tex_std = 2.5
            else:
                # white_bump: 严格落在安全 Die 的规则微凸点格点上
                if not safe_dies:
                    break
                d_choice = safe_dies[int(rng.integers(0, len(safe_dies)))]
                if not d_choice["bumps"]:
                    continue
                bx, by = d_choice["bumps"][int(rng.integers(0, len(d_choice["bumps"])))]
                cand_mask = _make_white_bump_mask(h, w, bx, by, rng)
                peak = float(rng.uniform(218.0, 239.0))
                tex_std = 1.5

            ys, xs = np.nonzero(cand_mask)
            if len(xs) < 40:
                continue
            cand_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

            # 严禁超出安全半径、严禁碰铜框假分层或暗边、严禁与其他缺陷重叠
            corners = [
                (cand_bbox[0], cand_bbox[1]),
                (cand_bbox[2], cand_bbox[1]),
                (cand_bbox[0], cand_bbox[3]),
                (cand_bbox[2], cand_bbox[3]),
            ]
            if any(math.hypot(cx0 - cx_w, cy0 - cy_w) > safe_r for cx0, cy0 in corners):
                continue
            if any(_bbox_intersects(cand_bbox, fb, margin=14) for fb in forbidden_bboxes):
                continue
            if any(_bbox_intersects(cand_bbox, pb, margin=18) for pb in placed_bboxes):
                continue

            # 若为空洞，先把邻近微小背景微凸点局部柔化，模拟硅片/底部填充层中的孤立空洞
            if cls_id == 0:
                bx0 = max(0, cand_bbox[0] - 10)
                by0 = max(0, cand_bbox[1] - 10)
                bx1 = min(w, cand_bbox[2] + 11)
                by1 = min(h, cand_bbox[3] + 11)
                bg_loc = float(np.median(canvas[by0:by1, bx0:bx1]))
                bg_loc = float(np.clip(bg_loc, 88.0, 114.0))
                k_clr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
                clr_m = cv2.dilate(cand_mask, k_clr) > 0
                canvas[clr_m] = 0.72 * bg_loc + 0.28 * canvas[clr_m]

            half_mask, final_bbox = _apply_bright_defect_with_dark_rim(
                canvas=canvas,
                wafer_mask=wafer_mask,
                core_mask_u8=cand_mask,
                peak_gray=peak,
                focal_sigma=focal_sigma,
                dark_rim_strength=dark_rim,
                rng=rng,
                internal_texture_std=tex_std,
            )
            poly = _extract_polygon_from_mask(half_mask, w, h)
            if len(poly) < 6:
                continue

            # 二次防御校验：最终 50% 过渡带 bbox 绝不与干扰区相交
            if any(_bbox_intersects(final_bbox, fb, margin=4) for fb in forbidden_bboxes):
                continue

            placed_bboxes.append(final_bbox)
            annotations.append({
                "class_id": cls_id,
                "class_name": CLASS_NAMES[cls_id],
                "bbox_px": final_bbox,
                "area_px": int(np.count_nonzero(half_mask)),
                "polygon_norm": poly,
            })
            placed = True
            break

        if not placed:
            # 极罕见空间拥挤时跳过该次注入，不强塞重叠框
            continue

    canvas[~wafer_mask] = 0.0
    raw_u8 = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    return raw_u8, annotations, distractors


def _write_yolo_seg_label(label_path: Path, annotations: list[dict[str, Any]]) -> None:
    """写出标准 YOLO-Seg .txt 标签（硬负样本严格写 0 字节空文件）。"""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for ann in annotations:
        poly_str = " ".join(f"{v:.6f}" for v in ann["polygon_norm"])
        lines.append(f"{ann['class_id']} {poly_str}")
    text = ("\n".join(lines) + "\n") if lines else ""
    label_path.write_text(text, encoding="utf-8", newline="\n")


def _generate_fixtures(fixtures_dir: Path, cfg: dict[str, Any]) -> None:
    """生成 4 张标准单图 fixtures（3 类缺陷 + 1 张硬负）及 1 套 4 路拼接 fixtures/sample_4ch/。"""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    size = int(cfg["image_size"])
    synth_cfg = cfg["synth"]
    specs = [
        ("fixture_01_void.png", 9101, False, [0, 0, 0, 0]),
        ("fixture_02_delam.png", 9102, False, [1, 1, 1]),
        ("fixture_03_white_bump.png", 9103, False, [2, 2, 2, 2]),
        ("fixture_04_hard_neg.png", 9104, True, None),
    ]
    fixture_index = []
    first_raw = None
    for fname, fseed, is_hn, fclasses in specs:
        raw_u8, anns, dists = generate_single_raw_wafer(
            size=size, seed=fseed, cfg_synth=synth_cfg, is_hard_negative=is_hn, force_classes=fclasses
        )
        fpath = fixtures_dir / fname
        imwrite_png(fpath, raw_u8)
        if first_raw is None:
            first_raw = raw_u8
        fixture_index.append({
            "file": fname,
            "is_hard_negative": is_hn,
            "num_defects": len(anns),
            "num_distractors": len(dists),
        })

    # 生成 4 路拼接标准夹具（80 px 标称重叠，匹配 v2.5 默认 nominalOverlapY=80）
    ch4_dir = fixtures_dir / "sample_4ch"
    ch4_dir.mkdir(parents=True, exist_ok=True)
    ov = 80
    ch_h = (size + 3 * ov) // 4  # 380 px
    for i in range(4):
        y0 = i * (ch_h - ov)
        y1 = min(size, y0 + ch_h)
        ch = first_raw[y0:y1, :].copy()
        if ch.shape[0] < ch_h:
            ch = np.pad(ch, ((0, ch_h - ch.shape[0]), (0, 0)), mode="constant", constant_values=0)
        imwrite_png(ch4_dir / f"ch{i}.png", ch)

    save_json(fixtures_dir / "fixtures_index.json", {"fixtures": fixture_index, "four_channel_dir": "sample_4ch"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 1: 生成经 C++ v2.5 同源预处理的晶圆合成数据集")
    parser.add_argument(
        "--config",
        default=str(_DAY1_DIR / "waferYolo_day1_config.yaml"),
        help="Day 1 配置文件路径",
    )
    parser.add_argument("--exp", default=None, help="实验轨名称（不传则写 out/baseline；传值写 out/<exp> 并对比基线）")
    parser.add_argument("--yaml-override", default=None, help="可选热替换 C++ 预处理 YAML 路径")
    parser.add_argument("--exe-override", default=None, help="可选热替换 C++ 预处理 CLI exe 路径")
    parser.add_argument("--num-images", type=int, default=None, help="可选覆写生成张数（常用于实验轨快速验证）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY1_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    exe_path = resolve_project_path(args.exe_override or cfg["preprocess"]["exe_path"])
    yaml_path = resolve_project_path(args.yaml_override or cfg["preprocess"]["yaml_path"])
    opencv_bin = cfg["preprocess"].get("opencv_bin_dir")

    bridge = WaferPreprocessCLIBridge(
        exe_path=exe_path,
        yaml_path=yaml_path,
        opencv_bin_dir=opencv_bin,
    )

    num_images = int(args.num_images if args.num_images is not None else cfg["num_images"])
    image_size = int(cfg["image_size"])
    pixel_size_um = float(cfg["pixel_size_um"])
    hn_ratio = float(cfg["hard_negative_ratio"])
    base_seed = int(cfg["seed"])
    synth_cfg = cfg["synth"]

    # 均匀交错分配硬负样本索引（确保后续 8:2 按晶圆切分后 train 与 val 均含硬负样本）
    n_hard_neg = max(1, int(round(num_images * hn_ratio)))
    step = max(1, num_images // n_hard_neg)
    hard_neg_indices: set[int] = set()
    idx = step - 1
    while len(hard_neg_indices) < n_hard_neg and idx < num_images:
        hard_neg_indices.add(idx)
        idx += step
    while len(hard_neg_indices) < n_hard_neg:
        for k in range(num_images - 1, -1, -1):
            if k not in hard_neg_indices:
                hard_neg_indices.add(k)
                break

    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 首次或基线生成时同步产出 4 张 fixtures + 4 路 sample_4ch 夹具
    fixtures_dir = _DAY1_DIR / "fixtures"
    if not (fixtures_dir / "fixtures_index.json").is_file() or track == "baseline":
        _generate_fixtures(fixtures_dir, cfg)

    records: list[dict[str, Any]] = []
    class_counts = {0: 0, 1: 0, 2: 0}
    total_cpp_ms = 0.0

    with tempfile.TemporaryDirectory(prefix="waferYolo_day1_raw_") as raw_tmp_str:
        raw_tmp = Path(raw_tmp_str)
        for i in range(num_images):
            wafer_id = f"wafer_{i:03d}"
            is_hn = i in hard_neg_indices
            raw_u8, annotations, distractors = generate_single_raw_wafer(
                size=image_size,
                seed=base_seed + i * 37,
                cfg_synth=synth_cfg,
                is_hard_negative=is_hn,
            )

            raw_path = raw_tmp / f"{wafer_id}_raw.png"
            imwrite_png(raw_path, raw_u8)

            out_img_path = images_dir / f"{wafer_id}.png"
            out_lbl_path = labels_dir / f"{wafer_id}.txt"

            # 强制逐张经桥接走单图模式过 C++ v2.5 同源预处理，绝不绕过！
            bres = bridge.run_single(image_path=raw_path, out_image_path=out_img_path)
            shift_x = float(bres.stage1_shifts[0]) if bres.stage1_shifts else 0.0
            if abs(shift_x) >= 0.05:
                raise RuntimeError(
                    f"[几何对齐熔断] {wafer_id} 经过 C++ Stage 1 产生非零偏移 shift={shift_x:.4f} px，破坏像素级标签对齐！"
                )
            if bres.output_shape != [image_size, image_size]:
                raise RuntimeError(
                    f"[尺寸熔断] {wafer_id} C++ 输出尺寸 {bres.output_shape} != [{image_size}, {image_size}]"
                )

            _write_yolo_seg_label(out_lbl_path, annotations)

            per_cls = {0: 0, 1: 0, 2: 0}
            for ann in annotations:
                c = int(ann["class_id"])
                per_cls[c] += 1
                class_counts[c] += 1

            total_cpp_ms += bres.elapsed_ms
            records.append({
                "wafer_id": wafer_id,
                "image_relpath": f"images/{wafer_id}.png",
                "label_relpath": f"labels/{wafer_id}.txt",
                "width": image_size,
                "height": image_size,
                "is_hard_negative": is_hn,
                "hard_negative_types": sorted({d["type"] for d in distractors}),
                "distractors": distractors,
                "num_defects": len(annotations),
                "defects_by_class": {str(k): v for k, v in per_cls.items()},
                "cpp_preprocess": {
                    "used_cpp_bridge": True,
                    "source_output_file": "wafer_detect_8bit.png",
                    "status_code": bres.status_code,
                    "status_name": bres.status_name,
                    "stage1_shift_px": round(shift_x, 6),
                    "elapsed_ms": round(bres.elapsed_ms, 3),
                },
                "image_sha256": compute_file_sha256(out_img_path),
            })

            if (i + 1) % 12 == 0 or i == num_images - 1:
                print(
                    f"[Day 1 | {track}] 已完成 {i + 1}/{num_images} 张 C++ 同源预处理 "
                    f"(累计耗时 {total_cpp_ms:.0f} ms, 当前={wafer_id}, hn={is_hn}, defects={len(annotations)})"
                )

    manifest = {
        "schema": "waferYolo_day1_manifest_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "pixel_size_um": pixel_size_um,
        "image_size": image_size,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "preprocess_exe_path": str(bridge.exe_path),
        "preprocess_yaml_path": str(bridge.yaml_path),
        "preprocess_yaml_sha256": bridge.preprocess_yaml_sha256,
        "summary": {
            "total_images": num_images,
            "positive_images": num_images - len(hard_neg_indices),
            "hard_negative_images": len(hard_neg_indices),
            "hard_negative_ratio": round(len(hard_neg_indices) / float(num_images), 4),
            "class_instance_counts": {CLASS_NAMES[k]: v for k, v in class_counts.items()},
            "class_instance_counts_by_id": {str(k): v for k, v in class_counts.items()},
            "total_defects": sum(class_counts.values()),
            "avg_cpp_elapsed_ms": round(total_cpp_ms / max(1, num_images), 2),
        },
        "images": records,
    }
    manifest_path = out_dir / "manifest.json"
    save_json(manifest_path, manifest)

    # 双轨对比：若是实验轨且基线已存在，则自动输出与 baseline 的差异报告
    baseline_manifest_path = _DAY1_DIR / "out" / "baseline" / "manifest.json"
    if track != "baseline" and baseline_manifest_path.is_file():
        base_m = load_json(baseline_manifest_path)
        diff = {
            "exp_track": track,
            "baseline_yaml_sha256": base_m.get("preprocess_yaml_sha256"),
            "exp_yaml_sha256": manifest["preprocess_yaml_sha256"],
            "yaml_changed": base_m.get("preprocess_yaml_sha256") != manifest["preprocess_yaml_sha256"],
            "baseline_summary": base_m.get("summary"),
            "exp_summary": manifest["summary"],
        }
        save_json(out_dir / "exp_vs_baseline.json", diff)
        print(f"[Day 1 | {track}] 已写出实验对比报告: {out_dir / 'exp_vs_baseline.json'}")

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 1 | baseline] 已冻结基线指纹: {sha_file}")

    print(
        f"[Day 1 | {track}] 完成！共 {num_images} 张（硬负 {len(hard_neg_indices)} 张 = "
        f"{manifest['summary']['hard_negative_ratio']*100:.1f}%），缺陷分布={manifest['summary']['class_instance_counts']}，"
        f"YAML SHA-256={bridge.preprocess_yaml_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
