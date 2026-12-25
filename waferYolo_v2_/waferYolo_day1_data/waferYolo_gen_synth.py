# -*- coding: utf-8 -*-
"""
waferYolo_gen_synth.py — Day 1 v2（4 路拼接物理退化高难考卷 + 热插拔真实 4 路良品混合注入引擎）

相比原版 v1 的三大核心重构：
1. 全面走通 C++ v2.5 真实 4 路拼接全链路（Stage 1 锯齿 + Stage 2 亚像素配准 + Stage 3 Huber-Deming
   增益/斜坡均衡 + Stage 3.5 异质散斑 SNR 均衡 + Stage 4 硬缝拼接 + Stage 5 保边锐化），
   并依据 diag.json 的 global_poses 将缺陷多边形亚像素精准映射到最终拼接画布坐标。
2. 彻底切断“捷径学习（Shortcut Learning）”：
   - 移除真缺陷统一的固定细黑环（真缺陷仅 50% 随机出现弱暗环，且 50% 铜框/铜点干扰也带暗边）；
   - 引入约 38% 弱对比度微缺陷（仅比局部背景亮 +24 ~ +45 gray，不抹平周围微凸点）；
   - 每片正样本强制包含至少 1 个跨 4 路拼缝（y≈340/640/940）缺陷，并引入高相似良性铜焊盘/导通孔硬负干扰。
3. 正式开放热插拔 `hybrid_4ch_dir` 接口：
   拿到 20~50 片真实机台 4 路良品图（<root>/<wafer_id>/ch0..ch3.png）后，无需改代码，
   自动在真实良品 4 路底图上跨重叠通道一致注入物理校准缺陷并走 C++ 4 路拼接输出同源数据集。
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
    imread_gray_u8,
    imwrite_png,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    write_baseline_sha256,
)
from waferYolo_bridge.waferYolo_preprocess_bridge import WaferPreprocessCLIBridge
from waferYolo_bridge.waferYolo_schema import assert_contract


def _bbox_intersects(a: list[float], b: list[float], margin: float = 0.0) -> bool:
    return not (
        a[2] + margin <= b[0]
        or b[2] + margin <= a[0]
        or a[3] + margin <= b[1]
        or b[3] + margin <= a[1]
    )


def _extract_polygon_px_from_mask(mask_bin: np.ndarray, max_pts: int = 40) -> np.ndarray | None:
    """从精确 50% 过渡带二值掩膜提取像素坐标多边形 (N, 2) float32。"""
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 14.0:
        return None
    peri = cv2.arcLength(cnt, True)
    eps = max(0.55, 0.008 * peri)
    approx = cv2.approxPolyDP(cnt, eps, True)
    while len(approx) > max_pts and eps < 8.0:
        eps *= 1.25
        approx = cv2.approxPolyDP(cnt, eps, True)
    if len(approx) < 4:
        approx = cv2.approxPolyDP(cnt, 0.35, True)
    if len(approx) < 3:
        return None
    return approx.reshape(-1, 2).astype(np.float32)


def _poly_px_to_norm_list(pts_px: np.ndarray, img_w: int, img_h: int) -> list[float]:
    coords: list[float] = []
    for x, y in pts_px:
        xn = float(np.clip(x / float(img_w), 0.0, 1.0))
        yn = float(np.clip(y / float(img_h), 0.0, 1.0))
        coords.extend([round(xn, 6), round(yn, 6)])
    return coords


def _apply_defect_physical(
    canvas: np.ndarray,
    wafer_mask: np.ndarray,
    core_mask_u8: np.ndarray,
    delta_gray: float,
    focal_sigma: float,
    dark_rim_strength: float,
    rng: np.random.Generator,
    internal_texture_std: float = 3.0,
) -> tuple[np.ndarray, list[int], float]:
    """
    在局部真实基底灰度上叠加增量 delta_gray（兼容弱对比度 +24~+45 与强对比度 +60~+125），
    并可选叠加随机强弱细暗环（不再强制统一画黑环，杜绝捷径学习）。
    返回：(half_mask_u8, bbox_px, actual_peak_gray)
    """
    h, w = canvas.shape
    ys, xs = np.nonzero(core_mask_u8)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.uint8), [0, 0, 0, 0], 0.0

    pad = int(math.ceil(focal_sigma * 4.5)) + 8
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)

    roi_core = (core_mask_u8[y0:y1, x0:x1] > 0).astype(np.float32)
    soft_alpha = cv2.GaussianBlur(roi_core, (0, 0), sigmaX=focal_sigma, sigmaY=focal_sigma)
    max_a = float(soft_alpha.max())
    if max_a > 1e-6:
        soft_alpha = np.clip(soft_alpha / max_a, 0.0, 1.0)

    half_mask = (soft_alpha >= 0.5).astype(np.uint8) * 255

    roi_canvas = canvas[y0:y1, x0:x1].copy()
    roi_wafer = wafer_mask[y0:y1, x0:x1]
    valid_bg = roi_canvas[roi_wafer & (roi_canvas > 35.0)]
    bg_local = float(np.median(valid_bg)) if len(valid_bg) > 0 else 102.0
    peak_gray = float(np.clip(bg_local + delta_gray, 118.0, 238.0))

    if dark_rim_strength > 0.5:
        k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(half_mask, k_rim, iterations=1)
        rim_ring = ((dilated > 0) & (half_mask == 0)).astype(np.float32)
        rim_soft = cv2.GaussianBlur(rim_ring, (0, 0), sigmaX=0.85, sigmaY=0.85)
        rm = float(rim_soft.max())
        if rm > 1e-6:
            rim_soft /= rm
        darkened = np.maximum(26.0, roi_canvas - dark_rim_strength * rim_soft)
    else:
        darkened = roi_canvas

    tex = rng.normal(0.0, internal_texture_std, size=roi_canvas.shape).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=1.3)
    bright_target = np.clip(peak_gray + tex, 110.0, 240.0)

    blended = darkened * (1.0 - soft_alpha) + bright_target * soft_alpha
    roi_canvas[roi_wafer] = blended[roi_wafer]
    canvas[y0:y1, x0:x1] = roi_canvas

    full_half = np.zeros((h, w), dtype=np.uint8)
    full_half[y0:y1, x0:x1] = half_mask
    full_half[~wafer_mask] = 0

    hys, hxs = np.nonzero(full_half)
    if len(hxs) == 0:
        return full_half, [x0, y0, x1, y1], peak_gray
    return full_half, [int(hxs.min()), int(hys.min()), int(hxs.max()), int(hys.max())], peak_gray


def _build_realistic_wafer_base(
    size: int,
    rng: np.random.Generator,
    cfg_synth: dict[str, Any],
    is_hard_negative: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """构建更贴近真实产线的 1280x1280 晶圆底图（含高相似度铜框假分层、良性亮铜点、暗边）。"""
    h = w = size
    cy, cx = h // 2, w // 2
    r = int(round(size * float(cfg_synth.get("wafer_radius_ratio", 0.445))))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)

    notch = (yy > cy + r - 20) & (np.abs(xx - cx) < (yy - (cy + r - 20)) * 0.92)
    wafer_mask = (dist <= r) & (~notch)

    img = np.zeros((h, w), dtype=np.float32)
    base_level = float(rng.uniform(84.0, 104.0))
    gx = float(rng.uniform(-11.0, 11.0))
    gy = float(rng.uniform(-10.0, 10.0))
    radial_drop = float(rng.uniform(-6.0, 4.0)) * (dist / max(1.0, float(r))) ** 2
    shading = base_level + gx * (xx - cx) / r + gy * (yy - cy) / r + radial_drop
    img[wafer_mask] = shading[wafer_mask]

    pitch = int(cfg_synth.get("die_pitch_px", 104))
    bump_pitch = int(cfg_synth.get("bump_pitch_px", 18))

    for y0 in range(0, h, pitch):
        sl = wafer_mask[y0 : min(h, y0 + 5), :]
        img[y0 : min(h, y0 + 5), :][sl] = float(rng.uniform(48.0, 62.0))
    for x0 in range(0, w, pitch):
        sl = wafer_mask[:, x0 : min(w, x0 + 5)]
        img[:, x0 : min(w, x0 + 5)][sl] = float(rng.uniform(48.0, 62.0))

    die_rects: list[dict[str, Any]] = []
    for iy, y0 in enumerate(range(10, h - 10, pitch)):
        for ix, x0 in enumerate(range(10, w - 10, pitch)):
            y1 = min(h - 2, y0 + pitch - 15)
            x1 = min(w - 2, x0 + pitch - 15)
            if y1 - y0 < 56 or x1 - x0 < 56:
                continue
            sub = wafer_mask[y0:y1, x0:x1]
            if float(np.mean(sub)) < 0.85:
                continue
            die_gray = float(rng.uniform(92.0, 114.0))
            img[y0:y1, x0:x1][sub] = die_gray

            die_bumps: list[tuple[int, int]] = []
            for by in range(y0 + 16, y1 - 12, bump_pitch):
                for bx in range(x0 + 16, x1 - 12, bump_pitch):
                    if wafer_mask[by, bx] and math.hypot(bx - cx, by - cy) < r * 0.82:
                        cv2.circle(img, (bx, by), 4, float(rng.uniform(126.0, 144.0)), -1)
                        die_bumps.append((bx, by))

            rx = x0 + 10 + ((ix * 11 + iy * 7) % 18)
            ry = y0 + 10 + ((ix * 5 + iy * 13) % 18)
            if ry + 18 < y1 and rx + 20 < x1 and wafer_mask[ry + 8, rx + 8]:
                cv2.line(img, (rx, ry), (rx + 18, ry), float(rng.uniform(138.0, 152.0)), 2)
                cv2.line(img, (rx, ry), (rx, ry + 16), float(rng.uniform(138.0, 152.0)), 2)

            die_rects.append({
                "ix": ix,
                "iy": iy,
                "bbox": [x0, y0, x1, y1],
                "bumps": die_bumps,
                "dist_center": math.hypot((x0 + x1) * 0.5 - cx, (y0 + y1) * 0.5 - cy),
            })

    distractors: list[dict[str, Any]] = []
    rim_prob_dist = float(cfg_synth.get("dark_rim_prob_distractor", 0.50))

    # 1. 暗边倒角声学衰减带
    if is_hard_negative or rng.random() < 0.70:
        bevel_inner = r * float(rng.uniform(0.87, 0.91))
        bevel_mask = wafer_mask & (dist >= bevel_inner)
        atten = np.clip((dist - bevel_inner) / max(1.0, (r - bevel_inner)), 0.0, 1.0)
        img[bevel_mask] = np.maximum(24.0, img[bevel_mask] * (1.0 - 0.62 * atten[bevel_mask]))
        bevel_w = int(r - bevel_inner) + 6
        distractors.extend([
            {"type": "dark_edge", "bbox": [cx - 120, cy - r, cx + 120, cy - r + bevel_w]},
            {"type": "dark_edge", "bbox": [cx - 120, cy + r - bevel_w, cx + 120, cy + r]},
            {"type": "dark_edge", "bbox": [cx - r, cy - 120, cx - r + bevel_w, cy + 120]},
            {"type": "dark_edge", "bbox": [cx + r - bevel_w, cy - 120, cx + r, cy + 120]},
        ])

    # 2. 铜框假分层（高相似强反射框 + 50% 随机带微弱暗阴影边，切断“暗环=真缺陷”捷径！）
    inner_dies = [d for d in die_rects if d["dist_center"] < r * 0.80]
    rng.shuffle(inner_dies)
    n_copper = int(rng.integers(4, 8)) if is_hard_negative else int(rng.integers(2, 4))
    for d in inner_dies[:n_copper]:
        x0, y0, x1, y1 = d["bbox"]
        frame_gray = float(rng.uniform(158.0, 198.0))
        thick = int(rng.integers(5, 9))
        if rng.random() < rim_prob_dist:
            # 给铜框外缘也画一圈微弱暗阴影，迫使模型看几何结构而不是背黑线！
            cv2.rectangle(img, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), float(rng.uniform(62.0, 82.0)), thickness=2)
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), frame_gray, thickness=thick)
        pad_sz = int(rng.integers(14, 24))
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x0 + 3 + pad_sz, y0 + 3 + pad_sz), min(215.0, frame_gray + 8.0), -1)
        cv2.rectangle(img, (x1 - 3 - pad_sz, y1 - 3 - pad_sz), (x1 - 3, y1 - 3), min(215.0, frame_gray + 8.0), -1)
        distractors.append({"type": "copper_frame_false_delam", "bbox": [x0, y0, x1, y1]})

    # 3. 高相似度硬负干扰：良性对准靶点 / 亮铜导通孔（位于切割道交点或 Die 边角，避免真缺陷贴靠）
    n_fid = int(rng.integers(6, 12)) if is_hard_negative else int(rng.integers(3, 6))
    for d in inner_dies[n_copper : n_copper + n_fid]:
        x0, y0, x1, y1 = d["bbox"]
        fx, fy = x0 + 6, y0 + 6
        fr = int(rng.integers(4, 7))
        if wafer_mask[fy, fx]:
            if rng.random() < rim_prob_dist:
                cv2.circle(img, (fx, fy), fr + 2, float(rng.uniform(68.0, 84.0)), -1)
            cv2.circle(img, (fx, fy), fr, float(rng.uniform(148.0, 178.0)), -1)
            distractors.append({"type": "benign_copper_fiducial", "bbox": [fx - fr - 3, fy - fr - 3, fx + fr + 3, fy + fr + 3]})

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.80)
    img[~wafer_mask] = 0.0
    return img, wafer_mask, die_rects, distractors


def _make_void_mask(h: int, w: int, cx: int, cy: int, is_weak: bool, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    # 弱空洞偏小 (r=9.5~16 px)，常规空洞 (r=13~26 px)
    rx = float(rng.uniform(9.5, 16.0)) if is_weak else float(rng.uniform(13.0, 26.0))
    ry = rx * float(rng.uniform(0.76, 1.26))
    ang = float(rng.uniform(0.0, math.pi))
    a2 = float(rng.uniform(-0.10, 0.10))
    a3 = float(rng.uniform(-0.07, 0.07))
    p2, p3 = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi))
    pts = []
    for k in range(48):
        th = 2.0 * math.pi * k / 48.0
        sc = 1.0 + a2 * math.cos(2 * th + p2) + a3 * math.cos(3 * th + p3)
        lx, ly = rx * sc * math.cos(th), ry * sc * math.sin(th)
        px = cx + lx * math.cos(ang) - ly * math.sin(ang)
        py = cy + lx * math.sin(ang) + ly * math.cos(ang)
        pts.append([int(round(px)), int(round(py))])
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    return mask


def _make_delam_mask(h: int, w: int, cx: int, cy: int, is_weak: bool, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    n_lobes = int(rng.integers(3, 6))
    base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    span_lo, span_hi = (16.0, 32.0) if is_weak else (22.0, 42.0)
    for i in range(n_lobes):
        t = (i - (n_lobes - 1) / 2.0) / max(1.0, (n_lobes - 1) / 2.0)
        om = t * float(rng.uniform(span_lo, span_hi))
        op = float(rng.uniform(-16.0, 16.0))
        lx = int(round(cx + om * math.cos(base_ang) - op * math.sin(base_ang)))
        ly = int(round(cy + om * math.sin(base_ang) + op * math.cos(base_ang)))
        ax1 = int(rng.integers(15, 28)) if is_weak else int(rng.integers(18, 34))
        ax2 = int(rng.integers(10, 20)) if is_weak else int(rng.integers(12, 24))
        deg = float(np.degrees(base_ang) + rng.uniform(-42.0, 42.0))
        cv2.ellipse(mask, (lx, ly), (ax1, ax2), deg, 0, 360, 255, -1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def _make_white_bump_mask(h: int, w: int, bx: int, by: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    r_b = int(round(float(rng.uniform(7.2, 9.6))))
    cv2.circle(mask, (bx, by), r_b, 255, -1)
    return mask


def _inject_defects_onto_canvas(
    canvas: np.ndarray,
    wafer_mask: np.ndarray,
    die_rects: list[dict[str, Any]],
    distractors: list[dict[str, Any]],
    cfg_synth: dict[str, Any],
    rng: np.random.Generator,
    is_hard_negative: bool,
    force_classes: list[int] | None = None,
) -> list[dict[str, Any]]:
    """
    在原始画布上注入反捷径三类真缺陷（含弱对比度 + 跨缝缺陷），
    返回缺陷列表（含像素级 polygon_px、is_weak、is_cross_seam、delta_gray）。
    """
    if is_hard_negative:
        return []

    h, w = canvas.shape
    cx_w, cy_w = w // 2, h // 2
    r_w = int(round(min(h, w) * float(cfg_synth.get("wafer_radius_ratio", 0.445))))
    safe_r = r_w * 0.79

    weak_ratio = float(cfg_synth.get("weak_defect_ratio", 0.38))
    rim_prob = float(cfg_synth.get("dark_rim_prob_defect", 0.50))
    sig_lo, sig_hi = [float(x) for x in cfg_synth.get("focal_spot_sigma_range", [1.35, 2.05])]
    seam_ys = [int(y) for y in cfg_synth.get("cross_seam_ys", [340, 640, 940])]

    forbidden_bboxes = [d["bbox"] for d in distractors]
    placed_bboxes: list[list[float]] = []
    annotations: list[dict[str, Any]] = []

    if force_classes is not None:
        plan = [(c, False) for c in force_classes]
    else:
        n_delam = int(rng.integers(2, 4))
        n_void = int(rng.integers(3, 5))
        n_wb = int(rng.integers(2, 4))
        # 每片正样本强制至少 1 个跨缝分层 + 1 个跨缝空洞！
        plan = [(1, True)] + [(1, False)] * (n_delam - 1) + [(0, True)] + [(0, False)] * (n_void - 1) + [(2, False)] * n_wb

    safe_dies = [
        d for d in die_rects
        if d["dist_center"] < safe_r - 36
        and not any(_bbox_intersects(d["bbox"], fb, margin=12) for fb in forbidden_bboxes)
    ]

    for cls_id, want_cross_seam in plan:
        is_weak = bool(rng.random() < weak_ratio)
        focal_sigma = float(rng.uniform(sig_lo, sig_hi))
        # 50% 无暗环，50% 随机强弱暗环（彻底打破黑环捷径）
        dark_rim = float(rng.uniform(6.0, 20.0)) if (rng.random() < rim_prob) else 0.0

        for _attempt in range(100):
            if cls_id in (0, 1):
                if want_cross_seam:
                    sy = int(seam_ys[int(rng.integers(0, len(seam_ys)))])
                    max_dx = math.sqrt(max(100.0, (safe_r - 72.0) ** 2 - (sy - cy_w) ** 2))
                    px = int(round(cx_w + float(rng.uniform(-max_dx, max_dx))))
                    py = int(round(sy + float(rng.uniform(-10.0, 10.0))))
                else:
                    ang = float(rng.uniform(0, 2 * math.pi))
                    rad = float(rng.uniform(28.0, safe_r - (76.0 if cls_id == 1 else 34.0)))
                    px = int(round(cx_w + rad * math.cos(ang)))
                    py = int(round(cy_w + rad * math.sin(ang)))

                if cls_id == 1:
                    cand_mask = _make_delam_mask(h, w, px, py, is_weak=is_weak, rng=rng)
                    delta_g = float(rng.uniform(32.0, 56.0)) if is_weak else float(rng.uniform(62.0, 126.0))
                    tex_std = 5.0
                else:
                    cand_mask = _make_void_mask(h, w, px, py, is_weak=is_weak, rng=rng)
                    delta_g = float(rng.uniform(26.0, 44.0)) if is_weak else float(rng.uniform(50.0, 118.0))
                    tex_std = 3.0
            else:
                if not safe_dies:
                    break
                d_choice = safe_dies[int(rng.integers(0, len(safe_dies)))]
                if not d_choice["bumps"]:
                    continue
                bx, by = d_choice["bumps"][int(rng.integers(0, len(d_choice["bumps"])))]
                cand_mask = _make_white_bump_mask(h, w, bx, by, rng=rng)
                delta_g = float(rng.uniform(36.0, 56.0)) if is_weak else float(rng.uniform(62.0, 118.0))
                tex_std = 1.8

            ys, xs = np.nonzero(cand_mask)
            if len(xs) < 40:
                continue
            cand_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

            corners = [
                (cand_bbox[0], cand_bbox[1]),
                (cand_bbox[2], cand_bbox[1]),
                (cand_bbox[0], cand_bbox[3]),
                (cand_bbox[2], cand_bbox[3]),
            ]
            if any(math.hypot(cx0 - cx_w, cy0 - cy_w) > safe_r for cx0, cy0 in corners):
                continue
            if any(_bbox_intersects(cand_bbox, fb, margin=12) for fb in forbidden_bboxes):
                continue
            if any(_bbox_intersects(cand_bbox, pb, margin=16) for pb in placed_bboxes):
                continue

            # 注意：v2 故意不再抹平空洞周围的微凸点！让模型在真实纹理上识别弱空洞
            half_mask, final_bbox, peak_g = _apply_defect_physical(
                canvas=canvas,
                wafer_mask=wafer_mask,
                core_mask_u8=cand_mask,
                delta_gray=delta_g,
                focal_sigma=focal_sigma,
                dark_rim_strength=dark_rim,
                rng=rng,
                internal_texture_std=tex_std,
            )
            poly_px = _extract_polygon_px_from_mask(half_mask)
            if poly_px is None or len(poly_px) < 3:
                continue
            if any(_bbox_intersects(final_bbox, fb, margin=4) for fb in forbidden_bboxes):
                continue

            is_cross_seam = any(final_bbox[1] - 6 <= sy <= final_bbox[3] + 6 for sy in seam_ys)
            placed_bboxes.append(final_bbox)
            annotations.append({
                "class_id": cls_id,
                "class_name": CLASS_NAMES[cls_id],
                "bbox_px_raw": final_bbox,
                "polygon_px_raw": poly_px,
                "area_px_raw": int(np.count_nonzero(half_mask)),
                "delta_gray": round(delta_g, 2),
                "peak_gray": round(peak_g, 2),
                "dark_rim_strength": round(dark_rim, 2),
                "is_weak_defect": bool(delta_g <= 46.0),
                "is_cross_seam": is_cross_seam,
            })
            break

    return annotations


def _slice_and_degrade_4ch(
    full_float: np.ndarray,
    wafer_mask: np.ndarray,
    cfg_4ch: dict[str, Any],
    rng: np.random.Generator,
    is_hard_negative: bool,
) -> tuple[list[np.ndarray], list[tuple[int, int]], dict[str, Any]]:
    """
    将 1280x1280 原始晶圆物理切分为 4 路重叠探头通道，并施加真实 4 路退化：
    - 机械横向/纵向偏移 (Stage 2)
    - 奇偶行往复扫描锯齿 (Stage 1)
    - 异质探头增益衰减、偏置漂移与 1D 水距斜坡 (Stage 3)
    - 通道异质细颗粒白噪 + 焦斑尺度相关粗散斑 (Stage 3.5)
    返回：(channels_u8[4], src_origins[(src_x, src_y)*4], physics_meta)
    """
    h, w = full_float.shape
    ov = int(cfg_4ch.get("nominal_overlap_y", 80))
    ch_h = (h + 3 * ov) // 4  # 380
    step_y = ch_h - ov        # 300

    dx_lo, dx_hi = [int(x) for x in cfg_4ch.get("mech_dx_range", [-4, 4])]
    dy_lo, dy_hi = [int(x) for x in cfg_4ch.get("mech_dy_range", [-3, 3])]
    g_lo, g_hi = [float(x) for x in cfg_4ch.get("gain_range", [0.82, 1.18])]
    b_lo, b_hi = [float(x) for x in cfg_4ch.get("bias_range", [-5.5, 5.5])]
    slope_max = float(cfg_4ch.get("shading_slope_max", 0.06))
    sf_lo, sf_hi = [float(x) for x in cfg_4ch.get("speckle_fine_range", [1.5, 4.5])]
    sc_lo, sc_hi = [float(x) for x in cfg_4ch.get("speckle_coarse_range", [2.0, 5.8])]
    zz_choices = [int(x) for x in cfg_4ch.get("zigzag_odd_shift_px", [-2, -1, 0, 1, 2])]

    # 周围留黑底安全边界以便无越界平移切通道
    pad = 24
    padded_img = np.pad(full_float, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    padded_msk = np.pad(wafer_mask.astype(np.uint8), ((pad, pad), (pad, pad)), mode="constant", constant_values=0)

    channels_u8: list[np.ndarray] = []
    src_origins: list[tuple[int, int]] = []
    ch_meta: list[dict[str, Any]] = []
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    for i in range(4):
        if i == 0:
            src_x, src_y = 0, 0
        else:
            src_x = int(rng.integers(dx_lo, dx_hi + 1))
            src_y = i * step_y + int(rng.integers(dy_lo, dy_hi + 1))
        src_origins.append((src_x, src_y))

        ch = padded_img[pad + src_y : pad + src_y + ch_h, pad + src_x : pad + src_x + w].copy()
        msk = padded_msk[pad + src_y : pad + src_y + ch_h, pad + src_x : pad + src_x + w] > 0

        # Ch1 作为 refChannelIdx=1 保持基准增益，其余通道注入真实衰减/偏置/水距斜坡
        if i == 1:
            gain, bias, slope = 1.0, 0.0, 0.0
        else:
            gain = float(rng.uniform(g_lo, g_hi))
            bias = float(rng.uniform(b_lo, b_hi))
            slope = float(rng.uniform(-slope_max, slope_max))

        ch_shading = 1.0 + slope * x_norm
        ch[msk] = ch[msk] * gain * np.broadcast_to(ch_shading, ch.shape)[msk] + bias

        # 通道独立异质声学散斑（细白噪 + 焦斑相关粗散斑）
        sp_scale = 1.20 if is_hard_negative else 1.0
        sig_fine = float(rng.uniform(sf_lo, sf_hi)) * sp_scale
        sig_coarse = float(rng.uniform(sc_lo, sc_hi)) * sp_scale
        fine_n = rng.normal(0.0, sig_fine, size=ch.shape).astype(np.float32)
        coarse_n = cv2.GaussianBlur(rng.normal(0.0, sig_coarse * 2.1, size=ch.shape).astype(np.float32), (0, 0), sigmaX=1.35)
        ch[msk] = np.clip(ch[msk] + fine_n[msk] + coarse_n[msk], 12.0, 242.0)
        ch[~msk] = 0.0

        # 往复弓字形奇偶行水平锯齿（只动奇数行，偶数行保持坐标锚定；v2.5 Stage 1 自动对齐回偶数行）
        odd_shift = int(zz_choices[int(rng.integers(0, len(zz_choices)))])
        if odd_shift != 0:
            ch[1::2, :] = np.roll(ch[1::2, :], shift=odd_shift, axis=1)

        ch_u8 = np.clip(np.round(ch), 0, 255).astype(np.uint8)
        channels_u8.append(ch_u8)
        ch_meta.append({
            "ch": i,
            "src_origin_xy": [src_x, src_y],
            "gain": round(gain, 4),
            "bias": round(bias, 3),
            "shading_slope": round(slope, 4),
            "sig_fine": round(sig_fine, 3),
            "sig_coarse": round(sig_coarse, 3),
            "odd_row_zigzag_px": odd_shift,
        })

    return channels_u8, src_origins, {"channels": ch_meta}


def _map_points_to_stitched(
    pts_raw: np.ndarray,
    src_origins: list[tuple[int, int]],
    global_poses: list[list[float]],
    stage1_shifts: list[float],
    seam_ys: list[int],
) -> np.ndarray:
    """
    依据 C++ v2.5 输出的 global_poses[i]、stage1_shifts[i] 与切分原点 src_origins[i]，
    将原始晶圆坐标亚像素精准映射到拼接后 wafer_detect_8bit.png 画布坐标系。
    注：v2.5 Stage 1 将偶数行对齐到奇数行基准，使整通道 X 方向额外平移 -stage1_shift_i。
    """
    out = np.zeros_like(pts_raw, dtype=np.float32)
    for idx, (xr, yr) in enumerate(pts_raw):
        # 按 HARD_SEAM 中线确定该像素在拼接图中归属的探头通道
        if yr < seam_ys[0]:
            ch_i = 0
        elif yr < seam_ys[1]:
            ch_i = 1
        elif yr < seam_ys[2]:
            ch_i = 2
        else:
            ch_i = 3
        sx, sy = src_origins[ch_i]
        gx, gy = global_poses[ch_i]
        s1x = float(stage1_shifts[ch_i]) if ch_i < len(stage1_shifts) else 0.0
        out[idx, 0] = float(gx + (xr - sx) - s1x)
        out[idx, 1] = float(gy + (yr - sy))
    return out


def _map_bbox_to_stitched(
    bbox_raw: list[float],
    src_origins: list[tuple[int, int]],
    global_poses: list[list[float]],
    stage1_shifts: list[float],
    seam_ys: list[int],
    out_w: int,
    out_h: int,
) -> list[float]:
    corners = np.array(
        [[bbox_raw[0], bbox_raw[1]], [bbox_raw[2], bbox_raw[3]]],
        dtype=np.float32,
    )
    mapped = _map_points_to_stitched(corners, src_origins, global_poses, stage1_shifts, seam_ys)
    return [
        float(np.clip(mapped[:, 0].min(), 0, out_w)),
        float(np.clip(mapped[:, 1].min(), 0, out_h)),
        float(np.clip(mapped[:, 0].max(), 0, out_w)),
        float(np.clip(mapped[:, 1].max(), 0, out_h)),
    ]


def _write_yolo_seg_label(label_path: Path, mapped_anns: list[dict[str, Any]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{ann['class_id']} " + " ".join(f"{v:.6f}" for v in ann["polygon_norm"])
        for ann in mapped_anns
    ]
    label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8", newline="\n")


def _process_hybrid_real_4ch_wafer(
    ch_paths: list[Path],
    wafer_id: str,
    is_hard_negative: bool,
    bridge: WaferPreprocessCLIBridge,
    cfg: dict[str, Any],
    out_img_path: Path,
    rng: np.random.Generator,
    tmp_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    热插拔真实 4 路良品底图混合注入流程（hybrid_4ch_dir）：
    1. 先用 C++ v2.5 对原始 4 路良品跑一次无损测姿，获取真实 global_poses 与拼接基准画布；
    2. 对正样本：在全局坐标系生成物理校准的弱/强缺陷，将同一缺陷一致渲染到所有覆盖该坐标的真实通道上；
    3. 再将注入后的真实 4 路通道送入 C++ v2.5 执行完整 4 路拼接，依据最终 global_poses 精准重映射标签。
    """
    detect_mode = int(cfg["preprocess"].get("detect_mode", 0))
    seam_ys = [int(y) for y in cfg["synth"].get("cross_seam_ys", [340, 640, 940])]

    if is_hard_negative:
        bres = bridge.run_channels(ch_paths, out_img_path, detect_mode=detect_mode)
        oh, ow = bres.output_shape
        rec = {
            "wafer_id": wafer_id,
            "source_mode": "hybrid_4ch_dir",
            "image_relpath": f"images/{wafer_id}.png",
            "label_relpath": f"labels/{wafer_id}.txt",
            "width": ow,
            "height": oh,
            "is_hard_negative": True,
            "hard_negative_types": ["real_good_4ch_substrate"],
            "distractors": [],
            "num_defects": 0,
            "weak_defect_count": 0,
            "cross_seam_defect_count": 0,
            "defects_by_class": {"0": 0, "1": 0, "2": 0},
            "defect_details": [],
            "cpp_preprocess": {
                "used_cpp_bridge": True,
                "used_4ch_stitching": True,
                "source_output_file": "wafer_detect_8bit.png",
                "status_code": bres.status_code,
                "status_name": bres.status_name,
                "stage1_shifts": bres.stage1_shifts,
                "stage2_offsets": bres.stage2_offsets,
                "global_poses": bres.global_poses,
                "elapsed_ms": round(bres.elapsed_ms, 3),
            },
            "image_sha256": compute_file_sha256(out_img_path),
        }
        return rec, []

    # Step A: 先测姿获取真实 4 路良品底图的全局画布与 global_poses
    probe_out = tmp_dir / f"{wafer_id}_probe.png"
    probe_res = bridge.run_channels(ch_paths, probe_out, detect_mode=detect_mode)
    base_stitched = imread_gray_u8(probe_out).astype(np.float32)
    ph, pw = base_stitched.shape
    wafer_mask = base_stitched > 10.0
    # 估算晶圆中心与有效安全 Die 候选（利用真实图像中的亮/灰结构）
    ys_w, xs_w = np.nonzero(wafer_mask)
    if len(xs_w) < 1000:
        raise RuntimeError(f"真实 4 路底图 {wafer_id} 有效晶圆区域过小")
    cy_w, cx_w = int(np.mean(ys_w)), int(np.mean(xs_w))
    r_w = int(min(pw, ph) * 0.40)

    # 构造简易格点候选以注入三类缺陷（保持在真实晶圆内）
    die_rects = []
    pitch = 104
    for y0 in range(max(10, cy_w - r_w), min(ph - 80, cy_w + r_w), pitch):
        for x0 in range(max(10, cx_w - r_w), min(pw - 80, cx_w + r_w), pitch):
            if math.hypot(x0 + 40 - cx_w, y0 + 40 - cy_w) < r_w * 0.78 and wafer_mask[y0 + 40, x0 + 40]:
                bumps = [(x0 + 20 + bx * 18, y0 + 20 + by * 18) for by in range(4) for bx in range(4)]
                die_rects.append({"bbox": [x0, y0, x0 + 86, y0 + 86], "bumps": bumps, "dist_center": math.hypot(x0 + 40 - cx_w, y0 + 40 - cy_w)})

    # Step B: 在基准画布副本上规划并渲染物理缺陷增量 delta_map
    canvas_before = base_stitched.copy()
    canvas_after = base_stitched.copy()
    raw_anns = _inject_defects_onto_canvas(
        canvas=canvas_after,
        wafer_mask=wafer_mask,
        die_rects=die_rects,
        distractors=[],
        cfg_synth=cfg["synth"],
        rng=rng,
        is_hard_negative=False,
    )
    delta_map = canvas_after - canvas_before

    # Step C: 按 probe_res.global_poses 与 stage1_shifts 将同一物理增量回写到真实 4 个通道对应像素
    inj_paths: list[Path] = []
    for i, cp in enumerate(ch_paths):
        ch_raw = imread_gray_u8(cp).astype(np.float32)
        ch_h, ch_w = ch_raw.shape
        gx, gy = probe_res.global_poses[i]
        s1x = float(probe_res.stage1_shifts[i]) if i < len(probe_res.stage1_shifts) else 0.0
        ix, iy = int(round(gx - s1x)), int(round(gy))
        x_end = min(pw, ix + ch_w)
        y_end = min(ph, iy + ch_h)
        sx0 = max(0, -ix)
        sy0 = max(0, -iy)
        dx0 = max(0, ix)
        dy0 = max(0, iy)
        lw, lh = max(0, x_end - dx0), max(0, y_end - dy0)
        if lw > 0 and lh > 0:
            sub_delta = delta_map[dy0 : dy0 + lh, dx0 : dx0 + lw]
            ch_raw[sy0 : sy0 + lh, sx0 : sx0 + lw] = np.clip(ch_raw[sy0 : sy0 + lh, sx0 : sx0 + lw] + sub_delta, 0.0, 242.0)
        inj_p = tmp_dir / f"{wafer_id}_inj_ch{i}.png"
        imwrite_png(inj_p, np.round(ch_raw).astype(np.uint8))
        inj_paths.append(inj_p)

    final_res = bridge.run_channels(inj_paths, out_img_path, detect_mode=detect_mode)
    oh, ow = final_res.output_shape
    # 计算二次拼接相对初次测姿的微小画布原点偏移（stage1_shifts 两次几乎一致，取差值）
    src_origins = [(int(round(p[0])), int(round(p[1]))) for p in probe_res.global_poses]
    delta_s1 = [
        (final_res.stage1_shifts[k] - probe_res.stage1_shifts[k])
        if k < len(final_res.stage1_shifts) and k < len(probe_res.stage1_shifts)
        else 0.0
        for k in range(4)
    ]
    mapped_anns: list[dict[str, Any]] = []
    per_cls = {0: 0, 1: 0, 2: 0}
    for ann in raw_anns:
        pts_st = _map_points_to_stitched(ann["polygon_px_raw"], src_origins, final_res.global_poses, delta_s1, seam_ys)
        poly_norm = _poly_px_to_norm_list(pts_st, ow, oh)
        bbox_st = [
            float(np.clip(pts_st[:, 0].min(), 0, ow)),
            float(np.clip(pts_st[:, 1].min(), 0, oh)),
            float(np.clip(pts_st[:, 0].max(), 0, ow)),
            float(np.clip(pts_st[:, 1].max(), 0, oh)),
        ]
        per_cls[ann["class_id"]] += 1
        mapped_anns.append({
            "class_id": ann["class_id"],
            "class_name": ann["class_name"],
            "bbox_px": [round(v, 2) for v in bbox_st],
            "area_px": ann["area_px_raw"],
            "delta_gray": ann["delta_gray"],
            "is_weak_defect": ann["is_weak_defect"],
            "is_cross_seam": ann["is_cross_seam"],
            "polygon_norm": poly_norm,
        })

    rec = {
        "wafer_id": wafer_id,
        "source_mode": "hybrid_4ch_dir",
        "image_relpath": f"images/{wafer_id}.png",
        "label_relpath": f"labels/{wafer_id}.txt",
        "width": ow,
        "height": oh,
        "is_hard_negative": False,
        "hard_negative_types": ["real_good_4ch_substrate"],
        "distractors": [],
        "num_defects": len(mapped_anns),
        "weak_defect_count": sum(1 for a in mapped_anns if a["is_weak_defect"]),
        "cross_seam_defect_count": sum(1 for a in mapped_anns if a["is_cross_seam"]),
        "defects_by_class": {str(k): v for k, v in per_cls.items()},
        "defect_details": [
            {k: v for k, v in a.items() if k != "polygon_norm"} for a in mapped_anns
        ],
        "cpp_preprocess": {
            "used_cpp_bridge": True,
            "used_4ch_stitching": True,
            "source_output_file": "wafer_detect_8bit.png",
            "status_code": final_res.status_code,
            "status_name": final_res.status_name,
            "stage1_shifts": final_res.stage1_shifts,
            "stage2_offsets": final_res.stage2_offsets,
            "global_poses": final_res.global_poses,
            "elapsed_ms": round(final_res.elapsed_ms, 3),
        },
        "image_sha256": compute_file_sha256(out_img_path),
    }
    return rec, mapped_anns


def _generate_v2_fixtures(fixtures_dir: Path, cfg: dict[str, Any]) -> None:
    """生成 v2 夹具：单图样例、4 路退化拼接样例、以及 2 套 hybrid_4ch_dir 良品目录样例（用于热插拔接口实测）。"""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    size = int(cfg["image_size"])
    synth_cfg = cfg["synth"]
    cfg_4ch = cfg["four_channel_physics"]

    # 1. 单图 + 4 路夹具
    rng0 = np.random.default_rng(9201)
    canvas0, wmask0, dies0, dists0 = _build_realistic_wafer_base(size, rng0, synth_cfg, is_hard_negative=False)
    _inject_defects_onto_canvas(canvas0, wmask0, dies0, dists0, synth_cfg, rng0, is_hard_negative=False)
    imwrite_png(fixtures_dir / "fixture_01_mixed_raw.png", np.clip(np.round(canvas0), 0, 255).astype(np.uint8))

    ch4_u8, _, _ = _slice_and_degrade_4ch(canvas0, wmask0, cfg_4ch, rng0, is_hard_negative=False)
    ch4_dir = fixtures_dir / "sample_4ch"
    ch4_dir.mkdir(parents=True, exist_ok=True)
    for i, ch in enumerate(ch4_u8):
        imwrite_png(ch4_dir / f"ch{i}.png", ch)

    # 2. hybrid_4ch_dir 接口实测夹具（2 片“模拟真实机台良品 4 路原图”目录）
    hyb_root = fixtures_dir / "sample_hybrid_good_4ch"
    for idx, fseed in enumerate((9301, 9302)):
        rng_h = np.random.default_rng(fseed)
        c_good, wm_good, _, _ = _build_realistic_wafer_base(size, rng_h, synth_cfg, is_hard_negative=True)
        chs_good, _, _ = _slice_and_degrade_4ch(c_good, wm_good, cfg_4ch, rng_h, is_hard_negative=True)
        wdir = hyb_root / f"good_wafer_{idx:02d}"
        wdir.mkdir(parents=True, exist_ok=True)
        for i, ch in enumerate(chs_good):
            imwrite_png(wdir / f"ch{i}.png", ch)

    save_json(
        fixtures_dir / "fixtures_index.json",
        {
            "single_fixture": "fixture_01_mixed_raw.png",
            "four_channel_dir": "sample_4ch",
            "hybrid_good_4ch_root": "sample_hybrid_good_4ch",
        },
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 1 v2: 4 路拼接物理退化高难数据集 / 真实良品混合注入生成器")
    parser.add_argument("--config", default=str(_DAY1_DIR / "waferYolo_day1_config.yaml"), help="Day 1 v2 配置文件")
    parser.add_argument("--exp", default=None, help="实验轨名称（不传写 out/baseline；传值写 out/<exp>）")
    parser.add_argument("--mode", default=None, choices=["synth_4ch", "hybrid_4ch_dir"], help="覆盖输入源模式")
    parser.add_argument("--hybrid-root", default=None, help="当 mode=hybrid_4ch_dir 时的真实 4 路良品根目录")
    parser.add_argument("--num-images", type=int, default=None, help="可选覆写生成张数")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY1_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    exe_path = resolve_project_path(cfg["preprocess"]["exe_path"])
    yaml_path = resolve_project_path(cfg["preprocess"]["yaml_path"])
    opencv_bin = cfg["preprocess"].get("opencv_bin_dir")
    detect_mode = int(cfg["preprocess"].get("detect_mode", 0))

    bridge = WaferPreprocessCLIBridge(exe_path=exe_path, yaml_path=yaml_path, opencv_bin_dir=opencv_bin)
    mode = args.mode or cfg.get("input_source", {}).get("mode", "synth_4ch")
    hybrid_root_raw = args.hybrid_root or cfg.get("input_source", {}).get("hybrid_good_4ch_root", "")

    image_size = int(cfg["image_size"])
    pixel_size_um = float(cfg["pixel_size_um"])
    hn_ratio = float(cfg["hard_negative_ratio"])
    base_seed = int(cfg["seed"])
    synth_cfg = cfg["synth"]
    cfg_4ch = cfg["four_channel_physics"]
    seam_ys = [int(y) for y in synth_cfg.get("cross_seam_ys", [340, 640, 940])]

    fixtures_dir = _DAY1_DIR / "fixtures"
    if not (fixtures_dir / "fixtures_index.json").is_file() or track == "baseline":
        _generate_v2_fixtures(fixtures_dir, cfg)

    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 决定样本列表与硬负交错索引
    if mode == "hybrid_4ch_dir":
        hroot = resolve_project_path(hybrid_root_raw)
        wafer_dirs = sorted(d for d in hroot.iterdir() if d.is_dir() and (d / "ch0.png").is_file())
        if not wafer_dirs:
            raise FileNotFoundError(f"hybrid_4ch_dir 目录下未找到含 ch0.png..ch3.png 的子目录: {hroot}")
        num_images = min(len(wafer_dirs), int(args.num_images)) if args.num_images else len(wafer_dirs)
        wafer_dirs = wafer_dirs[:num_images]
    else:
        num_images = int(args.num_images if args.num_images is not None else cfg["num_images"])
        wafer_dirs = []

    n_hard_neg = max(1, int(round(num_images * hn_ratio))) if num_images >= 2 else 0
    hard_neg_indices: set[int] = set()
    if n_hard_neg > 0:
        step = max(1, num_images // n_hard_neg)
        idx = step - 1
        while len(hard_neg_indices) < n_hard_neg and idx < num_images:
            hard_neg_indices.add(idx)
            idx += step
        while len(hard_neg_indices) < n_hard_neg:
            for k in range(num_images - 1, -1, -1):
                if k not in hard_neg_indices:
                    hard_neg_indices.add(k)
                    break

    records: list[dict[str, Any]] = []
    class_counts = {0: 0, 1: 0, 2: 0}
    total_weak = 0
    total_cross_seam = 0
    total_cpp_ms = 0.0

    with tempfile.TemporaryDirectory(prefix="waferYolo_v2_day1_4ch_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for i in range(num_images):
            wafer_id = wafer_dirs[i].name if mode == "hybrid_4ch_dir" else f"wafer_{i:03d}"
            is_hn = i in hard_neg_indices
            rng = np.random.default_rng(base_seed + i * 53)
            out_img_path = images_dir / f"{wafer_id}.png"
            out_lbl_path = labels_dir / f"{wafer_id}.txt"

            if mode == "hybrid_4ch_dir":
                ch_paths = [wafer_dirs[i] / f"ch{k}.png" for k in range(4)]
                rec, mapped_anns = _process_hybrid_real_4ch_wafer(
                    ch_paths=ch_paths,
                    wafer_id=wafer_id,
                    is_hard_negative=is_hn,
                    bridge=bridge,
                    cfg=cfg,
                    out_img_path=out_img_path,
                    rng=rng,
                    tmp_dir=tmp_dir,
                )
                _write_yolo_seg_label(out_lbl_path, mapped_anns)
            else:
                canvas, wafer_mask, die_rects, distractors = _build_realistic_wafer_base(
                    size=image_size, rng=rng, cfg_synth=synth_cfg, is_hard_negative=is_hn
                )
                raw_anns = _inject_defects_onto_canvas(
                    canvas=canvas,
                    wafer_mask=wafer_mask,
                    die_rects=die_rects,
                    distractors=distractors,
                    cfg_synth=synth_cfg,
                    rng=rng,
                    is_hard_negative=is_hn,
                )
                ch_u8_list, src_origins, phys_meta = _slice_and_degrade_4ch(
                    full_float=canvas,
                    wafer_mask=wafer_mask,
                    cfg_4ch=cfg_4ch,
                    rng=rng,
                    is_hard_negative=is_hn,
                )
                ch_paths = []
                for k, ch_arr in enumerate(ch_u8_list):
                    cp = tmp_dir / f"{wafer_id}_ch{k}.png"
                    imwrite_png(cp, ch_arr)
                    ch_paths.append(cp)

                # 真正走 4 路全链路 C++ v2.5 拼接！
                bres = bridge.run_channels(ch_paths, out_img_path, detect_mode=detect_mode)
                if len(bres.global_poses) != 4:
                    raise RuntimeError(f"{wafer_id} 4 路拼接未返回 4 组 global_poses: {bres.global_poses}")

                # 校验 4 路配准一致性（扣减 Stage 1 奇偶行对齐全局基准偏移后，残差应 < 1.0 px）
                s1 = bres.stage1_shifts
                ref_ox = bres.global_poses[0][0] - src_origins[0][0] - s1[0]
                ref_oy = bres.global_poses[0][1] - src_origins[0][1]
                max_reg_err = 0.0
                for k in range(1, 4):
                    ex = abs((bres.global_poses[k][0] - src_origins[k][0] - s1[k]) - ref_ox)
                    ey = abs((bres.global_poses[k][1] - src_origins[k][1]) - ref_oy)
                    max_reg_err = max(max_reg_err, ex, ey)
                if max_reg_err > 1.5:
                    raise RuntimeError(f"[配准残差熔断] {wafer_id} 4 路配准残差 {max_reg_err:.2f} px > 1.5 px")

                oh, ow = bres.output_shape
                mapped_distractors = [
                    {
                        "type": d["type"],
                        "bbox": _map_bbox_to_stitched(d["bbox"], src_origins, bres.global_poses, s1, seam_ys, ow, oh),
                    }
                    for d in distractors
                ]

                mapped_anns = []
                per_cls = {0: 0, 1: 0, 2: 0}
                for ann in raw_anns:
                    pts_st = _map_points_to_stitched(ann["polygon_px_raw"], src_origins, bres.global_poses, s1, seam_ys)
                    poly_norm = _poly_px_to_norm_list(pts_st, ow, oh)
                    bbox_st = [
                        float(np.clip(pts_st[:, 0].min(), 0, ow)),
                        float(np.clip(pts_st[:, 1].min(), 0, oh)),
                        float(np.clip(pts_st[:, 0].max(), 0, ow)),
                        float(np.clip(pts_st[:, 1].max(), 0, oh)),
                    ]
                    # 二次保险：确保重映射后正标签框与干扰区零重叠
                    if any(_bbox_intersects(bbox_st, md["bbox"], margin=0.0) for md in mapped_distractors):
                        continue
                    per_cls[ann["class_id"]] += 1
                    mapped_anns.append({
                        "class_id": ann["class_id"],
                        "class_name": ann["class_name"],
                        "bbox_px": [round(v, 2) for v in bbox_st],
                        "area_px": ann["area_px_raw"],
                        "delta_gray": ann["delta_gray"],
                        "dark_rim_strength": ann["dark_rim_strength"],
                        "is_weak_defect": ann["is_weak_defect"],
                        "is_cross_seam": ann["is_cross_seam"],
                        "polygon_norm": poly_norm,
                    })

                _write_yolo_seg_label(out_lbl_path, mapped_anns)
                rec = {
                    "wafer_id": wafer_id,
                    "source_mode": "synth_4ch",
                    "image_relpath": f"images/{wafer_id}.png",
                    "label_relpath": f"labels/{wafer_id}.txt",
                    "width": ow,
                    "height": oh,
                    "is_hard_negative": is_hn,
                    "hard_negative_types": sorted({d["type"] for d in mapped_distractors}),
                    "distractors": mapped_distractors,
                    "num_defects": len(mapped_anns),
                    "weak_defect_count": sum(1 for a in mapped_anns if a["is_weak_defect"]),
                    "cross_seam_defect_count": sum(1 for a in mapped_anns if a["is_cross_seam"]),
                    "defects_by_class": {str(k): v for k, v in per_cls.items()},
                    "defect_details": [
                        {k: v for k, v in a.items() if k != "polygon_norm"} for a in mapped_anns
                    ],
                    "four_channel_physics": {
                        **phys_meta,
                        "max_reg_residual_px": round(max_reg_err, 4),
                    },
                    "cpp_preprocess": {
                        "used_cpp_bridge": True,
                        "used_4ch_stitching": True,
                        "source_output_file": "wafer_detect_8bit.png",
                        "status_code": bres.status_code,
                        "status_name": bres.status_name,
                        "stage1_shifts": bres.stage1_shifts,
                        "stage2_offsets": bres.stage2_offsets,
                        "global_poses": bres.global_poses,
                        "ch_mean": bres.ch_mean,
                        "elapsed_ms": round(bres.elapsed_ms, 3),
                    },
                    "image_sha256": compute_file_sha256(out_img_path),
                }

            for k_str, cnt in rec["defects_by_class"].items():
                class_counts[int(k_str)] += int(cnt)
            total_weak += int(rec["weak_defect_count"])
            total_cross_seam += int(rec["cross_seam_defect_count"])
            total_cpp_ms += float(rec["cpp_preprocess"]["elapsed_ms"])
            records.append(rec)

            if (i + 1) % 12 == 0 or i == num_images - 1:
                print(
                    f"[Day 1 v2 | {track} | {mode}] 已完成 {i + 1}/{num_images} 片 4 路真拼接 "
                    f"(累计 C++ 耗时 {total_cpp_ms:.0f} ms, 当前={wafer_id}, size={rec['width']}x{rec['height']}, "
                    f"defects={rec['num_defects']}, weak={rec['weak_defect_count']}, cross_seam={rec['cross_seam_defect_count']})"
                )

    yaml_meta = bridge.yaml_fp.to_meta_dict()
    manifest = {
        "schema": "waferYolo_day1_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "input_mode": mode,
        "config_path": str(cfg_path),
        "pixel_size_um": pixel_size_um,
        "nominal_image_size": image_size,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "preprocess_exe_path": str(bridge.exe_path),
        **yaml_meta,
        "summary": {
            "total_images": num_images,
            "positive_images": num_images - len(hard_neg_indices),
            "hard_negative_images": len(hard_neg_indices),
            "hard_negative_ratio": round(len(hard_neg_indices) / max(1, num_images), 4),
            "class_instance_counts": {CLASS_NAMES[k]: v for k, v in class_counts.items()},
            "total_defects": sum(class_counts.values()),
            "weak_defects": total_weak,
            "weak_defect_ratio": round(total_weak / max(1, sum(class_counts.values())), 4),
            "cross_seam_defects": total_cross_seam,
            "avg_cpp_4ch_elapsed_ms": round(total_cpp_ms / max(1, num_images), 2),
        },
        "images": records,
    }
    assert_contract(manifest, "waferYolo_day1_manifest_v2")
    save_json(out_dir / "manifest.json", manifest)

    base_m_path = _DAY1_DIR / "out" / "baseline" / "manifest.json"
    if track != "baseline" and base_m_path.is_file():
        bm = load_json(base_m_path)
        save_json(
            out_dir / "exp_vs_baseline.json",
            {
                "exp_track": track,
                "baseline_l1_sha": bm.get("l1_pixel_sha256"),
                "exp_l1_sha": manifest["l1_pixel_sha256"],
                "baseline_summary": bm.get("summary"),
                "exp_summary": manifest["summary"],
            },
        )

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 1 v2 | baseline] 已冻结基线指纹: {sha_file}")

    print(
        f"[Day 1 v2 | {track}] 完成！共 {num_images} 片 4 路拼接图（硬负 {len(hard_neg_indices)} 片），"
        f"三类={manifest['summary']['class_instance_counts']}，弱缺陷={total_weak}，跨缝缺陷={total_cross_seam}，"
        f"L1_sha={bridge.l1_pixel_sha256[:12]} | L2_sha={bridge.l2_alert_sha256[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
