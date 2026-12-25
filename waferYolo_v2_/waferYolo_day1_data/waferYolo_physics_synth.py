# -*- coding: utf-8 -*-
r"""
waferYolo_physics_synth.py — P1 声学物理正演 + 宽域随机化合成引擎（独立模块，不改动 baseline 生成器）

相比 v2 原版合成器的 5 大 C-SAM 声学物理升维：
1. 破除固定网格记忆：芯片周期 die_pitch_px 与焊盘周期 bump_pitch_px 宽幅随机化（覆盖陌生产品版图）。
2. 乘性空间相关超声散斑：I * (1 + cv * correlated_noise)，模拟真实超声亮区颗粒更强、带空间相关性的散斑物理。
3. 聚焦声束离焦 PSF 模糊 + 轻微衍射振铃：模拟水距偏移导致的焦斑展宽与弱边缘退化。
4. 分形/多频撕裂状不规则分层：替代规则椭圆堆叠，生成贴近真实应力开胶的云团/锯齿撕裂边缘。
5. 真实产线硬负干扰物：水耦合微气泡（高仿空洞、可跨芯片格子边界的圆斑）+ 晶圆外圈倒角同心衍射环。

支持直接利用 P0 的 WaferPreprocessCTypesBridge（wafer_preprocess_dll.dll C-ABI 零拷贝）走真实 C++ v2.5 4 路拼接，
一次性生成：
  - exp_p1_phys_train（64 片宽域物理随机化训练集）
  - exp_p1_ood_stress（160 片 4 大极端工况独立盲测 OOD 压力集，含 50 片纯良品硬负）
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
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
    DEFAULT_V25_EXE,
    DEFAULT_V25_YAML,
    compute_file_sha256,
    imwrite_png,
    load_json,
    save_json,
    save_yaml,
)
from waferYolo_bridge.waferYolo_ctypes_bridge import DEFAULT_V25_DLL, WaferPreprocessCTypesBridge
from waferYolo_bridge.waferYolo_schema import assert_contract, extract_yaml_lineage
from waferYolo_day1_data.waferYolo_gen_synth import (
    _apply_defect_physical,
    _bbox_intersects,
    _extract_polygon_px_from_mask,
    _make_void_mask,
    _make_white_bump_mask,
    _map_bbox_to_stitched,
    _map_points_to_stitched,
    _poly_px_to_norm_list,
    _write_yolo_seg_label,
)
from waferYolo_day2_tiling.waferYolo_tile_dataset import (
    _clip_polygon_to_tile,
    _compute_tile_origins,
    _draw_overlay,
    _load_yolo_seg_polygons,
)


def _make_fractal_delam_mask(h: int, w: int, cx: int, cy: int, is_weak: bool, rng: np.random.Generator) -> np.ndarray:
    """基于多频平滑随机场（类 Perlin 分形）生成不规则云团/撕裂边缘分层掩膜。"""
    rad = int(rng.integers(26, 44)) if is_weak else int(rng.integers(34, 58))
    pad = rad + 18
    x0, y0 = max(0, cx - pad), max(0, cy - pad)
    x1, y1 = min(w, cx + pad + 1), min(h, cy + pad + 1)
    rw, rh = x1 - x0, y1 - y0
    if rw < 24 or rh < 24:
        return np.zeros((h, w), dtype=np.uint8)

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    lcx, lcy = float(cx - x0), float(cy - y0)
    ang = float(rng.uniform(0.0, math.pi))
    aspect = float(rng.uniform(0.58, 1.65))
    dx = (xx - lcx) * math.cos(ang) + (yy - lcy) * math.sin(ang)
    dy = -(xx - lcx) * math.sin(ang) + (yy - lcy) * math.cos(ang)
    ell_r = np.hypot(dx / max(10.0, float(rad)), dy / max(10.0, float(rad) * aspect))

    # 3 频段叠加构造分形不规则轮廓
    n1 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (rh, rw)).astype(np.float32), (0, 0), sigmaX=11.0)
    n2 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (rh, rw)).astype(np.float32), (0, 0), sigmaX=5.0)
    n3 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (rh, rw)).astype(np.float32), (0, 0), sigmaX=2.2)
    for arr in (n1, n2, n3):
        sd = float(np.std(arr))
        if sd > 1e-6:
            arr /= sd
    field = (1.0 - ell_r) + 0.34 * n1 + 0.18 * n2 + 0.08 * n3
    roi_bin = (field > 0.08).astype(np.uint8) * 255

    # 只保留最大主连通域并轻微光滑，避免细碎孤岛
    n_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(roi_bin, connectivity=8)
    if n_cc <= 1:
        return np.zeros((h, w), dtype=np.uint8)
    best_k = 1 + int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))
    if int(stats_cc[best_k, cv2.CC_STAT_AREA]) < 320:
        return np.zeros((h, w), dtype=np.uint8)
    clean_roi = ((labels_cc == best_k).astype(np.uint8) * 255)
    k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_roi = cv2.morphologyEx(clean_roi, cv2.MORPH_CLOSE, k_morph)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:y1, x0:x1] = clean_roi
    return mask


def _build_physics_wafer_base(
    size: int,
    rng: np.random.Generator,
    profile: dict[str, Any],
    is_hard_negative: bool,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """构建支持随机芯片网格、倒角同心衍射环、铜框与水耦合微气泡的声学物理晶圆底图。"""
    h = w = size
    cy, cx = h // 2, w // 2
    r = int(round(size * float(profile.get("wafer_radius_ratio", 0.445))))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)

    notch = (yy > cy + r - 20) & (np.abs(xx - cx) < (yy - (cy + r - 20)) * 0.92)
    wafer_mask = (dist <= r) & (~notch)

    img = np.zeros((h, w), dtype=np.float32)
    base_level = float(rng.uniform(80.0, 108.0))
    gx = float(rng.uniform(-13.0, 13.0))
    gy = float(rng.uniform(-12.0, 12.0))
    radial_drop = float(rng.uniform(-8.0, 5.0)) * (dist / max(1.0, float(r))) ** 2
    shading = base_level + gx * (xx - cx) / r + gy * (yy - cy) / r + radial_drop
    img[wafer_mask] = shading[wafer_mask]

    # 1. 随机化芯片与微凸点网格周期（彻底打破固定 104/18 px 版图记忆）
    dp_choices = profile["die_pitch_choices"]
    pitch = int(dp_choices[int(rng.integers(0, len(dp_choices)))])
    bp_lo, bp_hi = profile["bump_pitch_range"]
    bump_pitch = int(rng.integers(bp_lo, bp_hi + 1))
    grid_off_x = int(rng.integers(0, pitch // 3))
    grid_off_y = int(rng.integers(0, pitch // 3))

    street_w = int(rng.integers(4, 7))
    for y0 in range(grid_off_y, h, pitch):
        sl = wafer_mask[y0 : min(h, y0 + street_w), :]
        img[y0 : min(h, y0 + street_w), :][sl] = float(rng.uniform(44.0, 66.0))
    for x0 in range(grid_off_x, w, pitch):
        sl = wafer_mask[:, x0 : min(w, x0 + street_w)]
        img[:, x0 : min(w, x0 + street_w)][sl] = float(rng.uniform(44.0, 66.0))

    die_rects: list[dict[str, Any]] = []
    for iy, y0 in enumerate(range(grid_off_y + street_w + 4, h - 10, pitch)):
        for ix, x0 in enumerate(range(grid_off_x + street_w + 4, w - 10, pitch)):
            y1 = min(h - 2, y0 + pitch - street_w - 8)
            x1 = min(w - 2, x0 + pitch - street_w - 8)
            if y1 - y0 < 48 or x1 - x0 < 48:
                continue
            sub = wafer_mask[y0:y1, x0:x1]
            if float(np.mean(sub)) < 0.85:
                continue
            die_gray = float(rng.uniform(88.0, 118.0))
            img[y0:y1, x0:x1][sub] = die_gray

            die_bumps: list[tuple[int, int]] = []
            bump_r = int(rng.integers(3, 5))
            for by in range(y0 + 14, y1 - 10, bump_pitch):
                for bx in range(x0 + 14, x1 - 10, bump_pitch):
                    if wafer_mask[by, bx] and math.hypot(bx - cx, by - cy) < r * 0.82:
                        cv2.circle(img, (bx, by), bump_r, float(rng.uniform(124.0, 146.0)), -1)
                        die_bumps.append((bx, by))

            rx = x0 + 8 + ((ix * 11 + iy * 7) % max(8, (x1 - x0) // 4))
            ry = y0 + 8 + ((ix * 5 + iy * 13) % max(8, (y1 - y0) // 4))
            if ry + 16 < y1 and rx + 18 < x1 and wafer_mask[ry + 6, rx + 6]:
                cv2.line(img, (rx, ry), (rx + 16, ry), float(rng.uniform(136.0, 154.0)), 2)
                cv2.line(img, (rx, ry), (rx, ry + 14), float(rng.uniform(136.0, 154.0)), 2)

            die_rects.append({
                "ix": ix,
                "iy": iy,
                "bbox": [x0, y0, x1, y1],
                "bumps": die_bumps,
                "dist_center": math.hypot((x0 + x1) * 0.5 - cx, (y0 + y1) * 0.5 - cy),
            })

    distractors: list[dict[str, Any]] = []
    rim_prob_dist = 0.50

    # 2. 晶圆边缘倒角衰减 + 同心衍射环（Edge Bevel Ringing）
    if is_hard_negative or rng.random() < 0.85:
        bevel_inner = r * float(rng.uniform(0.85, 0.90))
        bevel_mask = wafer_mask & (dist >= bevel_inner)
        t_bev = np.clip((dist - bevel_inner) / max(1.0, (r - bevel_inner)), 0.0, 1.0)
        img[bevel_mask] = np.maximum(24.0, img[bevel_mask] * (1.0 - 0.58 * t_bev[bevel_mask]))
        if rng.random() < float(profile.get("bevel_ring_prob", 0.70)):
            ring_amp = float(rng.uniform(10.0, 22.0))
            ring_freq = float(rng.uniform(2.5, 4.5))
            ring_wave = ring_amp * np.sin(2.0 * math.pi * ring_freq * t_bev) * (1.0 - 0.5 * t_bev)
            img[bevel_mask] = np.clip(img[bevel_mask] + ring_wave[bevel_mask], 22.0, 232.0)
            distractors.append({"type": "bevel_diffraction_ring", "bbox": [cx - r, cy - r, cx + r, cy - int(bevel_inner)]})

    # 3. 铜框假分层 + 良性亮铜靶点
    inner_dies = [d for d in die_rects if d["dist_center"] < r * 0.78]
    rng.shuffle(inner_dies)
    n_copper = int(rng.integers(4, 8)) if is_hard_negative else int(rng.integers(2, 4))
    for d in inner_dies[:n_copper]:
        x0, y0, x1, y1 = d["bbox"]
        frame_gray = float(rng.uniform(158.0, 198.0))
        thick = int(rng.integers(4, 8))
        if rng.random() < rim_prob_dist:
            cv2.rectangle(img, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), float(rng.uniform(60.0, 82.0)), thickness=2)
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), frame_gray, thickness=thick)
        pad_sz = min(20, max(10, (x1 - x0) // 4))
        cv2.rectangle(img, (x0 + 3, y0 + 3), (x0 + 3 + pad_sz, y0 + 3 + pad_sz), min(215.0, frame_gray + 8.0), -1)
        distractors.append({"type": "copper_frame_false_delam", "bbox": [x0, y0, x1, y1]})

    n_fid = int(rng.integers(6, 12)) if is_hard_negative else int(rng.integers(3, 6))
    for d in inner_dies[n_copper : n_copper + n_fid]:
        x0, y0, x1, y1 = d["bbox"]
        fx, fy = x0 + 6, y0 + 6
        fr = int(rng.integers(4, 7))
        if wafer_mask[fy, fx]:
            if rng.random() < rim_prob_dist:
                cv2.circle(img, (fx, fy), fr + 2, float(rng.uniform(66.0, 84.0)), -1)
            cv2.circle(img, (fx, fy), fr, float(rng.uniform(148.0, 178.0)), -1)
            distractors.append({"type": "benign_copper_fiducial", "bbox": [fx - fr - 3, fy - fr - 3, fx + fr + 3, fy + fr + 3]})

    # 4. 水耦合微气泡干扰（Water Coupling Micro-Bubbles：高仿空洞圆斑，专门落于切割道/边缘带，不触发死黑熔断）
    b_lo, b_hi = profile.get("water_bubble_count_range", [0, 0])
    n_bubbles = int(rng.integers(b_lo, b_hi + 1)) if b_hi > 0 else 0
    if is_hard_negative and b_hi > 0:
        n_bubbles = max(n_bubbles, int(rng.integers(max(2, b_lo), b_hi + 3)))
    placed_bubbles = 0
    for _ in range(n_bubbles * 15):
        if placed_bubbles >= n_bubbles:
            break
        # 倾向于落在芯片外围水膜区或切割道附近，并具备“超圆暗核亮环 / 高对比水影”特征（区分真实芯片内部空洞）
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_b = float(rng.uniform(r * 0.25, r * 0.80))
        bx = int(round(cx + rad_b * math.cos(ang)))
        by = int(round(cy + rad_b * math.sin(ang)))
        br = int(rng.integers(5, 9))
        bb = [bx - br - 5, by - br - 5, bx + br + 5, by + br + 5]
        if any(_bbox_intersects(bb, d["bbox"], margin=8) for d in distractors):
            continue
        if bx - br - 6 < 0 or bx + br + 6 >= w or by - br - 6 < 0 or by + br + 6 >= h:
            continue
        if not wafer_mask[by, bx]:
            continue
        # 典型水耦合微气泡特征：暗水影中心（灰度 32~56，安全高于 C++ 死黑阈值）+ 清晰亮折射外环（+42~+70）
        cv2.circle(img, (bx, by), br + 2, float(rng.uniform(148.0, 182.0)), 2)
        cv2.circle(img, (bx, by), max(3, br - 1), float(rng.uniform(34.0, 58.0)), -1)
        # 轻微声影拖尾
        cv2.ellipse(img, (bx + 2, by + 2), (br + 2, max(3, br)), 35.0, 0, 180, float(rng.uniform(54.0, 72.0)), 1)
        distractors.append({"type": "water_bubble", "bbox": bb})
        placed_bubbles += 1

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.75)
    img[~wafer_mask] = 0.0
    return img, wafer_mask, die_rects, distractors


def _inject_physics_defects(
    canvas: np.ndarray,
    wafer_mask: np.ndarray,
    die_rects: list[dict[str, Any]],
    distractors: list[dict[str, Any]],
    profile: dict[str, Any],
    rng: np.random.Generator,
    is_hard_negative: bool,
) -> list[dict[str, Any]]:
    if is_hard_negative:
        return []
    h, w = canvas.shape
    cx_w, cy_w = w // 2, h // 2
    r_w = int(round(min(h, w) * float(profile.get("wafer_radius_ratio", 0.445))))
    safe_r = r_w * 0.78

    weak_ratio = float(profile.get("weak_defect_ratio", 0.40))
    sig_lo, sig_hi = profile.get("focal_spot_sigma_range", [1.35, 2.25])
    weak_dg_lo, weak_dg_hi = profile.get("weak_delta_gray_range", [24.0, 44.0])
    fractal_prob = float(profile.get("fractal_delam_prob", 0.75))
    seam_ys = [340, 640, 940]

    forbidden_bboxes = [d["bbox"] for d in distractors]
    placed_bboxes: list[list[float]] = []
    annotations: list[dict[str, Any]] = []

    n_delam = int(rng.integers(2, 4))
    n_void = int(rng.integers(3, 5))
    n_wb = int(rng.integers(2, 4))
    plan = [(1, True)] + [(1, False)] * (n_delam - 1) + [(0, True)] + [(0, False)] * (n_void - 1) + [(2, False)] * n_wb

    safe_dies = [
        d for d in die_rects
        if d["dist_center"] < safe_r - 36
        and not any(_bbox_intersects(d["bbox"], fb, margin=12) for fb in forbidden_bboxes)
    ]

    for cls_id, want_cross_seam in plan:
        is_weak = bool(rng.random() < weak_ratio)
        focal_sigma = float(rng.uniform(sig_lo, sig_hi))
        dark_rim = float(rng.uniform(6.0, 20.0)) if (rng.random() < 0.50) else 0.0

        for _ in range(100):
            if cls_id in (0, 1):
                if want_cross_seam:
                    sy = int(seam_ys[int(rng.integers(0, len(seam_ys)))])
                    max_dx = math.sqrt(max(100.0, (safe_r - 74.0) ** 2 - (sy - cy_w) ** 2))
                    px = int(round(cx_w + float(rng.uniform(-max_dx, max_dx))))
                    py = int(round(sy + float(rng.uniform(-10.0, 10.0))))
                else:
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    rad = float(rng.uniform(28.0, safe_r - (76.0 if cls_id == 1 else 34.0)))
                    px = int(round(cx_w + rad * math.cos(ang)))
                    py = int(round(cy_w + rad * math.sin(ang)))

                if cls_id == 1:
                    if rng.random() < fractal_prob:
                        cand_mask = _make_fractal_delam_mask(h, w, px, py, is_weak=is_weak, rng=rng)
                    else:
                        from waferYolo_day1_data.waferYolo_gen_synth import _make_delam_mask
                        cand_mask = _make_delam_mask(h, w, px, py, is_weak=is_weak, rng=rng)
                    delta_g = float(rng.uniform(weak_dg_lo + 6.0, weak_dg_hi + 12.0)) if is_weak else float(rng.uniform(60.0, 124.0))
                    tex_std = 5.5
                else:
                    cand_mask = _make_void_mask(h, w, px, py, is_weak=is_weak, rng=rng)
                    delta_g = float(rng.uniform(weak_dg_lo, weak_dg_hi)) if is_weak else float(rng.uniform(48.0, 116.0))
                    tex_std = 3.2
            else:
                if not safe_dies:
                    break
                d_choice = safe_dies[int(rng.integers(0, len(safe_dies)))]
                if not d_choice["bumps"]:
                    continue
                bx, by = d_choice["bumps"][int(rng.integers(0, len(d_choice["bumps"])))]
                cand_mask = _make_white_bump_mask(h, w, bx, by, rng=rng)
                delta_g = float(rng.uniform(weak_dg_lo + 10.0, weak_dg_hi + 12.0)) if is_weak else float(rng.uniform(60.0, 116.0))
                tex_std = 2.0

            ys, xs = np.nonzero(cand_mask)
            if len(xs) < 40:
                continue
            cand_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            corners = [
                (cand_bbox[0], cand_bbox[1]), (cand_bbox[2], cand_bbox[1]),
                (cand_bbox[0], cand_bbox[3]), (cand_bbox[2], cand_bbox[3]),
            ]
            if any(math.hypot(cx0 - cx_w, cy0 - cy_w) > safe_r for cx0, cy0 in corners):
                continue
            if any(_bbox_intersects(cand_bbox, fb, margin=12) for fb in forbidden_bboxes):
                continue
            if any(_bbox_intersects(cand_bbox, pb, margin=16) for pb in placed_bboxes):
                continue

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


def _apply_acoustic_psf_and_4ch_degrade(
    full_float: np.ndarray,
    wafer_mask: np.ndarray,
    profile: dict[str, Any],
    rng: np.random.Generator,
    is_hard_negative: bool,
) -> tuple[list[np.ndarray], list[tuple[int, int]], dict[str, Any]]:
    """施加聚焦声束离焦 PSF（可选微弱旁瓣振铃）+ 4 路乘性空间相关散斑 + 增益/斜坡/锯齿退化。"""
    work = full_float.copy()
    psf_lo, psf_hi = profile.get("psf_sigma_range", [0.4, 1.1])
    psf_sigma = float(rng.uniform(psf_lo, psf_hi))
    if psf_sigma > 0.35:
        blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=psf_sigma, sigmaY=psf_sigma)
        # 轻度声束旁瓣衍射振铃（仅在离焦场景低幅叠加）
        ring_k = float(profile.get("psf_ringing_strength", 0.0))
        if ring_k > 0.0:
            wide_blur = cv2.GaussianBlur(work, (0, 0), sigmaX=psf_sigma * 2.1, sigmaY=psf_sigma * 2.1)
            work = blurred + ring_k * (blurred - wide_blur)
        else:
            work = blurred
        work[~wafer_mask] = 0.0

    h, w = work.shape
    ov = 80
    ch_h = (h + 3 * ov) // 4  # 380
    step_y = ch_h - ov        # 300
    g_lo, g_hi = profile.get("gain_range", [0.80, 1.20])
    b_lo, b_hi = profile.get("bias_range", [-6.0, 6.0])
    slope_max = float(profile.get("shading_slope_max", 0.07))
    cv_lo, cv_hi = profile.get("mult_speckle_cv_range", [0.04, 0.10])
    grain_lo, grain_hi = profile.get("speckle_grain_sigma_range", [1.0, 1.8])
    fine_lo, fine_hi = profile.get("fine_noise_range", [1.2, 3.8])

    pad = 24
    padded_img = np.pad(work, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    padded_msk = np.pad(wafer_mask.astype(np.uint8), ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    channels_u8: list[np.ndarray] = []
    src_origins: list[tuple[int, int]] = []
    ch_meta: list[dict[str, Any]] = []

    for i in range(4):
        src_x = 0 if i == 0 else int(rng.integers(-4, 5))
        src_y = 0 if i == 0 else i * step_y + int(rng.integers(-3, 4))
        src_origins.append((src_x, src_y))

        ch = padded_img[pad + src_y : pad + src_y + ch_h, pad + src_x : pad + src_x + w].copy()
        msk = padded_msk[pad + src_y : pad + src_y + ch_h, pad + src_x : pad + src_x + w] > 0

        if i == 1:
            gain, bias, slope = 1.0, 0.0, 0.0
        else:
            gain = float(rng.uniform(g_lo, g_hi))
            bias = float(rng.uniform(b_lo, b_hi))
            slope = float(rng.uniform(-slope_max, slope_max))

        ch[msk] = ch[msk] * gain * np.broadcast_to(1.0 + slope * x_norm, ch.shape)[msk] + bias

        # 乘性空间相关超声散斑（核心物理升维：亮区噪点强、暗区噪点弱、带焦斑颗粒相关性）
        sp_cv = float(rng.uniform(cv_lo, cv_hi)) * (1.10 if is_hard_negative else 1.0)
        grain_sig = float(rng.uniform(grain_lo, grain_hi))
        raw_n = rng.normal(0.0, 1.0, size=ch.shape).astype(np.float32)
        corr_n = cv2.GaussianBlur(raw_n, (0, 0), sigmaX=grain_sig, sigmaY=grain_sig)
        corr_sd = float(np.std(corr_n))
        if corr_sd > 1e-6:
            corr_n /= corr_sd
        fine_n = rng.normal(0.0, float(rng.uniform(fine_lo, fine_hi)), size=ch.shape).astype(np.float32)

        ch[msk] = np.clip(ch[msk] * (1.0 + sp_cv * corr_n[msk]) + fine_n[msk], 12.0, 242.0)
        ch[~msk] = 0.0

        odd_shift = int(rng.choice([-2, -1, 0, 1, 2]))
        if odd_shift != 0:
            ch[1::2, :] = np.roll(ch[1::2, :], shift=odd_shift, axis=1)

        channels_u8.append(np.clip(np.round(ch), 0, 255).astype(np.uint8))
        ch_meta.append({
            "ch": i,
            "src_origin_xy": [src_x, src_y],
            "gain": round(gain, 4),
            "bias": round(bias, 3),
            "shading_slope": round(slope, 4),
            "mult_speckle_cv": round(sp_cv, 4),
            "speckle_grain_sigma": round(grain_sig, 3),
            "odd_row_zigzag_px": odd_shift,
        })

    return channels_u8, src_origins, {"psf_sigma": round(psf_sigma, 3), "channels": ch_meta}


# 预设物理域配置：训练域（宽域随机化）vs 4 大 OOD 盲测压力工况
TRAIN_PHYSICS_PROFILE: dict[str, Any] = {
    "scenario": "phys_dr_train",
    "die_pitch_choices": [82, 90, 98, 104, 112, 122],
    "bump_pitch_range": [15, 21],
    "psf_sigma_range": [0.45, 1.45],
    "psf_ringing_strength": 0.08,
    "mult_speckle_cv_range": [0.035, 0.095],
    "speckle_grain_sigma_range": [1.0, 1.75],
    "fine_noise_range": [1.2, 3.6],
    "gain_range": [0.76, 1.24],
    "bias_range": [-7.0, 7.0],
    "shading_slope_max": 0.08,
    "water_bubble_count_range": [2, 5],
    "bevel_ring_prob": 0.75,
    "fractal_delam_prob": 0.75,
    "weak_defect_ratio": 0.42,
    "weak_delta_gray_range": [24.0, 44.0],
    "focal_spot_sigma_range": [1.35, 2.20],
}

OOD_STRESS_PROFILES: list[tuple[str, int, int, dict[str, Any]]] = [
    # (scenario_name, n_pos, n_hn, profile_dict) -> 总计 110 pos + 50 hn = 160 wafers
    ("ood_defocus_psf", 28, 12, {
        "scenario": "ood_defocus_psf",
        "die_pitch_choices": [92, 104, 116],
        "bump_pitch_range": [16, 20],
        "psf_sigma_range": [1.45, 2.15],
        "psf_ringing_strength": 0.14,
        "mult_speckle_cv_range": [0.04, 0.08],
        "speckle_grain_sigma_range": [1.1, 1.6],
        "fine_noise_range": [1.2, 3.2],
        "gain_range": [0.82, 1.18],
        "bias_range": [-5.5, 5.5],
        "shading_slope_max": 0.06,
        "water_bubble_count_range": [1, 3],
        "bevel_ring_prob": 0.65,
        "fractal_delam_prob": 0.75,
        "weak_defect_ratio": 0.42,
        "weak_delta_gray_range": [24.0, 42.0],
        "focal_spot_sigma_range": [1.75, 2.55],
    }),
    ("ood_heavy_mult_speckle", 27, 12, {
        "scenario": "ood_heavy_mult_speckle",
        "die_pitch_choices": [94, 104, 114],
        "bump_pitch_range": [16, 20],
        "psf_sigma_range": [0.55, 1.15],
        "psf_ringing_strength": 0.05,
        "mult_speckle_cv_range": [0.095, 0.145],
        "speckle_grain_sigma_range": [1.55, 2.25],
        "fine_noise_range": [2.2, 4.4],
        "gain_range": [0.80, 1.20],
        "bias_range": [-6.0, 6.0],
        "shading_slope_max": 0.07,
        "water_bubble_count_range": [1, 3],
        "bevel_ring_prob": 0.65,
        "fractal_delam_prob": 0.75,
        "weak_defect_ratio": 0.40,
        "weak_delta_gray_range": [26.0, 44.0],
        "focal_spot_sigma_range": [1.35, 2.05],
    }),
    ("ood_unseen_layout_bubbles", 28, 14, {
        "scenario": "ood_unseen_layout_bubbles",
        "die_pitch_choices": [76, 80, 126, 132],  # 严格超出常规 104 的陌生芯片网格
        "bump_pitch_range": [14, 22],
        "psf_sigma_range": [0.60, 1.25],
        "psf_ringing_strength": 0.08,
        "mult_speckle_cv_range": [0.045, 0.09],
        "speckle_grain_sigma_range": [1.1, 1.7],
        "fine_noise_range": [1.5, 3.5],
        "gain_range": [0.80, 1.20],
        "bias_range": [-6.0, 6.0],
        "shading_slope_max": 0.07,
        "water_bubble_count_range": [4, 7],       # 高密度水耦合微气泡干扰
        "bevel_ring_prob": 0.95,
        "fractal_delam_prob": 0.85,
        "weak_defect_ratio": 0.40,
        "weak_delta_gray_range": [24.0, 44.0],
        "focal_spot_sigma_range": [1.35, 2.10],
    }),
    ("ood_extreme_gain_drift", 27, 12, {
        "scenario": "ood_extreme_gain_drift",
        "die_pitch_choices": [88, 104, 120],
        "bump_pitch_range": [15, 21],
        "psf_sigma_range": [0.65, 1.30],
        "psf_ringing_strength": 0.06,
        "mult_speckle_cv_range": [0.05, 0.095],
        "speckle_grain_sigma_range": [1.1, 1.7],
        "fine_noise_range": [1.4, 3.6],
        "gain_range": [0.68, 1.32],               # 极端跨通道探头增益漂移
        "bias_range": [-9.5, 9.5],
        "shading_slope_max": 0.11,
        "water_bubble_count_range": [2, 4],
        "bevel_ring_prob": 0.75,
        "fractal_delam_prob": 0.75,
        "weak_defect_ratio": 0.45,
        "weak_delta_gray_range": [22.0, 40.0],    # 更暗的弱缺陷极限挑战
        "focal_spot_sigma_range": [1.40, 2.15],
    }),
]


def generate_physics_wafer_batch(
    out_dir: Path,
    wafer_specs: list[tuple[str, bool, dict[str, Any]]],
    seed: int,
    track_name: str,
    bridge: WaferPreprocessCTypesBridge,
) -> dict[str, Any]:
    """批量生成声学物理正演 4 路拼接晶圆并写出符合 waferYolo_day1_manifest_v2 契约的清单。"""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    seam_ys = [340, 640, 940]
    image_records: list[dict[str, Any]] = []
    cls_counts = {0: 0, 1: 0, 2: 0}
    weak_total, seam_total = 0, 0
    scenario_counts: dict[str, dict[str, int]] = {}
    t_start = time.perf_counter()

    for idx, (wid, is_hn, prof) in enumerate(wafer_specs):
        sc_name = prof["scenario"]
        scenario_counts.setdefault(sc_name, {"pos": 0, "hn": 0})
        scenario_counts[sc_name]["hn" if is_hn else "pos"] += 1

        # 如偶发极端散斑触发 C++ 2004 SNR 硬熔断，自动微调重试保证 100% 有效入库
        stitched_u8 = None
        diag = None
        final_anns = None
        final_distractors = None
        phys_meta = None
        src_origins = None

        for retry in range(4):
            base_img, wafer_mask, die_rects, distractors = _build_physics_wafer_base(1280, rng, prof, is_hn)
            raw_anns = _inject_physics_defects(base_img, wafer_mask, die_rects, distractors, prof, rng, is_hn)
            use_prof = prof if retry == 0 else {**prof, "mult_speckle_cv_range": [0.05, 0.09], "gain_range": [0.76, 1.24]}
            ch_u8_list, src_origins, phys_meta = _apply_acoustic_psf_and_4ch_degrade(base_img, wafer_mask, use_prof, rng, is_hn)
            try:
                stitched_u8, diag = bridge.run_channels_arrays(ch_u8_list)
                final_anns, final_distractors = raw_anns, distractors
                break
            except RuntimeError:
                if retry == 3:
                    raise

        assert stitched_u8 is not None and diag is not None and final_anns is not None and final_distractors is not None and src_origins is not None
        out_h, out_w = stitched_u8.shape
        gposes = diag["global_poses"]
        s1_shifts = diag["stage1_shifts"]

        mapped_anns: list[dict[str, Any]] = []
        for ann in final_anns:
            pts_st = _map_points_to_stitched(ann["polygon_px_raw"], src_origins, gposes, s1_shifts, seam_ys)
            bbox_st = _map_bbox_to_stitched(ann["bbox_px_raw"], src_origins, gposes, s1_shifts, seam_ys, out_w, out_h)
            poly_norm = _poly_px_to_norm_list(pts_st, out_w, out_h)
            cid = int(ann["class_id"])
            cls_counts[cid] += 1
            if ann["is_weak_defect"]:
                weak_total += 1
            if ann["is_cross_seam"]:
                seam_total += 1
            mapped_anns.append({
                "class_id": cid,
                "class_name": ann["class_name"],
                "bbox_px": [round(v, 2) for v in bbox_st],
                "area_px": ann["area_px_raw"],
                "delta_gray": ann["delta_gray"],
                "dark_rim_strength": ann["dark_rim_strength"],
                "is_weak_defect": ann["is_weak_defect"],
                "is_cross_seam": ann["is_cross_seam"],
                "polygon_norm": poly_norm,
            })

        img_p = out_dir / "images" / f"{wid}.png"
        lbl_p = out_dir / "labels" / f"{wid}.txt"
        imwrite_png(img_p, stitched_u8)
        _write_yolo_seg_label(lbl_p, mapped_anns)

        mapped_dists = []
        for d in final_distractors:
            mb = _map_bbox_to_stitched(d["bbox"], src_origins, gposes, s1_shifts, seam_ys, out_w, out_h)
            mapped_dists.append({"type": d["type"], "bbox": mb})

        image_records.append({
            "wafer_id": wid,
            "scenario": sc_name,
            "source_mode": "physics_dr_4ch_ctypes",
            "image_relpath": f"images/{wid}.png",
            "label_relpath": f"labels/{wid}.txt",
            "width": out_w,
            "height": out_h,
            "is_hard_negative": is_hn,
            "hard_negative_types": sorted({d["type"] for d in mapped_dists}),
            "distractors": mapped_dists,
            "num_defects": len(mapped_anns),
            "weak_defect_count": sum(1 for a in mapped_anns if a["is_weak_defect"]),
            "cross_seam_defect_count": sum(1 for a in mapped_anns if a["is_cross_seam"]),
            "defects_by_class": {str(c): sum(1 for a in mapped_anns if a["class_id"] == c) for c in (0, 1, 2)},
            "defect_details": [{k: v for k, v in a.items() if k != "polygon_norm"} for a in mapped_anns],
            "four_channel_physics": phys_meta,
            "cpp_preprocess": {
                "used_cpp_bridge": True,
                "backend": "ctypes_dll_v2",
                "used_4ch_stitching": True,
                "status_code": diag["status_code"],
                "status_name": diag["status_name"],
                "elapsed_ms": diag["wall_elapsed_ms"],
            },
            "image_sha256": compute_file_sha256(img_p),
        })
        if (idx + 1) % 32 == 0 or (idx + 1) == len(wafer_specs):
            print(f"  [{track_name}] 已生成 {idx + 1}/{len(wafer_specs)} 片 (累计耗时 {time.perf_counter() - t_start:.1f}s)")

    manifest = {
        "schema": "waferYolo_day1_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track_name,
        "input_mode": "physics_dr_4ch_ctypes",
        "pixel_size_um": 6.0,
        "nominal_image_size": 1280,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "preprocess_exe_path": str(DEFAULT_V25_EXE),
        "preprocess_yaml_path": str(DEFAULT_V25_YAML),
        "preprocess_yaml_sha256": bridge.preprocess_yaml_sha256,
        "l1_pixel_sha256": bridge.l1_pixel_sha256,
        "l2_alert_sha256": bridge.l2_alert_sha256,
        "l1_snapshot": bridge.yaml_fp.l1_params,
        "l2_snapshot": bridge.yaml_fp.l2_params,
        "summary": {
            "total_images": len(image_records),
            "positive_images": sum(1 for r in image_records if not r["is_hard_negative"]),
            "hard_negative_images": sum(1 for r in image_records if r["is_hard_negative"]),
            "hard_negative_ratio": round(sum(1 for r in image_records if r["is_hard_negative"]) / max(1, len(image_records)), 4),
            "class_instance_counts": {CLASS_NAMES[c]: cls_counts[c] for c in (0, 1, 2)},
            "total_defects": sum(cls_counts.values()),
            "weak_defects": weak_total,
            "cross_seam_defects": seam_total,
            "scenarios": scenario_counts,
            "avg_cpp_4ch_elapsed_ms": round(float(np.mean([r["cpp_preprocess"]["elapsed_ms"] for r in image_records])), 2),
        },
        "images": image_records,
    }
    assert_contract(manifest, "waferYolo_day1_manifest_v2")
    save_json(out_dir / "manifest.json", manifest)
    return manifest


def tile_records_into_day2_dir(
    out_day2_dir: Path,
    track_name: str,
    train_sources: list[tuple[Path, dict[str, Any]]],
    val_sources: list[tuple[Path, dict[str, Any]]],
    lineage_manifest: dict[str, Any],
    tile_size: int = 640,
    overlap_px: int = 128,
) -> dict[str, Any]:
    """将指定 (day1_dir, image_record) 列表切块写入符合 waferYolo_day2_manifest_v2 契约的实验轨目录。"""
    if out_day2_dir.exists():
        shutil.rmtree(out_day2_dir)
    for sp in ("train", "val"):
        (out_day2_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_day2_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
    (out_day2_dir / "overlays").mkdir(parents=True, exist_ok=True)

    wafer_geoms: dict[str, dict[str, Any]] = {}
    tiles_meta: list[dict[str, Any]] = []
    train_wids, val_wids = [], []
    ov_saved = 0

    for split_name, items in (("train", train_sources), ("val", val_sources)):
        for src_d1_dir, rec in items:
            wid = rec["wafer_id"]
            (train_wids if split_name == "train" else val_wids).append(wid)

            img_p = src_d1_dir / rec["image_relpath"]
            lbl_p = src_d1_dir / rec["label_relpath"]
            raw_u8 = cv2.imdecode(np.fromfile(str(img_p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            h_full, w_full = raw_u8.shape
            polys = _load_yolo_seg_polygons(lbl_p, w_full, h_full)
            ddetails = rec.get("defect_details", [])

            gt_union = np.zeros((h_full, w_full), dtype=np.uint8)
            for _, pts in polys:
                cv2.fillPoly(gt_union, [np.round(pts).astype(np.int32)], 1)

            wafer_geoms[wid] = {
                "wafer_id": wid,
                "split": split_name,
                "scenario": rec.get("scenario", "v2_baseline_in_domain"),
                "width": w_full,
                "height": h_full,
                "is_hard_negative": bool(rec.get("is_hard_negative", False)),
                "image_relpath_day1": str(img_p.resolve()),
                "label_relpath_day1": str(lbl_p.resolve()),
                "wafer_active_px": int(np.count_nonzero(raw_u8 > 5)),
                "gt_wafer_defect_area_px": int(np.count_nonzero(gt_union)),
                "gt_num_defects": len(polys),
                "weak_defect_count": int(rec.get("weak_defect_count", 0)),
                "cross_seam_defect_count": int(rec.get("cross_seam_defect_count", 0)),
                "distractors": rec.get("distractors", []),
            }

            xs = _compute_tile_origins(w_full, tile_size, overlap_px)
            ys = _compute_tile_origins(h_full, tile_size, overlap_px)
            for ri, ty0 in enumerate(ys):
                for ci, tx0 in enumerate(xs):
                    tile_id = f"{wid}_r{ri}c{ci}_x{tx0}_y{ty0}"
                    tile_img = raw_u8[ty0 : ty0 + tile_size, tx0 : tx0 + tile_size]
                    tile_labels = []
                    inst_tags = []
                    for pidx, (cid, pts_px) in enumerate(polys):
                        clipped = _clip_polygon_to_tile(pts_px, tx0, ty0, tile_size, min_visible_ratio=0.30, min_area_px=24)
                        if clipped is None:
                            continue
                        dmeta = ddetails[pidx] if pidx < len(ddetails) else {}
                        tag_info = {
                            "class_id": cid,
                            "is_weak_defect": bool(dmeta.get("is_weak_defect", False)),
                            "is_cross_seam": bool(dmeta.get("is_cross_seam", False)),
                        }
                        tile_labels.append((cid, clipped, tag_info))
                        inst_tags.append(tag_info)

                    imwrite_png(out_day2_dir / "images" / split_name / f"{tile_id}.png", tile_img)
                    lbl_txt = "\n".join(f"{cid} " + " ".join(f"{v:.6f}" for v in coords) for cid, coords, _ in tile_labels)
                    (out_day2_dir / "labels" / split_name / f"{tile_id}.txt").write_text(
                        (lbl_txt + "\n") if lbl_txt else "", encoding="utf-8", newline="\n"
                    )
                    if ov_saved < 16 and tile_labels and (ri == 1 and ci == 1):
                        vis = _draw_overlay(tile_img, tile_labels, f"{track_name} | {rec.get('scenario','in')} | {tile_id}")
                        imwrite_png(out_day2_dir / "overlays" / f"{ov_saved:02d}_{tile_id}.png", vis)
                        ov_saved += 1

                    tiles_meta.append({
                        "tile_id": tile_id,
                        "wafer_id": wid,
                        "split": split_name,
                        "scenario": rec.get("scenario", "v2_baseline_in_domain"),
                        "origin_xy": [tx0, ty0],
                        "is_empty": len(tile_labels) == 0,
                        "num_instances": len(tile_labels),
                        "instance_tags": inst_tags,
                    })

    ds_yaml_p = out_day2_dir / "waferYolo_dataset.yaml"
    save_yaml(
        ds_yaml_p,
        {
            "path": str(out_day2_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "nc": 3,
            "names": {0: "void", 1: "delam", 2: "white_bump"},
        },
    )

    lineage = extract_yaml_lineage(lineage_manifest)
    d2_manifest = {
        "schema": "waferYolo_day2_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track_name,
        "upstream_day1_dir": str(out_day2_dir.resolve()),
        "pixel_size_um": 6.0,
        **lineage,
        "tile_size": tile_size,
        "overlap_px": overlap_px,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "dataset_yaml_relpath": "waferYolo_dataset.yaml",
        "train_wafers": train_wids,
        "val_wafers": val_wids,
        "wafer_geometries": wafer_geoms,
        "tiles": tiles_meta,
    }
    assert_contract(d2_manifest, "waferYolo_day2_manifest_v2")
    save_json(out_day2_dir / "manifest.json", d2_manifest)
    return d2_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P1 声学物理正演训练集（64片）+ 160片 OOD 盲测压力集生成器")
    parser.add_argument("--n-phys-train", type=int, default=64, help="新增宽域物理随机化训练晶圆数（默认 64）")
    parser.add_argument("--seed-train", type=int, default=20265555)
    parser.add_argument("--seed-ood", type=int, default=20269999)
    args = parser.parse_args(argv)

    bridge = WaferPreprocessCTypesBridge(dll_path=DEFAULT_V25_DLL, yaml_path=DEFAULT_V25_YAML)
    print(f"[P1 Synth] 已加载零拷贝 CTypes DLL (ABI v{bridge.abi_version}) | L1_sha={bridge.l1_pixel_sha256[:12]}")

    # 1. 生成 64 片宽域物理随机化训练集（48 缺陷 + 16 纯硬负 = 25% 硬负）
    n_tr = int(args.n_phys_train)
    train_specs = [
        (f"phys_tr_{i:03d}", (i % 4 == 3), TRAIN_PHYSICS_PROFILE)
        for i in range(n_tr)
    ]
    d1_phys_dir = _DAY1_DIR / "out" / "exp_p1_phys"
    print(f"[P1 1/4] 生成 {n_tr} 片宽域物理随机化训练晶圆 -> {d1_phys_dir}")
    m_phys_tr = generate_physics_wafer_batch(d1_phys_dir, train_specs, seed=args.seed_train, track_name="exp_p1_phys", bridge=bridge)

    # 2. 生成 160 片 4 大极端工况 OOD 盲测压力集（110 缺陷 + 50 纯良品硬负）
    ood_specs: list[tuple[str, bool, dict[str, Any]]] = []
    oid = 0
    for sc_name, n_pos, n_hn, prof in OOD_STRESS_PROFILES:
        for _ in range(n_pos):
            ood_specs.append((f"ood_{oid:03d}", False, prof))
            oid += 1
        for _ in range(n_hn):
            ood_specs.append((f"ood_{oid:03d}", True, prof))
            oid += 1
    d1_ood_dir = _DAY1_DIR / "out" / "exp_p1_ood_stress"
    print(f"[P1 2/4] 生成 {len(ood_specs)} 片 4 大极端工况 OOD 盲测压力集 -> {d1_ood_dir}")
    m_ood = generate_physics_wafer_batch(d1_ood_dir, ood_specs, seed=args.seed_ood, track_name="exp_p1_ood_stress", bridge=bridge)

    # 3. 切块构建 exp_p1_phys 训练集（原 v2 39 片 train + 64 片新物理 train = 103 片；val 严格沿用原 v2 9 片 val 零泄漏）
    v2_d1_base = _DAY1_DIR / "out" / "baseline"
    v2_d2_base = _PROJECT_ROOT / "waferYolo_day2_tiling" / "out" / "baseline"
    m_v2_d1 = load_json(v2_d1_base / "manifest.json")
    m_v2_d2 = load_json(v2_d2_base / "manifest.json")
    v2_tr_set = set(m_v2_d2["train_wafers"])
    v2_va_set = set(m_v2_d2["val_wafers"])

    train_sources = [(v2_d1_base, r) for r in m_v2_d1["images"] if r["wafer_id"] in v2_tr_set] + [
        (d1_phys_dir, r) for r in m_phys_tr["images"]
    ]
    val_sources = [(v2_d1_base, r) for r in m_v2_d1["images"] if r["wafer_id"] in v2_va_set]

    d2_phys_dir = _PROJECT_ROOT / "waferYolo_day2_tiling" / "out" / "exp_p1_phys"
    print(f"[P1 3/4] 切块合并 exp_p1_phys（train={len(train_sources)}片, val={len(val_sources)}片）-> {d2_phys_dir}")
    tile_records_into_day2_dir(d2_phys_dir, "exp_p1_phys", train_sources, val_sources, m_phys_tr)

    # 4. 切块构建 160 片 OOD 盲测压力集（全部进 val 供独立盲测，train 仅占 1 片占位不用于训练）
    ood_all_sources = [(d1_ood_dir, r) for r in m_ood["images"]]
    d2_ood_dir = _PROJECT_ROOT / "waferYolo_day2_tiling" / "out" / "exp_p1_ood_stress"
    print(f"[P1 4/4] 切块 160 片 OOD 盲测压力集（1,440 切块）-> {d2_ood_dir}")
    tile_records_into_day2_dir(d2_ood_dir, "exp_p1_ood_stress", [], ood_all_sources, m_ood)

    print(
        f"[PASS] P1 声学物理数据与 160 片 OOD 盲测集构建完成 | "
        f"phys_train={m_phys_tr['summary']['total_images']}片({m_phys_tr['summary']['total_defects']}缺陷) | "
        f"ood_stress={m_ood['summary']['total_images']}片({m_ood['summary']['total_defects']}缺陷, {m_ood['summary']['hard_negative_images']}纯良品)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
