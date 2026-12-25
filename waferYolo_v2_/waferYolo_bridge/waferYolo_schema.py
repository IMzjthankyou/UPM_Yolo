# -*- coding: utf-8 -*-
"""
waferYolo_schema.py — 上下游模块统一数据契约定义与强校验器（v2）

作用：
- 消除模块间隐式字段假设（防止上游改字段、下游静默错位或 KeyError）
- 为 Day 1 ~ Day 5 的 manifest.json、model_meta.json、triage_policy.json 定义清晰必填字段与类型约束
"""

from __future__ import annotations

from typing import Any

REQUIRED_FIELDS: dict[str, list[str]] = {
    "waferYolo_day1_manifest_v2": [
        "schema",
        "track",
        "input_mode",
        "pixel_size_um",
        "classes",
        "preprocess_exe_path",
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "l1_pixel_sha256",
        "l2_alert_sha256",
        "l1_snapshot",
        "l2_snapshot",
        "summary",
        "images",
    ],
    "waferYolo_day2_manifest_v2": [
        "schema",
        "track",
        "upstream_day1_dir",
        "pixel_size_um",
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "l1_pixel_sha256",
        "l2_alert_sha256",
        "tile_size",
        "overlap_px",
        "dataset_yaml_relpath",
        "train_wafers",
        "val_wafers",
        "wafer_geometries",
        "tiles",
    ],
    "waferYolo_day3_manifest_v2": [
        "schema",
        "track",
        "upstream_day2_dir",
        "pixel_size_um",
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "l1_pixel_sha256",
        "l2_alert_sha256",
        "locked_augmentations",
        "preprocess_perturbation",
        "models",
        "val_eval_at_015",
    ],
    "waferYolo_day4_manifest_v2": [
        "schema",
        "track",
        "upstream_day3_dir",
        "upstream_day2_dir",
        "pixel_size_um",
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "l1_pixel_sha256",
        "l2_alert_sha256",
        "conf_thresholds",
        "models_evaluated",
        "threshold_sweep_csv",
        "compare_models_csv",
        "recommended_thresholds_json",
        "triage_policy_json",
        "error_book",
    ],
    "waferYolo_model_meta_v2": [
        "schema",
        "track",
        "pixel_size_um",
        "imgsz",
        "default_conf",
        "default_iou_nms",
        "classes",
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "l1_pixel_sha256",
        "l2_alert_sha256",
        "l1_snapshot",
        "l2_snapshot",
        "baseline_input_stats",
        "models",
    ],
    "waferYolo_day5_manifest_v2": [
        "schema",
        "track",
        "upstream_day3_dir",
        "upstream_day4_dir",
        "upstream_day2_dir",
        "pixel_size_um",
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "l1_pixel_sha256",
        "l2_alert_sha256",
        "model_meta_json",
        "quant_report_csv",
        "wafer_level_report_csv",
        "onnx_vs_pt_json",
        "parity_summary",
    ],
}


def validate_contract(payload: dict[str, Any], expected_schema: str) -> list[str]:
    """校验数据契约是否匹配期望 schema 且全部核心字段存在且非空，返回错误列表。"""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return [f"契约载荷不是 JSON 对象（期望 {expected_schema}）"]
    got_schema = payload.get("schema")
    if got_schema != expected_schema:
        errors.append(f"契约版本不匹配: got={got_schema!r}, expected={expected_schema!r}")
    for field in REQUIRED_FIELDS.get(expected_schema, []):
        if field not in payload:
            errors.append(f"契约 {expected_schema} 缺少必需字段: {field}")
        elif payload[field] is None:
            errors.append(f"契约 {expected_schema} 字段 {field} 为 None")
    return errors


def assert_contract(payload: dict[str, Any], expected_schema: str) -> None:
    """严格断言契约有效，不通过立即抛 ValueError。"""
    errs = validate_contract(payload, expected_schema)
    if errs:
        raise ValueError(f"[上下游契约校验失败 | {expected_schema}] " + "; ".join(errs))


def extract_yaml_lineage(manifest: dict[str, Any]) -> dict[str, Any]:
    """统一提取可向下游无损透传的分级 YAML 指纹血缘字典。"""
    return {
        "preprocess_exe_path": manifest["preprocess_exe_path"],
        "preprocess_yaml_path": manifest["preprocess_yaml_path"],
        "preprocess_yaml_sha256": manifest["preprocess_yaml_sha256"],
        "l1_pixel_sha256": manifest["l1_pixel_sha256"],
        "l2_alert_sha256": manifest["l2_alert_sha256"],
        "l1_snapshot": manifest.get("l1_snapshot", {}),
        "l2_snapshot": manifest.get("l2_snapshot", {}),
    }


class PixelScaleMismatchError(ValueError):
    """当 YOLO 配置的 pixel_size_um 与 C++ wafer_preprocess.yaml 步距不一致且未授权覆盖时抛出。"""


def validate_pixel_size_ssot(
    pixel_size_um: float,
    l1_snapshot: dict[str, Any],
    allow_override: bool = False,
    override_reason: str | None = None,
    tol_um: float = 1e-6,
) -> dict[str, Any]:
    """
    物理标定尺距单一信源（SSOT）强校验（P0 工程防呆）：
    - 产线默认模式（allow_override=False）：强制 pixel_size_um == stepX_um == stepY_um，
      一旦失配立即抛 PixelScaleMismatchError 熔断，杜绝“10 µm 机台按 6 µm 算面积”的系统误差。
    - 仿真显式覆盖模式（allow_override=True）：必须提供非空 override_reason，返回可审计黄牌记录。
    """
    px = float(pixel_size_um)
    step_x = float(l1_snapshot.get("stepX_um", px))
    step_y = float(l1_snapshot.get("stepY_um", px))
    isotropic = abs(step_x - step_y) <= tol_um
    matched = isotropic and abs(px - step_x) <= tol_um

    audit: dict[str, Any] = {
        "status": "SSOT_EXACT_MATCH" if matched else "SSOT_MISMATCH",
        "yolo_pixel_size_um": px,
        "yaml_step_x_um": step_x,
        "yaml_step_y_um": step_y,
        "area_scale_ratio_vs_yaml": round((px * px) / max(1e-9, step_x * step_y), 6),
        "allow_override": bool(allow_override),
        "override_reason": override_reason or "",
    }
    if matched:
        return audit

    if allow_override:
        if not override_reason or not str(override_reason).strip():
            raise PixelScaleMismatchError(
                f"[SSOT标定熔断] allow_override=True 时必须填写非空 override_reason "
                f"(yolo={px} um/px vs yaml=({step_x}, {step_y}) um/px)"
            )
        audit["status"] = "SSOT_OVERRIDE_WARN"
        return audit

    raise PixelScaleMismatchError(
        f"[SSOT标定熔断] 物理像素步距失配！YOLO pixel_size_um={px} um/px != "
        f"wafer_preprocess.yaml (stepX_um={step_x}, stepY_um={step_y})，"
        f"面积将系统性偏移 {audit['area_scale_ratio_vs_yaml']:.4f}x。"
        f"请同步配置（或在仿真实验显式声明 allow_override=True 与 override_reason）。"
    )
