# -*- coding: utf-8 -*-
"""
waferYolo_yaml_policy.py — 分级 YAML 指纹策略与双线安检门（v2 核心防摩擦模块）

设计原理（针对复盘问题 3：解决“改个告警日志参数也被一刀切停线”的产线人机摩擦）：
- 将 OpenCV 预处理配置文件 wafer_preprocess.yaml 拆为两级参数组：
  1. L1 像素形态红线组（L1_PIXEL_MORPHOLOGY_KEYS）：
     任何会影响 wafer_detect_8bit.png 像素灰度、几何配准、拼缝策略、亮度归一化、噪声均衡与
     Stage 5 双边去噪 / USM 锐化的参数（以及任何未登记的新增参数，默认 fail-safe 归入 L1）。
     -> L1 指纹变化 = RED_ABORT（红牌熔断，拒绝推理，防止定量面积与缺陷边界悄悄漂移）。
  2. L2 告警门禁黄线组（L2_ALERT_GATE_KEYS）：
     仅控制熔断门限、质量告警面积、是否额外输出展示图等运行运维参数，不改变正常通过图像的
     wafer_detect_8bit.png 像素内容（例如 bubbleAlertAreaPx、blankMeanThreshold、generateDisplayImg）。
     -> 仅 L2 变化而 L1 完全不变 = YELLOW_WARN（黄牌告警并记录审计差异，允许产线继续推理不停机）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# L2 告警门禁与运维展示参数（不影响正常通过图像 wafer_detect_8bit.png 的像素形态）
L2_ALERT_GATE_KEYS: frozenset[str] = frozenset({
    "generateDisplayImg",
    "enablePhysicalFuses",
    "blankMeanThreshold",
    "minChannelSnrFuseDb",
    "enableQualityWarning",
    "bubbleAlertAreaPx",
    "saturatedAlertGray",
    "saturatedAlertAreaPx",
})

# L1 像素形态、几何拼接、亮度均衡与锐化核心参数（改动直接影响下游 YOLO 输入分布）
L1_PIXEL_MORPHOLOGY_KEYS: frozenset[str] = frozenset({
    "stepX_um",
    "stepY_um",
    "activeGrayThreshold",
    "fullFovMode",
    "topology",
    "backlashScanAxis",
    "colorMode",
    "preserve16BitOutput",
    "input16BitMaxValue",
    "enableBacklashAlign",
    "useWelch1DBacklash",
    "maxBacklashPx",
    "backlashOverflowTolerancePx",
    "stage1ErodeWaferMask",
    "stage1MaskErodePx",
    "minPhaseResponse",
    "minEffectiveShiftPx",
    "stage1NumBlocks",
    "autoEstimateOverlap",
    "minOverlapRatio",
    "maxOverlapRatio",
    "maxLateralShiftRatio",
    "nominalOverlapY",
    "searchMarginX",
    "searchMarginY",
    "stage2NumSubBlocks",
    "stage2MinBlockWidth",
    "stage2MinActiveRatio",
    "minMatchConfidence",
    "minPeakMargin",
    "minValidSubBlocks",
    "useGradientForMatch",
    "enableCoarseFallback",
    "coarseMinMatchConfidence",
    "coarseMinPeakMargin",
    "fallbackOffsets",
    "enableTiltCorrection",
    "minTiltCorrectDeg",
    "maxTiltCorrectDeg",
    "maxTiltFitRmsPx",
    "minTiltSubBlocks",
    "refChannelIdx",
    "minValidGray",
    "maxValidGray",
    "minValidPixels",
    "minGain",
    "maxGain",
    "useDemingGainFit",
    "huberDelta",
    "huberMaxIters",
    "enableShadingCompensation",
    "maxShadingSlope",
    "shadingMinSpanRatio",
    "shadingMinEffect",
    "fallbackGainBias",
    "enableSnrEqualization",
    "snrUseRefAsTarget",
    "snrToleranceRatio",
    "snrMinExcessSigma",
    "snrBilateralColorScale",
    "snrMaxSigmaColor",
    "snrCoarseMaxSigmaColor",
    "snrCoarsenessThreshold",
    "snrMaxPasses",
    "snrFlatGradPercentile",
    "featherBandWidth",
    "detectMode",
    "seamGradWeight",
    "seamMidWeight",
    "enableSharpen",
    "bilateralD",
    "bilateralSigmaColor",
    "bilateralSigmaSpace",
    "focalSpotRadiusPx",
    "usmAmount",
    "usmThreshold",
    "usmOvershootMargin",
    "stage5TileRows",
})


class YamlL1CircuitBreakerError(RuntimeError):
    """当 L1 像素形态红线参数被篡改时抛出的硬熔断异常。"""


@dataclass
class TieredYamlFingerprint:
    yaml_path: str
    full_yaml_sha256: str
    l1_pixel_sha256: str
    l2_alert_sha256: str
    l1_params: dict[str, Any]
    l2_params: dict[str, Any]
    unknown_keys_forced_to_l1: list[str]

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "preprocess_yaml_path": self.yaml_path,
            "preprocess_yaml_sha256": self.full_yaml_sha256,
            "l1_pixel_sha256": self.l1_pixel_sha256,
            "l2_alert_sha256": self.l2_alert_sha256,
            "l1_param_count": len(self.l1_params),
            "l2_param_count": len(self.l2_params),
            "l1_snapshot": self.l1_params,
            "l2_snapshot": self.l2_params,
            "unknown_keys_forced_to_l1": self.unknown_keys_forced_to_l1,
        }


@dataclass
class TieredYamlCheckResult:
    level: str  # "GREEN_OK" | "YELLOW_WARN" | "RED_ABORT"
    allow_inference: bool
    current_full_sha256: str
    current_l1_sha256: str
    current_l2_sha256: str
    changed_l1_keys: dict[str, dict[str, Any]]
    changed_l2_keys: dict[str, dict[str, Any]]
    message: str


def parse_opencv_yaml(yaml_path: str | Path) -> dict[str, Any]:
    """兼容 OpenCV `%YAML:1.0` 文件头的安全 YAML 解析器。"""
    p = Path(yaml_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"[分级YAML] 预处理 YAML 文件不存在: {p}")
    raw_text = p.read_text(encoding="utf-8")
    # OpenCV cv::FileStorage 写出的第一行 `%YAML:1.0` 与标准 PyYAML 1.1 指令略有差异，剥离后再安全解析
    cleaned_lines = []
    for idx, ln in enumerate(raw_text.splitlines()):
        if idx == 0 and ln.strip().startswith("%YAML:"):
            continue
        cleaned_lines.append(ln)
    parsed = yaml.safe_load("\n".join(cleaned_lines))
    if not isinstance(parsed, dict):
        raise ValueError(f"[分级YAML] YAML 内容不是键值映射结构: {p}")
    return parsed


def _canonical_sha256(obj: dict[str, Any]) -> str:
    """对字典做键排序与数值规范化后计算确定性 SHA-256（不受注释、空行、键顺序影响）。"""
    def _norm(v: Any) -> Any:
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, (int, float)):
            # 统一数值表示，避免 10 与 10.0 误报差异
            return round(float(v), 8)
        if isinstance(v, list):
            return [_norm(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _norm(val) for k, val in sorted(v.items())}
        return v

    norm_obj = _norm(obj)
    payload = json.dumps(norm_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest().lower()


def compute_tiered_yaml_fingerprint(yaml_path: str | Path) -> TieredYamlFingerprint:
    """解析预处理 YAML 并分别计算全文 SHA-256、L1 红线指纹与 L2 黄线指纹。"""
    p = Path(yaml_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"[分级YAML] 文件不存在: {p}")

    full_sha = hashlib.sha256(p.read_bytes()).hexdigest().lower()
    params = parse_opencv_yaml(p)

    l1: dict[str, Any] = {}
    l2: dict[str, Any] = {}
    unknown_to_l1: list[str] = []

    for k, v in sorted(params.items()):
        if k in L2_ALERT_GATE_KEYS:
            l2[k] = v
        elif k in L1_PIXEL_MORPHOLOGY_KEYS:
            l1[k] = v
        else:
            # Fail-safe：未来新增的未知参数默认归入 L1 红线，防止悄悄改变图像形态漏检
            l1[k] = v
            unknown_to_l1.append(k)

    return TieredYamlFingerprint(
        yaml_path=str(p),
        full_yaml_sha256=full_sha,
        l1_pixel_sha256=_canonical_sha256(l1),
        l2_alert_sha256=_canonical_sha256(l2),
        l1_params=l1,
        l2_params=l2,
        unknown_keys_forced_to_l1=unknown_to_l1,
    )


def _diff_dicts(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, dict[str, Any]]:
    diff: dict[str, dict[str, Any]] = {}
    all_keys = sorted(set(expected.keys()) | set(actual.keys()))
    for k in all_keys:
        if expected.get(k) != actual.get(k):
            diff[k] = {"expected": expected.get(k), "actual": actual.get(k)}
    return diff


def verify_tiered_yaml_policy(
    expected_meta: dict[str, Any],
    current_yaml_path: str | Path,
    raise_on_red: bool = True,
) -> TieredYamlCheckResult:
    """
    分级核验当前预处理 YAML 与模型绑定元数据：
    - L1 红线指纹不匹配 -> RED_ABORT（默认直接抛 YamlL1CircuitBreakerError 熔断）
    - 仅 L2 黄线指纹或注释/全文变化 -> YELLOW_WARN（打印告警、返回差异、允许产线继续推理）
    - 全部一致 -> GREEN_OK
    """
    cur = compute_tiered_yaml_fingerprint(current_yaml_path)

    exp_full = str(expected_meta.get("preprocess_yaml_sha256", "")).lower()
    exp_l1 = str(expected_meta.get("l1_pixel_sha256", "")).lower()
    exp_l2 = str(expected_meta.get("l2_alert_sha256", "")).lower()
    exp_l1_snap = expected_meta.get("l1_snapshot", {})
    exp_l2_snap = expected_meta.get("l2_snapshot", {})

    if not exp_l1:
        # 兼容旧版仅存全文 SHA-256 的元数据（按最严格全文比对）
        if cur.full_yaml_sha256 != exp_full:
            msg = f"[L1红牌熔断] 旧版元数据全文 YAML 指纹不匹配: actual={cur.full_yaml_sha256} != expected={exp_full}"
            if raise_on_red:
                raise YamlL1CircuitBreakerError(msg)
            return TieredYamlCheckResult("RED_ABORT", False, cur.full_yaml_sha256, cur.l1_pixel_sha256, cur.l2_alert_sha256, {}, {}, msg)
        return TieredYamlCheckResult("GREEN_OK", True, cur.full_yaml_sha256, cur.l1_pixel_sha256, cur.l2_alert_sha256, {}, {}, "GREEN_OK")

    changed_l1 = _diff_dicts(exp_l1_snap, cur.l1_params) if exp_l1_snap else {}
    changed_l2 = _diff_dicts(exp_l2_snap, cur.l2_params) if exp_l2_snap else {}

    if cur.l1_pixel_sha256 != exp_l1:
        msg = (
            f"[L1红牌熔断] 像素形态红线参数已被修改，禁止执行 ONNX 推理！"
            f"\n  当前 YAML: {cur.yaml_path}"
            f"\n  L1 实测 SHA-256: {cur.l1_pixel_sha256}"
            f"\n  L1 绑定 SHA-256: {exp_l1}"
            f"\n  变更的 L1 参数: {json.dumps(changed_l1, ensure_ascii=False)}"
        )
        if raise_on_red:
            raise YamlL1CircuitBreakerError(msg)
        return TieredYamlCheckResult(
            level="RED_ABORT",
            allow_inference=False,
            current_full_sha256=cur.full_yaml_sha256,
            current_l1_sha256=cur.l1_pixel_sha256,
            current_l2_sha256=cur.l2_alert_sha256,
            changed_l1_keys=changed_l1,
            changed_l2_keys=changed_l2,
            message=msg,
        )

    if cur.l2_alert_sha256 != exp_l2 or cur.full_yaml_sha256 != exp_full:
        msg = (
            f"[L2黄牌告警] L1 像素形态指纹完全一致（放行推理不停线），但检测到 L2 告警/运维参数或注释变动："
            f"changed_l2={json.dumps(changed_l2, ensure_ascii=False)} | "
            f"L2_sha={cur.l2_alert_sha256[:12]} (bound={exp_l2[:12]})"
        )
        return TieredYamlCheckResult(
            level="YELLOW_WARN",
            allow_inference=True,
            current_full_sha256=cur.full_yaml_sha256,
            current_l1_sha256=cur.l1_pixel_sha256,
            current_l2_sha256=cur.l2_alert_sha256,
            changed_l1_keys={},
            changed_l2_keys=changed_l2,
            message=msg,
        )

    return TieredYamlCheckResult(
        level="GREEN_OK",
        allow_inference=True,
        current_full_sha256=cur.full_yaml_sha256,
        current_l1_sha256=cur.l1_pixel_sha256,
        current_l2_sha256=cur.l2_alert_sha256,
        changed_l1_keys={},
        changed_l2_keys={},
        message="GREEN_OK: L1 像素指纹与 L2 告警指纹均 100% 匹配",
    )
