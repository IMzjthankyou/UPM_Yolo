# -*- coding: utf-8 -*-
"""
waferYolo_verify_day4.py — Day 4 扫参、错题本与双模型横评自动化验收脚本（写出即冻结指纹，严禁修改）

验收项：
1. manifest.json 存在且非空，包含完整字段与有效 preprocess_yaml_sha256（支持 --manifest 反向验证传空清单变红）。
2. waferYolo_threshold_sweep.csv 存在，两模型均完整包含 6 档阈值（0.05~0.50），
   且关键评测指标随阈值真实发生变化（严禁硬编码复制静态行）。
3. 双模型各自 error_book/<model>/FN 与 error_book/<model>/FP 目录存在且非空（含 PNG 画框图/诊断卡）。
4. waferYolo_recommended_thresholds.json 非空且完整覆盖两模型推荐阈值与指标。
5. waferYolo_compare_models.csv 非空且完整对比两模型误杀与耗时。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_DAY4_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY4_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import compute_file_sha256, load_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 4 防漏检扫参与错题本自动化验收脚本")
    parser.add_argument(
        "--eval-dir",
        default=str(_DAY4_DIR / "out" / "baseline"),
        help="待验收的 Day 4 输出目录（默认 out/baseline）",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="可选覆盖 manifest.json 路径（用于反向验证传空清单变红）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    edir = Path(args.eval_dir).resolve()
    manifest_p = Path(args.manifest).resolve() if args.manifest else (edir / "manifest.json")

    if not manifest_p.is_file():
        print(f"[FAIL] Day 4 清单文件不存在: {manifest_p}")
        return 1

    try:
        manifest = load_json(manifest_p)
    except Exception as e:
        print(f"[FAIL] Day 4 清单文件无法解析 JSON: {e}")
        return 1

    if not isinstance(manifest, dict) or len(manifest) == 0:
        print(f"[FAIL] Day 4 清单为空（拒绝空清单放行）: {manifest_p}")
        return 1

    errors: list[str] = []
    required_keys = [
        "preprocess_yaml_path",
        "preprocess_yaml_sha256",
        "conf_thresholds",
        "models_evaluated",
        "threshold_sweep_csv",
        "compare_models_csv",
        "recommended_thresholds_json",
        "error_book",
    ]
    for rk in required_keys:
        if rk not in manifest or not manifest[rk]:
            errors.append(f"manifest 缺少必需非空字段: {rk}")

    if errors:
        print(f"[FAIL] Day 4 清单校验失败，共 {len(errors)} 项问题：")
        for e in errors:
            print(f"  - {e}")
        return 1

    # YAML 指纹核验
    pre_yaml = Path(manifest["preprocess_yaml_path"])
    if not pre_yaml.is_file() or compute_file_sha256(pre_yaml) != str(manifest["preprocess_yaml_sha256"]).lower():
        errors.append("Day 4 manifest 的 preprocess_yaml_sha256 与磁盘 YAML 不一致")

    models_expected = ["yolo11n_seg", "yolo26n_seg"]
    confs_expected = ["0.05", "0.10", "0.15", "0.25", "0.35", "0.50"]

    # 1. 核验 6 档扫参 CSV 且指标随阈值真实变化
    sweep_p = edir / manifest["threshold_sweep_csv"]
    if not sweep_p.is_file():
        errors.append(f"缺少扫参表: {sweep_p}")
    else:
        with sweep_p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        by_model: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            by_model.setdefault(r["model"], []).append(r)

        for mk in models_expected:
            mrows = by_model.get(mk, [])
            got_confs = [f"{float(r['conf']):.2f}" for r in mrows]
            if got_confs != confs_expected:
                errors.append(f"{mk} 扫参档位不完整: got {got_confs}, expected {confs_expected}")
                continue
            # 断言指标随 6 档阈值确实发生变化（总预测数、FP、Recall 或平均置信度不全恒定）
            sigs = {
                (r["total_pred"], r["total_fp"], r["total_recall"], r["hard_neg_fp_boxes"], r["mean_pred_conf"])
                for r in mrows
            }
            if len(sigs) < 2:
                errors.append(f"{mk} 6 档阈值下所有核心指标完全静态不变，疑似未真实扫参！")
            # 确认预测数随阈值升高单调不增（物理合理性）
            preds = [int(r["total_pred"]) for r in mrows]
            if any(preds[i] < preds[i + 1] for i in range(len(preds) - 1)):
                errors.append(f"{mk} 预测数未随阈值升高单调非增: {preds}")

    # 2. 核验 FN/FP 错题本目录非空
    for mk in models_expected:
        for bucket in ("FN", "FP"):
            bdir = edir / "error_book" / mk / bucket
            pngs = sorted(bdir.glob("*.png")) if bdir.is_dir() else []
            if len(pngs) == 0:
                errors.append(f"错题本目录为空: {bdir}")

    # 3. 核验推荐阈值 JSON 非空完整
    rec_p = edir / manifest["recommended_thresholds_json"]
    if not rec_p.is_file():
        errors.append(f"缺少推荐阈值 JSON: {rec_p}")
    else:
        rec_data = load_json(rec_p)
        for mk in models_expected:
            mrec = rec_data.get("models", {}).get(mk)
            if not mrec or "recommended_conf" not in mrec:
                errors.append(f"推荐阈值 JSON 缺少模型 {mk} 记录")

    # 4. 核验双模型横评 CSV 非空完整（含误杀与耗时）
    cmp_p = edir / manifest["compare_models_csv"]
    if not cmp_p.is_file():
        errors.append(f"缺少双模型横评表: {cmp_p}")
    else:
        with cmp_p.open("r", encoding="utf-8", newline="") as f:
            crows = list(csv.DictReader(f))
        cmodels = {r["model"] for r in crows}
        for mk in models_expected:
            if mk not in cmodels:
                errors.append(f"双模型横评表缺少 {mk}")
        for r in crows:
            if float(r.get("avg_infer_ms", 0.0)) <= 0.0:
                errors.append(f"双模型横评表 {r['model']} 耗时异常: {r.get('avg_infer_ms')}")

    if errors:
        print(f"[FAIL] Day 4 验收失败，共 {len(errors)} 项问题：")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"[PASS] Day 4 验收全部通过 | dir={edir} | 6档扫参变化校验=OK | "
        f"FN/FP错题本(双模型)=OK | 推荐阈值JSON与横评表=OK | yaml_sha256={manifest['preprocess_yaml_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
