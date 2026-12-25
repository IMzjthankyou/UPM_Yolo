# -*- coding: utf-8 -*-
"""
waferYolo_verify_day4.py — Day 4 v2 扫参、三区路由与错题本验收脚本（写出即冻结指纹，严禁修改）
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

from waferYolo_bridge.waferYolo_common import load_json
from waferYolo_bridge.waferYolo_schema import validate_contract
from waferYolo_bridge.waferYolo_yaml_policy import compute_tiered_yaml_fingerprint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 4 v2 自动化验收脚本")
    parser.add_argument("--eval-dir", default=str(_DAY4_DIR / "out" / "baseline"))
    parser.add_argument("--manifest", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    edir = Path(args.eval_dir).resolve()
    mp = Path(args.manifest).resolve() if args.manifest else (edir / "manifest.json")
    if not mp.is_file():
        print(f"[FAIL] 清单不存在: {mp}")
        return 1
    manifest = load_json(mp)
    errors = validate_contract(manifest, "waferYolo_day4_manifest_v2")
    if errors:
        print("[FAIL] Day 4 v2 清单契约失败:", "; ".join(errors))
        return 1

    fp = compute_tiered_yaml_fingerprint(manifest["preprocess_yaml_path"])
    if manifest.get("l1_pixel_sha256") != fp.l1_pixel_sha256:
        errors.append("Day 4 L1 指纹不一致")

    models_exp = ["yolo11n_seg", "yolo26n_seg"]
    confs_exp = ["0.05", "0.10", "0.15", "0.25", "0.35", "0.50"]

    with (edir / manifest["threshold_sweep_csv"]).open("r", encoding="utf-8", newline="") as f:
        srows = list(csv.DictReader(f))
    by_m: dict[str, list[dict[str, str]]] = {}
    for r in srows:
        by_m.setdefault(r["model"], []).append(r)

    for mk in models_exp:
        mrows = by_m.get(mk, [])
        if [f"{float(r['conf']):.2f}" for r in mrows] != confs_exp:
            errors.append(f"{mk} 6 档阈值不完整")
            continue
        sigs = {(r["total_pred"], r["total_fp"], r["total_recall"], r["mean_pred_conf"]) for r in mrows}
        if len(sigs) < 2:
            errors.append(f"{mk} 6 档指标无变化")
        for b in ("FN", "FP"):
            if not list((edir / "error_book" / mk / b).glob("*.png")):
                errors.append(f"{mk} 错题本 {b} 目录为空")

    triage_p = edir / manifest["triage_policy_json"]
    if not triage_p.is_file():
        errors.append("缺少 waferYolo_triage_policy.json")
    else:
        tr = load_json(triage_p)
        if not (0.0 < float(tr.get("t_low", 0)) < float(tr.get("t_high", 0)) <= 1.0):
            errors.append("三区路由阈值 t_low / t_high 非法")
        for mk in models_exp:
            mt = tr.get("models", {}).get(mk, {})
            cnts = mt.get("tile_level", {}).get("counts", {})
            if sum(cnts.values()) != mt.get("tile_level", {}).get("total_tiles", -1):
                errors.append(f"{mk} 三区路由切块总数不守恒")

    with (edir / manifest["compare_models_csv"]).open("r", encoding="utf-8", newline="") as f:
        crows = list(csv.DictReader(f))
    if {r["model"] for r in crows} != set(models_exp):
        errors.append("双模型横评表缺少模型")

    if errors:
        print(f"[FAIL] Day 4 v2 验收失败，共 {len(errors)} 项：")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"[PASS] Day 4 v2 验收全部通过 | 6档扫参+三区路由(PASS/REVIEW/REJECT)+错题本+横评=OK | L1_sha={fp.l1_pixel_sha256[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
