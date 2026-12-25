# -*- coding: utf-8 -*-
"""
waferYolo_verify_isolated.py — waferYolo_v2_ 全链路双轨隔离 + 分级 YAML 锁 + 影子模式 + 原版零改动总验脚本
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_V2_ROOT = Path(__file__).resolve().parent
_V1_ROOT = Path(r"E:\UPM_Yolo\waferYolo_")
if str(_V2_ROOT) not in sys.path:
    sys.path.insert(0, str(_V2_ROOT))

from waferYolo_bridge.waferYolo_common import (
    compute_file_sha256,
    load_json,
    load_yaml,
    save_yaml,
    verify_baseline_sha256,
)

V2_BASELINES = [
    _V2_ROOT / "waferYolo_day1_data" / "out" / "baseline",
    _V2_ROOT / "waferYolo_day2_tiling" / "out" / "baseline",
    _V2_ROOT / "waferYolo_day3_train" / "out" / "baseline",
    _V2_ROOT / "waferYolo_day4_eval" / "out" / "baseline",
    _V2_ROOT / "waferYolo_day5_quant_onnx" / "out" / "baseline",
]

V1_BASELINES = [
    _V1_ROOT / "waferYolo_day1_data" / "out" / "baseline",
    _V1_ROOT / "waferYolo_day2_tiling" / "out" / "baseline",
    _V1_ROOT / "waferYolo_day3_train" / "out" / "baseline",
    _V1_ROOT / "waferYolo_day4_eval" / "out" / "baseline",
    _V1_ROOT / "waferYolo_day5_quant_onnx" / "out" / "baseline",
]

V2_VERIFIES = [
    _V2_ROOT / "waferYolo_day1_data" / "waferYolo_verify_day1.py",
    _V2_ROOT / "waferYolo_day2_tiling" / "waferYolo_verify_day2.py",
    _V2_ROOT / "waferYolo_day3_train" / "waferYolo_verify_day3.py",
    _V2_ROOT / "waferYolo_day4_eval" / "waferYolo_verify_day4.py",
    _V2_ROOT / "waferYolo_day5_quant_onnx" / "waferYolo_verify_day5.py",
]


def _run_py(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable] + args,
        cwd=str(_V2_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def main() -> int:
    errors: list[str] = []

    print("=== [1/6] 核验原版 E:\\UPM_Yolo\\waferYolo_ 全部 5 份基线指纹零改动 ===")
    for bdir in V1_BASELINES:
        ok, berrs = verify_baseline_sha256(bdir)
        if not ok:
            errors.extend([f"[V1被污染] {bdir}: {e}" for e in berrs])
        else:
            print(f"  [V1-OK]   {bdir.relative_to(_V1_ROOT).as_posix()} -> UNTOUCHED")

    print("=== [2/6] 实验前核验 v2 全部 5 份 out/baseline/ 指纹 ===")
    pre_snaps = {}
    for bdir in V2_BASELINES:
        ok, berrs = verify_baseline_sha256(bdir)
        rel = bdir.relative_to(_V2_ROOT).as_posix()
        if not ok:
            errors.extend([f"[V2-PRE] {rel}: {e}" for e in berrs])
        else:
            pre_snaps[rel] = compute_file_sha256(bdir / "baseline_sha256.json")
            print(f"  [V2-PRE]  {rel} -> {pre_snaps[rel][:16]}...")

    if errors:
        print("[FAIL] 前置核验失败:", errors)
        return 1

    print("=== [3/6] 验证分级 YAML 锁：L1 改动红牌熔断 vs L2 改动黄牌放行 ===")
    orig_yaml = _V2_ROOT / "waferYolo_preprocess_v2.5" / "config" / "wafer_preprocess.yaml"
    orig_txt = orig_yaml.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="waferYolo_v2_tiered_") as td_str:
        td = Path(td_str)
        y_l1 = td / "tampered_l1_usm.yaml"
        y_l1.write_text(orig_txt.replace("usmAmount: 0.8", "usmAmount: 1.35"), encoding="utf-8")
        p_l1 = _run_py([str(V2_VERIFIES[4]), "--yaml-override", str(y_l1)])
        if p_l1.returncode == 0:
            errors.append("L1 改动 usmAmount 应红牌熔断(rc!=0)，却返回 0")
        else:
            print("  [L1-RED]  修改 usmAmount -> 触发红牌硬熔断 (rc=1):", p_l1.stdout.strip().splitlines()[0])

        y_l2 = td / "changed_l2_bubble.yaml"
        y_l2.write_text(orig_txt.replace("bubbleAlertAreaPx: 400", "bubbleAlertAreaPx: 650"), encoding="utf-8")
        p_l2 = _run_py([str(V2_VERIFIES[4]), "--yaml-override", str(y_l2)])
        if p_l2.returncode != 0 or "YELLOW_WARN" not in p_l2.stdout:
            errors.append(f"L2 改动 bubbleAlertAreaPx 应黄牌放行(rc=0且含YELLOW_WARN)，实际 rc={p_l2.returncode}")
        else:
            print("  [L2-YEL]  修改 bubbleAlertAreaPx -> 触发黄牌告警并放行不停机 (rc=0):", p_l2.stdout.strip().splitlines()[-1])

        print("=== [4/6] 验证影子模式 (--shadow-mode) 与单日实验轨 (exp_smoke) 隔离 ===")
        exp_shadow = _V2_ROOT / "waferYolo_day5_quant_onnx" / "out" / "exp_shadow"
        if exp_shadow.exists():
            shutil.rmtree(exp_shadow)
        p_sh = _run_py([
            str(_V2_ROOT / "waferYolo_day5_quant_onnx" / "waferYolo_quant_onnx.py"),
            "--shadow-mode",
            "--exp",
            "exp_shadow",
            "--yaml-override",
            str(y_l2),
        ])
        audit_p = exp_shadow / "waferYolo_shadow_audit.json"
        if p_sh.returncode != 0 or not audit_p.is_file():
            errors.append(f"影子模式运行失败: {p_sh.stderr.strip()[:200]}")
        else:
            aud = load_json(audit_p)
            print(f"  [SHADOW]  line_halted={aud['line_halted']} | routing={aud['routing_counts']} | yaml={aud['yaml_policy_levels_seen']}")

        exp_d2 = _V2_ROOT / "waferYolo_day2_tiling" / "out" / "exp_smoke"
        if exp_d2.exists():
            shutil.rmtree(exp_d2)
        cfg_d2 = load_yaml(_V2_ROOT / "waferYolo_day2_tiling" / "waferYolo_day2_config.yaml")
        cfg_d2["overlap_px"] = 192
        mod_d2 = td / "d2_smoke.yaml"
        save_yaml(mod_d2, cfg_d2)
        p_d2 = _run_py([str(_V2_ROOT / "waferYolo_day2_tiling" / "waferYolo_tile_dataset.py"), "--config", str(mod_d2), "--exp", "exp_smoke"])
        if p_d2.returncode != 0:
            errors.append(f"Day 2 exp_smoke 失败: {p_d2.stderr.strip()[:200]}")
        else:
            print("  [EXP-D2] ", p_d2.stdout.strip().splitlines()[-1])

    print("=== [5/6] 复核 v2 全部 5 份 out/baseline/ 指纹零变化 ===")
    for bdir in V2_BASELINES:
        ok, berrs = verify_baseline_sha256(bdir)
        rel = bdir.relative_to(_V2_ROOT).as_posix()
        cur_sha = compute_file_sha256(bdir / "baseline_sha256.json")
        if not ok or cur_sha != pre_snaps[rel]:
            errors.append(f"[V2基线污染] {rel}: {berrs}")
        else:
            print(f"  [V2-POST] {rel} -> UNCHANGED ({cur_sha[:16]}...)")

    print("=== [6/6] 独立复验 v2 全部 5 天节点全绿 ===")
    for vs in V2_VERIFIES:
        pv = _run_py([str(vs)])
        rel = vs.relative_to(_V2_ROOT).as_posix()
        if pv.returncode != 0:
            errors.append(f"{rel} 失败: {pv.stdout.strip()} {pv.stderr.strip()}")
        else:
            print(f"  [NODE-OK] {rel} -> {pv.stdout.strip().splitlines()[-1]}")

    if errors:
        print(f"[FAIL] v2 隔离总验失败，共 {len(errors)} 项：")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("[PASS] waferYolo_v2_ 全链路隔离总验通过 | v1原版零改动 | v2基线零污染 | L1红牌/L2黄牌/影子模式/5节点全绿")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
