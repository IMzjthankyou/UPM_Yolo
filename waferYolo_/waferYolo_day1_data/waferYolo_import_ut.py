# -*- coding: utf-8 -*-
"""
waferYolo_import_ut.py — 可插拔公开超声数据集热身导入器（断网不阻主线）

支持的公开超声数据集（热身用）：
- cranfield_wp2 : Cranfield University Ultrasonic C-Scan Composites (WP2)
- ucsd          : UCSD Ultrasonic NDT / C-Scan Public Benchmark
- tsam400       : TSAM-400 Ultrasonic Scanning Acoustic Microscopy Dataset
- local_dir     : 任意本地已下载的公开超声图目录（直接通过 C++ v2.5 桥接转成同源 8-bit 灰度检测图）

设计原则：
- 断网/远端受限时优雅降级并输出可读报告，绝不阻断 5 天主线；
- 一旦提供本地目录（或自动拉取成功），全部图像严格经过 waferYolo_preprocess_bridge.py（--full-fov）
  并绑定当前 preprocess_yaml_sha256，确保公开热身图与晶圆主线预处理同源。
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

_DAY1_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY1_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    DEFAULT_V25_EXE,
    DEFAULT_V25_YAML,
    load_yaml,
    resolve_project_path,
    save_json,
)
from waferYolo_bridge.waferYolo_preprocess_bridge import IMAGE_EXTS, WaferPreprocessCLIBridge

PUBLIC_DATASETS: dict[str, dict[str, str]] = {
    "cranfield_wp2": {
        "title": "Cranfield WP2 Ultrasonic C-Scan Composite Delamination Dataset",
        "probe_url": "https://cord.cranfield.ac.uk/",
        "note": "复合材料超声 C-Scan 分层公开数据集，可手动下载 PNG/MAT 切片至本地目录后用 --local-dir 导入。",
    },
    "ucsd": {
        "title": "UCSD Ultrasonic NDT / C-Scan Benchmark",
        "probe_url": "https://library.ucsd.edu/dc/",
        "note": "UCSD 超声无损检测公开数据集，适合作为灰度纹理与缺陷边界预热身语料。",
    },
    "tsam400": {
        "title": "TSAM-400 Scanning Acoustic Microscopy Dataset",
        "probe_url": "https://zenodo.org/",
        "note": "扫描声学显微镜 (SAM) 电子封装缺陷数据集，最接近先进封装晶圆 C-SAM 域。",
    },
}


def _check_url_reachable(url: str, timeout_sec: float = 5.0) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "waferYolo-import-ut/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return True, f"HTTP {resp.status}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="waferYolo_ 公开超声数据集可插拔热身导入器")
    parser.add_argument(
        "--dataset",
        default="tsam400",
        choices=["cranfield_wp2", "ucsd", "tsam400", "local_dir"],
        help="公开数据集标识或 local_dir",
    )
    parser.add_argument("--local-dir", default=None, help="本地已下载的公开超声图像目录（支持离线直接过桥接导入）")
    parser.add_argument("--out-dir", default=str(_DAY1_DIR / "out" / "public_ut_warmup"), help="输出目录")
    parser.add_argument("--config", default=str(_DAY1_DIR / "waferYolo_day1_config.yaml"), help="Day 1 配置文件")
    parser.add_argument("--probe-network", action="store_true", help="探测远端公开源可达性（断网不报错退出）")
    parser.add_argument("--max-images", type=int, default=64, help="最多导入张数")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml(args.config)
    exe_path = resolve_project_path(cfg.get("preprocess", {}).get("exe_path", str(DEFAULT_V25_EXE)))
    yaml_path = resolve_project_path(cfg.get("preprocess", {}).get("yaml_path", str(DEFAULT_V25_YAML)))
    opencv_bin = cfg.get("preprocess", {}).get("opencv_bin_dir")

    bridge = WaferPreprocessCLIBridge(exe_path=exe_path, yaml_path=yaml_path, opencv_bin_dir=opencv_bin)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema": "waferYolo_public_ut_import_v1",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.dataset,
        "preprocess_yaml_path": str(bridge.yaml_path),
        "preprocess_yaml_sha256": bridge.preprocess_yaml_sha256,
        "status": "skipped_offline_or_no_local_dir",
        "imported_count": 0,
        "items": [],
    }

    if args.dataset in PUBLIC_DATASETS:
        meta = PUBLIC_DATASETS[args.dataset]
        report["dataset_info"] = meta
        if args.probe_network:
            ok, msg = _check_url_reachable(meta["probe_url"])
            report["network_probe"] = {"url": meta["probe_url"], "reachable": ok, "detail": msg}
            print(f"[import_ut] 远端探测 {args.dataset} ({meta['probe_url']}): reachable={ok} ({msg})")

    if args.local_dir:
        src_dir = Path(args.local_dir).resolve()
        if not src_dir.is_dir():
            report["status"] = "local_dir_not_found"
            report["error"] = f"本地目录不存在: {src_dir}"
            save_json(out_dir / "import_manifest.json", report)
            print(f"[import_ut] 本地目录不存在（不阻断主线）: {src_dir}")
            return 0

        imgs = [p for p in sorted(src_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS][: args.max_images]
        img_out_dir = out_dir / "images"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        for idx, p in enumerate(imgs):
            dst = img_out_dir / f"{args.dataset}_{idx:04d}_{p.stem}.png"
            try:
                res = bridge.run_public_ut(image_path=p, out_image_path=dst)
                report["items"].append({
                    "source": str(p),
                    "output": str(dst),
                    "status_code": res.status_code,
                    "shape": res.output_shape,
                })
            except Exception as e:
                report["items"].append({
                    "source": str(p),
                    "output": None,
                    "error": str(e),
                })

        ok_cnt = sum(1 for it in report["items"] if it.get("output"))
        report["imported_count"] = ok_cnt
        report["status"] = "imported_via_cpp_bridge" if ok_cnt > 0 else "no_valid_images"
        print(f"[import_ut] 已通过 C++ 桥接同源导入 {ok_cnt}/{len(imgs)} 张公开超声图至 {img_out_dir}")
    else:
        print(
            f"[import_ut] 未提供 --local-dir，公开数据集 {args.dataset} 作为可插拔热身模块保持待命（不阻断主线）。\n"
            f"            使用方法：下载图像到本地文件夹后执行：\n"
            f"            python waferYolo_day1_data/waferYolo_import_ut.py --dataset {args.dataset} --local-dir <图像目录>"
        )

    save_json(out_dir / "import_manifest.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
