# -*- coding: utf-8 -*-
"""
waferYolo_preprocess_bridge.py — 热插拔 C++ v2.5 预处理黑盒同源桥接模块

核心职责（像素级同源第一道防线）：
1. 黑盒调用只读副本 waferYolo_preprocess_v2.5/build/wafer_preprocess_cli.exe（支持命令行/配置热切换新版本 exe 与 YAML）。
2. 仅在子进程 env["PATH"] 中临时注入 OpenCV DLL 目录，严禁修改系统全局环境变量。
3. 支持 4 类输入源随时热插拔切换：
   - single_file      : 任意单张外部晶圆/超声图像文件
   - single_dir       : 单图目录批量过单图同源预处理
   - four_channel_dir : 四路（或多路）拼接目录，走完整 Stage 1~5 拼接预处理
   - public_ut        : 公开超声热身图（自动按满视野 --full-fov 安全过 C++ 预处理）
4. 强制只提取 wafer_detect_8bit.png（绝对禁止提取羽化展示图 wafer_display_8bit.png），
   并校验输出为单通道 uint8 PNG。
5. 自动计算并输出当前预处理 YAML 文件的 SHA-256 指纹（preprocess_yaml_sha256），
   为下游训练、验证与 ONNX 推理提供强绑定溯源凭证。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

# 确保作为脚本直接运行时也能找到同级包
_BRIDGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BRIDGE_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    DEFAULT_OPENCV_BIN,
    DEFAULT_V25_EXE,
    DEFAULT_V25_ROOT,
    DEFAULT_V25_YAML,
    compute_file_sha256,
    imread_gray_u8,
    imwrite_png,
    save_json,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FORBIDDEN_OUTPUT_NAMES = {"wafer_display_8bit.png", "wafer_display_16bit.png"}


class WaferPreprocessBackend(Protocol):
    """二期 pybind11 (.pyd) / C-ABI 无缝替换的统一后端接口协议。"""

    def run_single(
        self,
        image_path: Path,
        out_image_path: Path,
        full_fov: bool = False,
        extra_cli_args: list[str] | None = None,
    ) -> "BridgeRunResult": ...

    def run_channels(
        self,
        channel_paths: list[Path],
        out_image_path: Path,
        topology: int | None = None,
        auto_overlap: bool = False,
        full_fov: bool = False,
        detect_mode: int | None = None,
        extra_cli_args: list[str] | None = None,
    ) -> "BridgeRunResult": ...


@dataclass
class BridgeRunResult:
    ok: bool
    mode: str
    input_paths: list[str]
    output_detect_path: str
    exe_path: str
    yaml_path: str
    preprocess_yaml_sha256: str
    status_code: int
    status_name: str
    elapsed_ms: float
    output_shape: list[int]
    output_dtype: str
    stage1_shifts: list[float]
    diag_json_path: str | None
    message: str


def discover_opencv_bin(preferred_dir: str | Path | None = None) -> Path | None:
    """
    自动检索本机 OpenCV DLL 目录（仅用于子进程 env['PATH'] 临时注入，不改全局环境）。
    搜索顺序：显式指定目录 -> CMakeCache.txt 中的 OpenCV_DIR -> 默认候选路径。
    """
    candidates: list[Path] = []
    if preferred_dir:
        candidates.append(Path(preferred_dir))

    cmake_cache = DEFAULT_V25_ROOT / "build" / "CMakeCache.txt"
    if cmake_cache.is_file():
        try:
            text = cmake_cache.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"OpenCV_DIR:[^=]*=(.+)", text)
            if m:
                ocv_root = Path(m.group(1).strip())
                candidates.extend([
                    ocv_root / "x64" / "vc16" / "bin",
                    ocv_root / "x64" / "vc17" / "bin",
                    ocv_root / "bin",
                ])
        except OSError:
            pass

    candidates.extend([
        DEFAULT_OPENCV_BIN,
        Path(r"C:\opencv\build\x64\vc16\bin"),
        Path(r"E:\opencv\build\x64\vc16\bin"),
    ])

    for cand in candidates:
        if cand.is_dir() and any(cand.glob("opencv_world*.dll")):
            return cand.resolve()
    return None


class WaferPreprocessCLIBridge:
    """基于 v2.5 只读黑盒 CLI 的热插拔预处理桥接器。"""

    def __init__(
        self,
        exe_path: str | Path = DEFAULT_V25_EXE,
        yaml_path: str | Path = DEFAULT_V25_YAML,
        opencv_bin_dir: str | Path | None = None,
    ) -> None:
        self.exe_path = Path(exe_path).resolve()
        self.yaml_path = Path(yaml_path).resolve()
        if not self.exe_path.is_file():
            raise FileNotFoundError(f"[桥接熔断] 预处理可执行文件不存在: {self.exe_path}")
        if not self.yaml_path.is_file():
            raise FileNotFoundError(f"[桥接熔断] 预处理 YAML 配置文件不存在: {self.yaml_path}")

        self.preprocess_yaml_sha256 = compute_file_sha256(self.yaml_path)
        self.opencv_bin_dir = discover_opencv_bin(opencv_bin_dir)

    def _build_subprocess_env(self) -> dict[str, str]:
        """仅在子进程环境中临时前置 OpenCV DLL 目录，绝不修改系统全局环境变量。"""
        env = os.environ.copy()
        if self.opencv_bin_dir is not None:
            old_path = env.get("PATH", "")
            env["PATH"] = f"{self.opencv_bin_dir};{old_path}"
        return env

    def _invoke_cli(
        self,
        mode: str,
        input_paths: list[Path],
        out_image_path: Path,
        diag_save_path: Path | None = None,
        topology: int | None = None,
        auto_overlap: bool = False,
        full_fov: bool = False,
        detect_mode: int | None = None,
        color_mode: int | None = 1,
        extra_cli_args: list[str] | None = None,
    ) -> BridgeRunResult:
        # 每次调用前实时复核 YAML 文件与指纹，确保热替换或缺失即时暴露
        if not self.yaml_path.is_file():
            raise FileNotFoundError(f"[桥接熔断] YAML 文件在运行期缺失: {self.yaml_path}")
        live_sha = compute_file_sha256(self.yaml_path)
        self.preprocess_yaml_sha256 = live_sha

        for p in input_paths:
            if not p.is_file():
                raise FileNotFoundError(f"[桥接熔断] 输入图像不存在: {p}")

        # 严格禁止输出路径误命名为展示图
        if out_image_path.name.lower() in FORBIDDEN_OUTPUT_NAMES:
            raise ValueError(f"[桥接熔断] 禁止写出羽化展示图名称: {out_image_path.name}")

        with tempfile.TemporaryDirectory(prefix="waferYolo_cli_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            tmp_out = tmp_dir / "cli_out"
            tmp_diag = tmp_dir / "diag.json"

            cmd: list[str] = [
                str(self.exe_path),
                "--config",
                str(self.yaml_path),
                "--out",
                str(tmp_out),
                "--diag-json",
                str(tmp_diag),
            ]
            if color_mode is not None:
                cmd.extend(["--color-mode", str(color_mode)])
            if topology is not None:
                cmd.extend(["--topology", str(topology)])
            if detect_mode is not None:
                cmd.extend(["--detect-mode", str(detect_mode)])
            if auto_overlap:
                cmd.append("--auto-overlap")
            if full_fov:
                cmd.append("--full-fov")
            if extra_cli_args:
                cmd.extend(extra_cli_args)
            cmd.extend(str(p.resolve()) for p in input_paths)

            proc = subprocess.run(
                cmd,
                env=self._build_subprocess_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

            diag: dict[str, Any] = {}
            if tmp_diag.is_file():
                try:
                    diag = json.loads(tmp_diag.read_text(encoding="utf-8", errors="replace"))
                except json.JSONDecodeError:
                    diag = {}

            if diag_save_path is not None and tmp_diag.is_file():
                diag_save_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp_diag, diag_save_path)

            if proc.returncode != 0:
                err_msg = (
                    f"[桥接熔断] wafer_preprocess_cli.exe 返回非零码 {proc.returncode} | "
                    f"status={diag.get('status_name', 'UNKNOWN')} | "
                    f"stderr={proc.stderr.strip()[:300]} | stdout={proc.stdout.strip()[:300]}"
                )
                raise RuntimeError(err_msg)

            # 强制只取 wafer_detect_8bit.png，严禁触碰 wafer_display_8bit.png
            detect_png = tmp_out / "wafer_detect_8bit.png"
            if not detect_png.is_file():
                raise RuntimeError(
                    f"[桥接熔断] C++ 预处理未产出必需的 wafer_detect_8bit.png（拒绝回退到展示图）: {tmp_out}"
                )

            img = imread_gray_u8(detect_png)
            if img.ndim != 2 or img.dtype != np.uint8:
                raise RuntimeError(
                    f"[桥接熔断] wafer_detect_8bit.png 必须为单通道 uint8，实际 shape={img.shape}, dtype={img.dtype}"
                )

            out_image_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(detect_png, out_image_path)

            return BridgeRunResult(
                ok=bool(diag.get("ok", True)),
                mode=mode,
                input_paths=[str(p.resolve()) for p in input_paths],
                output_detect_path=str(out_image_path.resolve()),
                exe_path=str(self.exe_path),
                yaml_path=str(self.yaml_path),
                preprocess_yaml_sha256=live_sha,
                status_code=int(diag.get("status_code", 0)),
                status_name=str(diag.get("status_name", "WAFER_OK")),
                elapsed_ms=float(diag.get("elapsed_ms", 0.0)),
                output_shape=[int(img.shape[0]), int(img.shape[1])],
                output_dtype=str(img.dtype),
                stage1_shifts=[float(x) for x in diag.get("stage1_shifts", [])],
                diag_json_path=str(diag_save_path.resolve()) if diag_save_path else None,
                message=str(diag.get("message", "OK")),
            )

    def run_single(
        self,
        image_path: str | Path,
        out_image_path: str | Path,
        full_fov: bool = False,
        diag_save_path: str | Path | None = None,
        extra_cli_args: list[str] | None = None,
    ) -> BridgeRunResult:
        """单图模式：走 Stage 1 + Stage 3.5 + Stage 5 同源预处理。"""
        return self._invoke_cli(
            mode="single_file",
            input_paths=[Path(image_path)],
            out_image_path=Path(out_image_path),
            diag_save_path=Path(diag_save_path) if diag_save_path else None,
            full_fov=full_fov,
            color_mode=1,
            extra_cli_args=extra_cli_args,
        )

    def run_channels(
        self,
        channel_paths: list[str | Path],
        out_image_path: str | Path,
        topology: int | None = None,
        auto_overlap: bool = False,
        full_fov: bool = False,
        detect_mode: int | None = 0,
        diag_save_path: str | Path | None = None,
        extra_cli_args: list[str] | None = None,
    ) -> BridgeRunResult:
        """多路（如 4 路）拼接模式：走 Stage 1~5 完整全链路预处理，强制只取硬缝检测图。"""
        if len(channel_paths) < 2:
            raise ValueError(f"四路/多路拼接模式至少需要 2 张通道图，当前仅传入 {len(channel_paths)} 张")
        return self._invoke_cli(
            mode="four_channel_dir",
            input_paths=[Path(p) for p in channel_paths],
            out_image_path=Path(out_image_path),
            diag_save_path=Path(diag_save_path) if diag_save_path else None,
            topology=topology,
            auto_overlap=auto_overlap,
            full_fov=full_fov,
            detect_mode=detect_mode,
            color_mode=1,
            extra_cli_args=extra_cli_args,
        )

    def run_public_ut(
        self,
        image_path: str | Path,
        out_image_path: str | Path,
        diag_save_path: str | Path | None = None,
    ) -> BridgeRunResult:
        """
        公开超声热身图模式（如 Cranfield WP2 / UCSD / TSAM-400）：
        自动转单通道灰度并通过 --full-fov（满视野无黑底水槽模式）进入 C++ 预处理。
        """
        src = Path(image_path)
        raw = imread_gray_u8(src)
        if raw.ndim == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        if raw.dtype != np.uint8:
            raw = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        with tempfile.TemporaryDirectory(prefix="waferYolo_ut_") as td:
            tmp_in = Path(td) / f"{src.stem}_u8.png"
            imwrite_png(tmp_in, raw)
            res = self._invoke_cli(
                mode="public_ut",
                input_paths=[tmp_in],
                out_image_path=Path(out_image_path),
                diag_save_path=Path(diag_save_path) if diag_save_path else None,
                full_fov=True,
                color_mode=1,
            )
            res.input_paths = [str(src.resolve())]
            return res


def _list_images_sorted(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(f"输入目录不存在: {directory}")
    imgs = [p for p in sorted(directory.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        raise FileNotFoundError(f"目录中未找到图像文件: {directory}")
    return imgs


def _find_four_channels(directory: Path) -> list[Path]:
    imgs = _list_images_sorted(directory)
    # 优先按 ch0, ch1, ch2, ch3 命名排序
    ch_named = []
    for i in range(4):
        matches = [p for p in imgs if p.stem.lower() in {f"ch{i}", f"ch_{i}", f"channel{i}", f"channel_{i}"}]
        if matches:
            ch_named.append(matches[0])
    if len(ch_named) == 4:
        return ch_named
    if len(imgs) >= 4:
        return imgs[:4]
    raise ValueError(f"四路目录 {directory} 中不足 4 张通道图像（仅找到 {len(imgs)} 张）")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="waferYolo_ 热插拔 C++ v2.5 预处理黑盒同源桥接工具"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["single_file", "single_dir", "four_channel_dir", "public_ut"],
        help="热插拔输入源类型：单图文件 / 单图目录 / 4路拼接目录 / 公开超声图",
    )
    parser.add_argument("--input", required=True, help="输入文件或目录路径")
    parser.add_argument("--out-dir", required=True, help="输出目录（保存 wafer_detect_8bit.png 与 bridge_meta.json）")
    parser.add_argument("--exe", default=str(DEFAULT_V25_EXE), help="预处理 CLI 可执行文件路径（支持热替换新版本）")
    parser.add_argument("--yaml", default=str(DEFAULT_V25_YAML), help="预处理 YAML 配置文件路径（自动计算 SHA-256）")
    parser.add_argument("--opencv-bin", default=None, help="可选 OpenCV DLL 目录（仅子进程 PATH 临时注入）")
    parser.add_argument("--topology", type=int, default=None, help="可选覆写多路拓扑 0/1/2/3")
    parser.add_argument("--detect-mode", type=int, default=0, help="多路检测图融合模式 0=硬缝/1=保峰/2=DP硬缝")
    parser.add_argument("--auto-overlap", action="store_true", help="启用 Stage 1.5 未知重叠量盲搜")
    parser.add_argument("--full-fov", action="store_true", help="满视野无黑底水槽模式")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bridge = WaferPreprocessCLIBridge(
        exe_path=args.exe,
        yaml_path=args.yaml,
        opencv_bin_dir=args.opencv_bin,
    )

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    if args.mode == "single_file":
        out_img = out_dir / "wafer_detect_8bit.png"
        res = bridge.run_single(
            image_path=in_path,
            out_image_path=out_img,
            full_fov=args.full_fov,
            diag_save_path=out_dir / "diag.json",
        )
        results.append(asdict(res))

    elif args.mode == "single_dir":
        imgs = _list_images_sorted(in_path)
        for p in imgs:
            out_img = out_dir / f"{p.stem}_detect_8bit.png"
            res = bridge.run_single(
                image_path=p,
                out_image_path=out_img,
                full_fov=args.full_fov,
                diag_save_path=out_dir / f"{p.stem}_diag.json",
            )
            results.append(asdict(res))

    elif args.mode == "four_channel_dir":
        chs = _find_four_channels(in_path)
        out_img = out_dir / "wafer_detect_8bit.png"
        res = bridge.run_channels(
            channel_paths=chs,
            out_image_path=out_img,
            topology=args.topology,
            auto_overlap=args.auto_overlap,
            full_fov=args.full_fov,
            detect_mode=args.detect_mode,
            diag_save_path=out_dir / "diag.json",
        )
        results.append(asdict(res))

    elif args.mode == "public_ut":
        if in_path.is_file():
            out_img = out_dir / "wafer_detect_8bit.png"
            res = bridge.run_public_ut(
                image_path=in_path,
                out_image_path=out_img,
                diag_save_path=out_dir / "diag.json",
            )
            results.append(asdict(res))
        else:
            imgs = _list_images_sorted(in_path)
            for p in imgs:
                out_img = out_dir / f"{p.stem}_detect_8bit.png"
                res = bridge.run_public_ut(
                    image_path=p,
                    out_image_path=out_img,
                    diag_save_path=out_dir / f"{p.stem}_diag.json",
                )
                results.append(asdict(res))

    meta = {
        "bridge_version": "waferYolo_bridge_v1_cli",
        "mode": args.mode,
        "exe_path": str(bridge.exe_path),
        "yaml_path": str(bridge.yaml_path),
        "preprocess_yaml_sha256": bridge.preprocess_yaml_sha256,
        "opencv_bin_dir": str(bridge.opencv_bin_dir) if bridge.opencv_bin_dir else None,
        "count": len(results),
        "items": results,
    }
    meta_path = out_dir / "bridge_meta.json"
    save_json(meta_path, meta)
    print(
        f"[waferYolo_bridge] OK | mode={args.mode} | count={len(results)} | "
        f"preprocess_yaml_sha256={bridge.preprocess_yaml_sha256} | meta={meta_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
