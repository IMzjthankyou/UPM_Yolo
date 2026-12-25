# -*- coding: utf-8 -*-
"""
waferYolo_ctypes_bridge.py — 二期 P0 零拷贝 C-ABI 预处理桥接器（ctypes 直调 wafer_preprocess_dll.dll）

核心优势（零修改 C++ 源码、零编译依赖、与 WaferPreprocessCLIBridge 100% 协议兼容）：
1. 直接通过纯 C ABI v2（wafer_preprocess_c_api.h）在进程内调用 wsp_process_channels，
   彻底消除子进程启停与临时 PNG 磁盘编解码开销。
2. 严格只调用 wsp_result_get_detect_image 获取硬缝检测图（严禁读取羽化展示图），
   并在 try/finally 中强制释放 wsp_result_destroy 防止 C++ 堆内存泄漏。
3. 同时提供：
   - 内存零落盘数组接口：run_single_array / run_channels_arrays（产线毫秒级在线推理直调）
   - 兼容文件接口：run_single / run_channels（无缝替换 WaferPreprocessCLIBridge）
4. 仅通过进程级 os.add_dll_directory 注入 OpenCV DLL 目录，绝不污染系统全局环境变量。
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_BRIDGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BRIDGE_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    DEFAULT_V25_ROOT,
    DEFAULT_V25_YAML,
    imread_gray_u8,
    imwrite_png,
)
from waferYolo_bridge.waferYolo_preprocess_bridge import (
    FORBIDDEN_OUTPUT_NAMES,
    BridgeRunResult,
    discover_opencv_bin,
)
from waferYolo_bridge.waferYolo_yaml_policy import (
    TieredYamlFingerprint,
    compute_tiered_yaml_fingerprint,
)

DEFAULT_V25_DLL = DEFAULT_V25_ROOT / "build" / "wafer_preprocess_dll.dll"


# ============================================================================
# 严格对齐 wafer_preprocess_c_api.h 的 C 结构体布局
# ============================================================================
class WspImageView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("stride", ctypes.c_int),
        ("bit_depth", ctypes.c_int),
        ("channels", ctypes.c_int),
    ]


class WspChannelDiag(ctypes.Structure):
    _fields_ = [
        ("channel_idx", ctypes.c_int),
        ("backlash_shift_x", ctypes.c_double),
        ("backlash_response", ctypes.c_double),
        ("backlash_valid_blocks", ctypes.c_int),
        ("backlash_skipped", ctypes.c_int),
        ("backlash_guardrail_tripped", ctypes.c_int),
        ("backlash_overflow_detected", ctypes.c_int),
        ("overlap_dx", ctypes.c_double),
        ("overlap_dy", ctypes.c_double),
        ("match_confidence", ctypes.c_double),
        ("match_peak_margin", ctypes.c_double),
        ("valid_sub_blocks", ctypes.c_int),
        ("estimated_tilt_deg", ctypes.c_double),
        ("tilt_fit_rms_px", ctypes.c_double),
        ("applied_de_tilt_deg", ctypes.c_double),
        ("used_coarse_match", ctypes.c_int),
        ("used_fallback_offset", ctypes.c_int),
        ("norm_gain", ctypes.c_double),
        ("norm_bias", ctypes.c_double),
        ("shading_slope", ctypes.c_double),
        ("shading_intercept", ctypes.c_double),
        ("used_fallback_norm", ctypes.c_int),
        ("signal_median_gray", ctypes.c_double),
        ("noise_sigma_fine_before", ctypes.c_double),
        ("noise_sigma_coarse_before", ctypes.c_double),
        ("coarseness_before", ctypes.c_double),
        ("noise_sigma_before", ctypes.c_double),
        ("noise_sigma_after", ctypes.c_double),
        ("snr_db_before", ctypes.c_double),
        ("snr_db_after", ctypes.c_double),
        ("noise_eq_passes", ctypes.c_int),
        ("noise_eq_blend_alpha", ctypes.c_double),
        ("noise_eq_applied", ctypes.c_int),
        ("post_channel_mean", ctypes.c_double),
    ]


class WspResultSummary(ctypes.Structure):
    _fields_ = [
        ("status_code", ctypes.c_int),
        ("channel_count", ctypes.c_int),
        ("out_width", ctypes.c_int),
        ("out_height", ctypes.c_int),
        ("step_x_um", ctypes.c_double),
        ("step_y_um", ctypes.c_double),
        ("target_noise_sigma", ctypes.c_double),
        ("total_time_ms", ctypes.c_double),
        ("any_guardrail_tripped", ctypes.c_int),
        ("is_hard_fuse_rejected", ctypes.c_int),
        ("quality_warning", ctypes.c_int),
        ("bubble_area_px", ctypes.c_int),
        ("saturated_area_px", ctypes.c_int),
        ("message", ctypes.c_char * 256),
    ]


class WaferPreprocessCTypesBridge:
    """进程内纯 C-ABI 零拷贝预处理桥接器（热插拔替代 WaferPreprocessCLIBridge）。"""

    def __init__(
        self,
        dll_path: str | Path = DEFAULT_V25_DLL,
        yaml_path: str | Path = DEFAULT_V25_YAML,
        opencv_bin_dir: str | Path | None = None,
    ) -> None:
        self.dll_path = Path(dll_path).resolve()
        self.yaml_path = Path(yaml_path).resolve()
        if not self.dll_path.is_file():
            raise FileNotFoundError(f"[CTypes桥接熔断] 动态库不存在: {self.dll_path}")
        if not self.yaml_path.is_file():
            raise FileNotFoundError(f"[CTypes桥接熔断] YAML 配置不存在: {self.yaml_path}")

        self.opencv_bin_dir = discover_opencv_bin(opencv_bin_dir)
        self._dll_dir_handles: list[Any] = []
        if hasattr(os, "add_dll_directory"):
            if self.opencv_bin_dir and self.opencv_bin_dir.is_dir():
                self._dll_dir_handles.append(os.add_dll_directory(str(self.opencv_bin_dir)))
            self._dll_dir_handles.append(os.add_dll_directory(str(self.dll_path.parent)))

        self._lib = ctypes.CDLL(str(self.dll_path))
        self._bind_signatures()

        self.abi_version = int(self._lib.wsp_get_abi_version())
        if self.abi_version < 2:
            raise RuntimeError(f"[CTypes桥接熔断] 需要 C-ABI >= 2，实际为 {self.abi_version}")

        # 启动即做 YAML C++ 侧合法性校验
        err_buf = ctypes.create_string_buffer(512)
        rc = int(self._lib.wsp_validate_yaml_file(str(self.yaml_path).encode("utf-8"), err_buf, 512))
        if rc != 0:
            raise RuntimeError(
                f"[CTypes桥接熔断] YAML C++ 校验失败 (rc={rc}): {err_buf.value.decode('utf-8', errors='replace')}"
            )

        self.yaml_fp: TieredYamlFingerprint = compute_tiered_yaml_fingerprint(self.yaml_path)
        self.preprocess_yaml_sha256 = self.yaml_fp.full_yaml_sha256
        self.l1_pixel_sha256 = self.yaml_fp.l1_pixel_sha256
        self.l2_alert_sha256 = self.yaml_fp.l2_alert_sha256

    def _bind_signatures(self) -> None:
        lib = self._lib
        lib.wsp_get_abi_version.argtypes = []
        lib.wsp_get_abi_version.restype = ctypes.c_int

        lib.wsp_status_name.argtypes = [ctypes.c_int]
        lib.wsp_status_name.restype = ctypes.c_char_p

        lib.wsp_validate_yaml_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.wsp_validate_yaml_file.restype = ctypes.c_int

        lib.wsp_process_channels.argtypes = [
            ctypes.POINTER(WspImageView),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(WspResultSummary),
        ]
        lib.wsp_process_channels.restype = ctypes.c_int

        lib.wsp_result_get_detect_image.argtypes = [ctypes.c_void_p, ctypes.POINTER(WspImageView)]
        lib.wsp_result_get_detect_image.restype = ctypes.c_int

        lib.wsp_result_get_channel_diag.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(WspChannelDiag)]
        lib.wsp_result_get_channel_diag.restype = ctypes.c_int

        lib.wsp_result_get_channel_pose.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.wsp_result_get_channel_pose.restype = ctypes.c_int

        lib.wsp_result_destroy.argtypes = [ctypes.c_void_p]
        lib.wsp_result_destroy.restype = None

    @staticmethod
    def _to_c_view(arr: np.ndarray) -> tuple[np.ndarray, WspImageView]:
        if arr.ndim == 2:
            h, w = arr.shape
            ch = 1
        elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
            h, w, ch = arr.shape
        else:
            raise ValueError(f"[CTypes桥接] 不支持的图像维度: {arr.shape}")

        if arr.dtype == np.uint8:
            bit_depth = 8
        elif arr.dtype == np.uint16:
            bit_depth = 16
        else:
            raise ValueError(f"[CTypes桥接] 仅支持 uint8 / uint16，实际 dtype={arr.dtype}")

        c_arr = np.ascontiguousarray(arr)
        view = WspImageView(
            data=c_arr.ctypes.data,
            width=int(w),
            height=int(h),
            stride=int(c_arr.strides[0]),
            bit_depth=bit_depth,
            channels=int(ch),
        )
        return c_arr, view

    @staticmethod
    def _view_to_gray_u8(view: WspImageView) -> np.ndarray:
        if not view.data or view.width <= 0 or view.height <= 0:
            raise RuntimeError("[CTypes桥接] C++ 返回空检测图视图")
        if view.bit_depth == 8:
            itemsize, np_dtype = 1, np.uint8
        elif view.bit_depth == 16:
            itemsize, np_dtype = 2, np.uint16
        else:
            raise RuntimeError(f"[CTypes桥接] 不支持的输出位深: {view.bit_depth}")

        row_bytes = view.width * view.channels * itemsize
        total_bytes = view.stride * view.height
        raw = np.frombuffer((ctypes.c_ubyte * total_bytes).from_address(view.data), dtype=np.uint8)
        rows = raw.reshape(view.height, view.stride)[:, :row_bytes]
        arr = np.frombuffer(rows.tobytes(), dtype=np_dtype)
        if view.channels == 1:
            out = arr.reshape(view.height, view.width).copy()
        else:
            out = arr.reshape(view.height, view.width, view.channels)[:, :, 0].copy()

        if out.dtype == np.uint16:
            out = np.clip(np.round(out.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
        return out

    def run_channels_arrays(
        self,
        channel_arrays: list[np.ndarray],
        refresh_yaml_fp: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        核心内存零落盘接口：直接传入 1~N 个 C-contiguous NumPy 灰度图数组，
        返回 (detect_u8, diag_dict)。严禁访问 display 羽化图。
        """
        if not channel_arrays:
            raise ValueError("[CTypes桥接] 输入通道数组列表不能为空")
        if refresh_yaml_fp:
            self.yaml_fp = compute_tiered_yaml_fingerprint(self.yaml_path)
            self.preprocess_yaml_sha256 = self.yaml_fp.full_yaml_sha256
            self.l1_pixel_sha256 = self.yaml_fp.l1_pixel_sha256
            self.l2_alert_sha256 = self.yaml_fp.l2_alert_sha256

        kept_arrays: list[np.ndarray] = []
        views_arr = (WspImageView * len(channel_arrays))()
        for idx, arr in enumerate(channel_arrays):
            c_arr, view = self._to_c_view(arr)
            kept_arrays.append(c_arr)  # 保持内存引用直至 C 调用结束
            views_arr[idx] = view

        handle = ctypes.c_void_p(None)
        summary = WspResultSummary()
        t0 = time.perf_counter()
        rc = int(
            self._lib.wsp_process_channels(
                views_arr,
                len(channel_arrays),
                str(self.yaml_path).encode("utf-8"),
                ctypes.byref(handle),
                ctypes.byref(summary),
            )
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        try:
            status_name_b = self._lib.wsp_status_name(int(summary.status_code))
            status_name = status_name_b.decode("utf-8", errors="replace") if status_name_b else f"STATUS_{summary.status_code}"
            msg = summary.message.decode("utf-8", errors="replace").strip("\x00")

            if rc != 0 or summary.is_hard_fuse_rejected or not handle.value:
                raise RuntimeError(
                    f"[CTypes桥接熔断] wsp_process_channels 失败 rc={rc} status={summary.status_code} ({status_name}): {msg}"
                )

            det_view = WspImageView()
            rc_det = int(self._lib.wsp_result_get_detect_image(handle, ctypes.byref(det_view)))
            if rc_det != 0:
                raise RuntimeError(f"[CTypes桥接熔断] 获取 detectImg 失败 rc={rc_det}")

            detect_u8 = self._view_to_gray_u8(det_view)

            stage1_shifts: list[float] = []
            stage2_offsets: list[list[float]] = []
            global_poses: list[list[float]] = []
            ch_mean: list[float] = []
            n_ch = int(summary.channel_count)
            for ci in range(n_ch):
                cd = WspChannelDiag()
                if int(self._lib.wsp_result_get_channel_diag(handle, ci, ctypes.byref(cd))) == 0:
                    stage1_shifts.append(round(float(cd.backlash_shift_x), 6))
                    ch_mean.append(round(float(cd.post_channel_mean), 4))
                    if ci > 0:
                        stage2_offsets.append([round(float(cd.overlap_dx), 6), round(float(cd.overlap_dy), 6)])
                px, py = ctypes.c_double(0.0), ctypes.c_double(0.0)
                if int(self._lib.wsp_result_get_channel_pose(handle, ci, ctypes.byref(px), ctypes.byref(py))) == 0:
                    global_poses.append([round(float(px.value), 6), round(float(py.value), 6)])

            diag = {
                "ok": True,
                "backend": "ctypes_dll_v2",
                "abi_version": self.abi_version,
                "status_code": int(summary.status_code),
                "status_name": status_name,
                "cpp_internal_ms": round(float(summary.total_time_ms), 3),
                "wall_elapsed_ms": round(wall_ms, 3),
                "step_x_um": float(summary.step_x_um),
                "step_y_um": float(summary.step_y_um),
                "output_shape": [int(detect_u8.shape[0]), int(detect_u8.shape[1])],
                "output_dtype": str(detect_u8.dtype),
                "stage1_shifts": stage1_shifts,
                "stage2_offsets": stage2_offsets,
                "global_poses": global_poses,
                "ch_mean": ch_mean,
                "quality_warning": bool(summary.quality_warning),
                "bubble_area_px": int(summary.bubble_area_px),
                "saturated_area_px": int(summary.saturated_area_px),
                "target_noise_sigma": round(float(summary.target_noise_sigma), 4),
                "preprocess_yaml_sha256": self.preprocess_yaml_sha256,
                "l1_pixel_sha256": self.l1_pixel_sha256,
                "l2_alert_sha256": self.l2_alert_sha256,
                "message": msg or "OK",
            }
            return detect_u8, diag
        finally:
            if handle.value:
                self._lib.wsp_result_destroy(handle)

    def run_single_array(self, raw_u8: np.ndarray, refresh_yaml_fp: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
        return self.run_channels_arrays([raw_u8], refresh_yaml_fp=refresh_yaml_fp)

    def run_single(
        self,
        image_path: str | Path,
        out_image_path: str | Path,
        full_fov: bool = False,
        extra_cli_args: list[str] | None = None,
    ) -> BridgeRunResult:
        return self._run_files_compat("single_file", [Path(image_path)], Path(out_image_path))

    def run_channels(
        self,
        channel_paths: list[str | Path],
        out_image_path: str | Path,
        topology: int | None = None,
        auto_overlap: bool = False,
        full_fov: bool = False,
        detect_mode: int | None = 0,
        extra_cli_args: list[str] | None = None,
    ) -> BridgeRunResult:
        if len(channel_paths) < 2:
            raise ValueError(f"四路/多路拼接模式至少需要 2 张通道图，当前仅传入 {len(channel_paths)} 张")
        return self._run_files_compat("four_channel_dir", [Path(p) for p in channel_paths], Path(out_image_path))

    def _run_files_compat(self, mode: str, input_paths: list[Path], out_image_path: Path) -> BridgeRunResult:
        if out_image_path.name.lower() in FORBIDDEN_OUTPUT_NAMES:
            raise ValueError(f"[CTypes桥接熔断] 禁止写出羽化展示图名称: {out_image_path.name}")
        arrays = [imread_gray_u8(p) for p in input_paths]
        detect_u8, diag = self.run_channels_arrays(arrays, refresh_yaml_fp=True)
        out_image_path.parent.mkdir(parents=True, exist_ok=True)
        imwrite_png(out_image_path, detect_u8)
        return BridgeRunResult(
            ok=True,
            mode=mode,
            input_paths=[str(p.resolve()) for p in input_paths],
            output_detect_path=str(out_image_path.resolve()),
            exe_path=str(self.dll_path),
            yaml_path=str(self.yaml_path),
            preprocess_yaml_sha256=self.preprocess_yaml_sha256,
            l1_pixel_sha256=self.l1_pixel_sha256,
            l2_alert_sha256=self.l2_alert_sha256,
            status_code=diag["status_code"],
            status_name=diag["status_name"],
            elapsed_ms=diag["wall_elapsed_ms"],
            output_shape=diag["output_shape"],
            output_dtype=diag["output_dtype"],
            stage1_shifts=diag["stage1_shifts"],
            stage2_offsets=diag["stage2_offsets"],
            global_poses=diag["global_poses"],
            ch_mean=diag["ch_mean"],
            quality_warning=diag["quality_warning"],
            bubble_area_px=diag["bubble_area_px"],
            saturated_area_px=diag["saturated_area_px"],
            target_noise_sigma=diag["target_noise_sigma"],
            diag_json_path=None,
            message=diag["message"],
        )
