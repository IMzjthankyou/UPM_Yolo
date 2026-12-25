# -*- coding: utf-8 -*-
"""
waferYolo_ 全局公共工具模块：
- UTF-8（无 BOM）JSON/YAML 读写
- 文件与目录 SHA-256 指纹计算及 baseline_sha256.json 锁定/核验
- Windows 中文路径安全的 OpenCV PNG 读写
- 双轨目录（out/baseline 与 out/<exp>）统一解析
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V25_ROOT = PROJECT_ROOT / "waferYolo_preprocess_v2.5"
DEFAULT_V25_EXE = DEFAULT_V25_ROOT / "build" / "wafer_preprocess_cli.exe"
DEFAULT_V25_YAML = DEFAULT_V25_ROOT / "config" / "wafer_preprocess.yaml"
DEFAULT_OPENCV_BIN = Path(r"D:\opencv\build\x64\vc16\bin")

CLASS_NAMES = {
    0: "void",
    1: "delam",
    2: "white_bump",
}

CLASS_NAMES_CN = {
    0: "空洞(void)",
    1: "分层(delam)",
    2: "虚焊/白凸点(white_bump)",
}


def compute_file_sha256(path: str | Path) -> str:
    """计算单个文件的 SHA-256 十六进制小写指纹。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"无法计算 SHA-256，文件不存在: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """以 UTF-8 读取标准 YAML 配置文件。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"YAML 配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def save_yaml(path: str | Path, data: dict[str, Any]) -> None:
    """以 UTF-8（无 BOM）写出 YAML 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def load_json(path: str | Path) -> Any:
    """以 UTF-8 读取 JSON 文件。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON 文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any) -> None:
    """以 UTF-8（无 BOM）写出格式化的 JSON 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def imread_gray_u8(path: str | Path) -> np.ndarray:
    """兼容 Windows 中文路径的图像读取（保持原始位深与通道）。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"图像文件不存在: {p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"OpenCV 无法解码图像: {p}")
    return img


def imwrite_png(path: str | Path, img: np.ndarray) -> None:
    """兼容 Windows 中文路径的 PNG 无损写出。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {p}")
    buf.tofile(str(p))


def resolve_out_dir(module_dir: Path, exp_name: str | None) -> tuple[Path, str]:
    """
    双轨输出目录解析：
    - exp_name 为空 -> out/baseline
    - exp_name 非空 -> out/<exp_name>（若未带 exp_ 前缀则保留用户传入名）
    """
    track = "baseline" if not exp_name else exp_name.strip()
    if not track:
        track = "baseline"
    out_dir = module_dir / "out" / track
    return out_dir, track


def assert_baseline_not_frozen(out_dir: Path, track: str) -> None:
    """若目标为 baseline 且已存在 baseline_sha256.json，则拒绝覆盖以保护冻结基线。"""
    if track == "baseline" and (out_dir / "baseline_sha256.json").is_file():
        raise RuntimeError(
            f"[基线保护熔断] 目录 {out_dir} 已锁定 baseline_sha256.json，禁止覆盖！"
            f"请使用 --exp <实验名> 写入独立实验轨。"
        )


def write_baseline_sha256(baseline_dir: str | Path) -> Path:
    """
    扫描 baseline_dir 下所有文件（排除 baseline_sha256.json 自身），
    计算相对路径 -> SHA-256 映射并写出 baseline_sha256.json。
    """
    bdir = Path(baseline_dir).resolve()
    files_map: dict[str, str] = {}
    for p in sorted(bdir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "baseline_sha256.json":
            continue
        rel = p.relative_to(bdir).as_posix()
        files_map[rel] = compute_file_sha256(p)

    payload = {
        "schema": "waferYolo_baseline_sha256_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_dir": str(bdir),
        "file_count": len(files_map),
        "files": files_map,
    }
    out_path = bdir / "baseline_sha256.json"
    save_json(out_path, payload)
    return out_path


def verify_baseline_sha256(baseline_dir: str | Path) -> tuple[bool, list[str]]:
    """
    严格核验 baseline_dir 下全部文件与 baseline_sha256.json 一致（无篡改、无缺失、无新增污染）。
    返回 (ok, errors)。
    """
    bdir = Path(baseline_dir).resolve()
    manifest_path = bdir / "baseline_sha256.json"
    if not manifest_path.is_file():
        return False, [f"缺少基线指纹文件: {manifest_path}"]
    data = load_json(manifest_path)
    expected: dict[str, str] = data.get("files", {})
    errors: list[str] = []

    actual_files: set[str] = set()
    for p in sorted(bdir.rglob("*")):
        if not p.is_file() or p.name == "baseline_sha256.json":
            continue
        rel = p.relative_to(bdir).as_posix()
        actual_files.add(rel)
        if rel not in expected:
            errors.append(f"基线目录出现未登记新增文件: {rel}")
            continue
        actual_hash = compute_file_sha256(p)
        if actual_hash != expected[rel]:
            errors.append(f"基线文件指纹被篡改: {rel} (expected={expected[rel][:12]}, actual={actual_hash[:12]})")

    for rel in sorted(expected.keys()):
        if rel not in actual_files:
            errors.append(f"基线文件缺失: {rel}")

    return len(errors) == 0, errors


def resolve_project_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """将配置中的相对路径解析为绝对路径（优先相对 base_dir，其次相对 PROJECT_ROOT）。"""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if base_dir is not None:
        cand = (base_dir / p).resolve()
        if cand.exists():
            return cand
    return (PROJECT_ROOT / p).resolve()
