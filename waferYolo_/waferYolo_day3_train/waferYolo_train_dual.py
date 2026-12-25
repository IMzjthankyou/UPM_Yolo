# -*- coding: utf-8 -*-
"""
waferYolo_train_dual.py — Day 3 双模型（YOLO11n-Seg & YOLO26n-Seg）GPU 隔离训练与轻度抗扰脚本

核心特性：
1. 默认读取 Day 2 基线（支持 --upstream 切换上游实验轨），强制校验并锁定
   hsv_h=0.0, hsv_s=0.0, perspective=0.0（单通道超声灰度与正射 C-scan 物理不变性）。
2. 自定义 WaferPerturbSegmentationTrainer（继承 Ultralytics SegmentationTrainer）：
   在训练 batch 预处理阶段注入「轻度预处理抗扰增强」（围绕 v2.5 基线做小幅高斯模糊 / 轻度 USM 锐化 /
   小幅探头增益与偏置漂移，零几何偏移、保护纯黑水槽、仅训练期生效、val 零扰动），提升探头与水温漂移鲁棒性。
3. 严格分目录 GPU 独立训练 out/<track>/yolo11n_seg/best.pt 与 out/<track>/yolo26n_seg/best.pt，
   支持 --model (yolo11n_seg|yolo26n_seg|both)、--exp <实验名>、--use-public-pretrain。
4. 训练结束后固定 conf=0.15 在验证集上实跑评测，输出分类 Recall/Precision 表（waferYolo_train_metrics.csv）、
   透传 preprocess_yaml_sha256 到 manifest.json，写 baseline 时自动冻结 baseline_sha256.json。
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.segment import SegmentationTrainer

_DAY3_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DAY3_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from waferYolo_bridge.waferYolo_common import (
    CLASS_NAMES,
    assert_baseline_not_frozen,
    compute_file_sha256,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    write_baseline_sha256,
)
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def _make_gaussian_kernel_2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """构造 5x5 归一化 2D 高斯卷积核（用于 GPU 训练期轻度模糊/USM 抗扰）。"""
    coords = torch.arange(-2, 3, device=device, dtype=dtype)
    g1d = torch.exp(-(coords ** 2) / (2.0 * max(1e-4, sigma) ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, 5, 5)


def apply_mild_preprocess_perturbation(
    imgs: torch.Tensor,
    cfg_perturb: dict[str, Any],
) -> tuple[torch.Tensor, int]:
    """
    在 GPU 上对训练 batch 图像 [B, 3, H, W] (float, [0, 1]) 施加轻度预处理抗扰：
    - 随机 50% 触发轻度模糊（模拟探头轻微失焦 / 水温声速漂移）
    - 或随机 50% 触发轻度 USM 锐化（模拟 usmAmount 轻微波动）
    - 叠加小幅探头增益/基线漂移，保持纯黑耦合水槽区 (<=0.02) 为 0，且三通道保持严格一致灰度。
    零几何形变，确保 YOLO-Seg 分割掩膜 100% 像素对齐。
    """
    prob = float(cfg_perturb.get("prob", 0.50))
    blur_lo, blur_hi = [float(x) for x in cfg_perturb.get("blur_sigma_range", [0.35, 0.85])]
    usm_lo, usm_hi = [float(x) for x in cfg_perturb.get("usm_amount_range", [0.15, 0.40])]
    gain_lo, gain_hi = [float(x) for x in cfg_perturb.get("gain_range", [0.94, 1.06])]
    bias_lo, bias_hi = [float(x) for x in cfg_perturb.get("bias_range", [-0.02, 0.02])]

    out = imgs.clone()
    bsz = out.shape[0]
    applied = 0

    for i in range(bsz):
        if float(torch.rand(1).item()) > prob:
            continue
        gray = out[i : i + 1, 0:1, :, :]  # [1, 1, H, W]
        active_mask = (gray > 0.02).to(gray.dtype)

        sigma = float(torch.empty(1).uniform_(blur_lo, blur_hi).item())
        kernel = _make_gaussian_kernel_2d(sigma, gray.device, gray.dtype)
        blurred = F.conv2d(F.pad(gray, (2, 2, 2, 2), mode="reflect"), kernel)

        if float(torch.rand(1).item()) < 0.5:
            # 模式 A：轻度失焦模糊
            pert = blurred
        else:
            # 模式 B：轻度 USM 锐化抖动（附带局部截断防过冲）
            amt = float(torch.empty(1).uniform_(usm_lo, usm_hi).item())
            pert = gray + amt * (gray - blurred)

        gain = float(torch.empty(1).uniform_(gain_lo, gain_hi).item())
        bias = float(torch.empty(1).uniform_(bias_lo, bias_hi).item())
        pert = torch.clamp(pert * gain + bias, 0.0, 1.0) * active_mask

        out[i : i + 1] = pert.repeat(1, 3, 1, 1)
        applied += 1

    return out, applied


def build_perturb_trainer_class(cfg_perturb: dict[str, Any], stats_sink: dict[str, int]):
    """动态构造绑定当前抗扰配置的 SegmentationTrainer 子类。"""
    enabled = bool(cfg_perturb.get("enabled", True))

    class WaferPerturbSegmentationTrainer(SegmentationTrainer):
        def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
            batch = super().preprocess_batch(batch)
            if enabled and getattr(self, "model", None) is not None and self.model.training:
                imgs_pert, cnt = apply_mild_preprocess_perturbation(batch["img"], cfg_perturb)
                batch["img"] = imgs_pert
                stats_sink["batches_seen"] += 1
                stats_sink["images_perturbed"] += cnt
            return batch

    return WaferPerturbSegmentationTrainer


def _train_one_model(
    model_key: str,
    init_weights: Path,
    dataset_yaml: Path,
    out_dir: Path,
    cfg_train: dict[str, Any],
    cfg_perturb: dict[str, Any],
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """在独立子目录 out_dir/<model_key>/ 中完整训练单个 YOLO-Seg 模型。"""
    model_dir = out_dir / model_key
    run_dir = model_dir / "train_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # 强制核验超声灰度与正射几何锁定项
    assert float(cfg_train["hsv_h"]) == 0.0, "hsv_h 必须锁定为 0.0"
    assert float(cfg_train["hsv_s"]) == 0.0, "hsv_s 必须锁定为 0.0"
    assert float(cfg_train["perspective"]) == 0.0, "perspective 必须锁定为 0.0"

    use_device = str(cfg_train.get("device", "0"))
    if not torch.cuda.is_available():
        use_device = "cpu"

    epochs = int(epochs_override if epochs_override is not None else cfg_train["epochs"])
    perturb_stats = {"batches_seen": 0, "images_perturbed": 0}
    trainer_cls = build_perturb_trainer_class(cfg_perturb, perturb_stats)

    overrides = {
        "task": "segment",
        "mode": "train",
        "model": str(init_weights),
        "data": str(dataset_yaml),
        "project": str(model_dir),
        "name": "train_run",
        "exist_ok": True,
        "imgsz": int(cfg_train["imgsz"]),
        "epochs": epochs,
        "batch": int(cfg_train["batch"]),
        "device": use_device,
        "workers": int(cfg_train.get("workers", 0)),
        "seed": int(cfg_train.get("seed", 20261222)),
        "deterministic": True,
        "patience": int(cfg_train.get("patience", 25)),
        "amp": bool(cfg_train.get("amp", True)),
        "cache": bool(cfg_train.get("cache", False)),
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": float(cfg_train.get("hsv_v", 0.12)),
        "perspective": 0.0,
        "degrees": float(cfg_train.get("degrees", 15.0)),
        "translate": float(cfg_train.get("translate", 0.10)),
        "scale": float(cfg_train.get("scale", 0.30)),
        "shear": float(cfg_train.get("shear", 0.0)),
        "flipud": float(cfg_train.get("flipud", 0.5)),
        "fliplr": float(cfg_train.get("fliplr", 0.5)),
        "mosaic": float(cfg_train.get("mosaic", 0.5)),
        "close_mosaic": int(cfg_train.get("close_mosaic", 10)),
        "mixup": float(cfg_train.get("mixup", 0.0)),
        "copy_paste": float(cfg_train.get("copy_paste", 0.0)),
        "plots": True,
        "verbose": False,
    }

    print(
        f"[Day 3] 开始独立训练 {model_key} | init={init_weights.name} | "
        f"epochs={epochs} | batch={overrides['batch']} | device={use_device} | "
        f"perturb_enabled={cfg_perturb.get('enabled', True)}"
    )
    # 记录训练前上游 labels 目录已有的 .cache 文件，训练后清理 Ultralytics 副作用缓存以防污染冻结的 Day 2 基线
    upstream_labels_dir = dataset_yaml.parent / "labels"
    pre_caches = set(upstream_labels_dir.glob("*.cache")) if upstream_labels_dir.is_dir() else set()
    t_start = datetime.now()
    trainer = trainer_cls(overrides=overrides)
    trainer.train()
    elapsed_sec = (datetime.now() - t_start).total_seconds()
    if upstream_labels_dir.is_dir():
        for cf in upstream_labels_dir.glob("*.cache"):
            if cf not in pre_caches:
                try:
                    cf.unlink()
                except OSError:
                    pass

    src_best = run_dir / "weights" / "best.pt"
    if not src_best.is_file():
        src_best = run_dir / "weights" / "last.pt"
    if not src_best.is_file():
        raise FileNotFoundError(f"训练未生成权重文件: {run_dir / 'weights'}")

    dst_best = model_dir / "best.pt"
    shutil.copy2(src_best, dst_best)

    # 释放 GPU 显存，确保双模型严格隔离互不干扰
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[Day 3] 完成训练 {model_key} -> {dst_best} | 耗时={elapsed_sec:.1f}s | "
        f"抗扰批次数={perturb_stats['batches_seen']} / 扰动样本数={perturb_stats['images_perturbed']}"
    )
    return {
        "model_key": model_key,
        "init_weights": str(init_weights),
        "best_pt_relpath": f"{model_key}/best.pt",
        "best_pt_sha256": compute_file_sha256(dst_best),
        "train_elapsed_sec": round(elapsed_sec, 2),
        "epochs": epochs,
        "perturbation_stats": perturb_stats,
    }


def _write_metrics_csv(csv_path: Path, eval_results: dict[str, dict[str, Any]]) -> None:
    """写出分类 Recall/Precision 汇总表（含 overall 与三类明细）。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model", "head_type", "conf", "scope",
        "gt", "pred", "tp", "fp", "fn",
        "recall", "precision", "f1",
        "pred_to_gt_ratio", "hard_neg_fp_boxes", "avg_infer_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mkey, ev in eval_results.items():
            writer.writerow({
                "model": mkey,
                "head_type": ev["head_type"],
                "conf": ev["conf"],
                "scope": "ALL",
                "gt": ev["total_gt"],
                "pred": ev["total_pred"],
                "tp": ev["total_tp"],
                "fp": ev["total_fp"],
                "fn": ev["total_fn"],
                "recall": ev["total_recall"],
                "precision": ev["total_precision"],
                "f1": ev["total_f1"],
                "pred_to_gt_ratio": ev["pred_to_gt_ratio"],
                "hard_neg_fp_boxes": ev["hard_neg_fp_boxes"],
                "avg_infer_ms": ev["avg_infer_ms"],
            })
            for cname, cm in ev["per_class"].items():
                writer.writerow({
                    "model": mkey,
                    "head_type": ev["head_type"],
                    "conf": ev["conf"],
                    "scope": cname,
                    "gt": cm["gt"],
                    "pred": cm["pred"],
                    "tp": cm["tp"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "recall": cm["recall"],
                    "precision": cm["precision"],
                    "f1": cm["f1"],
                    "pred_to_gt_ratio": round(cm["pred"] / max(1, cm["gt"]), 4),
                    "hard_neg_fp_boxes": "",
                    "avg_infer_ms": "",
                })


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 3: 双模型 GPU 隔离训练与轻度抗扰")
    parser.add_argument(
        "--config",
        default=str(_DAY3_DIR / "waferYolo_day3_config.yaml"),
        help="Day 3 配置文件路径",
    )
    parser.add_argument("--upstream", default=None, help="覆盖上游 Day 2 切块目录")
    parser.add_argument(
        "--model",
        default="both",
        choices=["both", "yolo11n_seg", "yolo26n_seg"],
        help="选择训练的模型（默认 both：双模型隔离全训）",
    )
    parser.add_argument("--exp", default=None, help="实验轨名称（不传写 out/baseline；传值写 out/<exp>）")
    parser.add_argument("--epochs", type=int, default=None, help="可选覆盖训练轮数（常用于实验轨快速验证）")
    parser.add_argument(
        "--use-public-pretrain",
        action="store_true",
        help="启用公开超声热身预训练权重（若本地存在则加载，否则安全回退到官方 COCO 权重不阻断）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY3_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    upstream_dir = resolve_project_path(args.upstream or cfg["upstream_dir"])
    up_manifest = load_json(upstream_dir / "manifest.json")
    dataset_yaml = upstream_dir / up_manifest["dataset_yaml_relpath"]
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"缺少上游 dataset.yaml: {dataset_yaml}")

    cfg_train = cfg["train"]
    cfg_perturb = cfg["preprocess_perturbation"]
    cfg_eval = cfg["eval"]

    selected_models = ["yolo11n_seg", "yolo26n_seg"] if args.model == "both" else [args.model]
    train_records: dict[str, Any] = {}
    eval_results: dict[str, dict[str, Any]] = {}
    public_pretrain_note = "disabled"

    if args.use_public_pretrain:
        ut_warmup_dir = _PROJECT_ROOT / "waferYolo_day1_data" / "out" / "public_ut_warmup"
        ut_pt = ut_warmup_dir / "warmup_best.pt"
        if ut_pt.is_file():
            public_pretrain_note = f"loaded:{ut_pt}"
        else:
            public_pretrain_note = "requested_but_no_local_public_ut_weights_fallback_to_official"
            print(f"[Day 3] --use-public-pretrain 未检测到本地公开热身权重 ({ut_pt})，安全回退官方预训练权重。")

    for mkey in selected_models:
        base_w = resolve_project_path(cfg["models"][mkey]["weights"])
        if args.use_public_pretrain:
            cand = _PROJECT_ROOT / "waferYolo_day1_data" / "out" / "public_ut_warmup" / f"{mkey}_warmup.pt"
            if cand.is_file():
                base_w = cand

        trec = _train_one_model(
            model_key=mkey,
            init_weights=base_w,
            dataset_yaml=dataset_yaml,
            out_dir=out_dir,
            cfg_train=cfg_train,
            cfg_perturb=cfg_perturb,
            epochs_override=args.epochs,
        )
        train_records[mkey] = trec

        ev = evaluate_model_on_val(
            weights_path=out_dir / trec["best_pt_relpath"],
            val_images_dir=upstream_dir / "images" / "val",
            val_labels_dir=upstream_dir / "labels" / "val",
            conf=float(cfg_eval["conf"]),
            iou_match=float(cfg_eval.get("iou_match", 0.45)),
            imgsz=int(cfg_train["imgsz"]),
            device=0 if torch.cuda.is_available() else "cpu",
            collect_details=False,
        )
        eval_results[mkey] = ev
        print(
            f"[Day 3 | {track} | {mkey}] val @conf={ev['conf']} | "
            f"Recall={ev['total_recall']:.4f} | Precision={ev['total_precision']:.4f} | "
            f"per_class_recall={{void:{ev['per_class']['void']['recall']:.4f}, "
            f"delam:{ev['per_class']['delam']['recall']:.4f}, "
            f"white_bump:{ev['per_class']['white_bump']['recall']:.4f}}} | "
            f"pred/gt={ev['total_pred']}/{ev['total_gt']} ({ev['pred_to_gt_ratio']}x) | "
            f"hn_fp={ev['hard_neg_fp_boxes']} | {ev['avg_infer_ms']} ms/tile"
        )

    csv_path = out_dir / "waferYolo_train_metrics.csv"
    _write_metrics_csv(csv_path, eval_results)

    manifest = {
        "schema": "waferYolo_day3_manifest_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day2_dir": str(upstream_dir),
        "pixel_size_um": float(up_manifest["pixel_size_um"]),
        "preprocess_exe_path": up_manifest["preprocess_exe_path"],
        "preprocess_yaml_path": up_manifest["preprocess_yaml_path"],
        "preprocess_yaml_sha256": up_manifest["preprocess_yaml_sha256"],
        "locked_augmentations": {
            "hsv_h": float(cfg_train["hsv_h"]),
            "hsv_s": float(cfg_train["hsv_s"]),
            "perspective": float(cfg_train["perspective"]),
        },
        "preprocess_perturbation": cfg_perturb,
        "public_pretrain_status": public_pretrain_note,
        "metrics_csv_relpath": "waferYolo_train_metrics.csv",
        "models": train_records,
        "val_eval_at_015": eval_results,
    }
    save_json(out_dir / "manifest.json", manifest)

    base_m_path = _DAY3_DIR / "out" / "baseline" / "manifest.json"
    if track != "baseline" and base_m_path.is_file():
        bm = load_json(base_m_path)
        save_json(
            out_dir / "exp_vs_baseline.json",
            {
                "exp_track": track,
                "baseline_eval": {
                    k: {
                        "total_recall": v["total_recall"],
                        "total_precision": v["total_precision"],
                        "pred_to_gt_ratio": v["pred_to_gt_ratio"],
                    }
                    for k, v in bm.get("val_eval_at_015", {}).items()
                },
                "exp_eval": {
                    k: {
                        "total_recall": v["total_recall"],
                        "total_precision": v["total_precision"],
                        "pred_to_gt_ratio": v["pred_to_gt_ratio"],
                    }
                    for k, v in eval_results.items()
                },
            },
        )
        print(f"[Day 3 | {track}] 已写出实验对比报告: {out_dir / 'exp_vs_baseline.json'}")

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 3 | baseline] 已冻结基线指纹: {sha_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
