# -*- coding: utf-8 -*-
"""
waferYolo_train_dual.py — Day 3 v2 双模型 40 epochs GPU 独立训练 + 强化域漂移抗扰
"""

from __future__ import annotations

import argparse
import csv
import gc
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
    assert_baseline_not_frozen,
    compute_file_sha256,
    load_json,
    load_yaml,
    resolve_out_dir,
    resolve_project_path,
    save_json,
    write_baseline_sha256,
)
from waferYolo_bridge.waferYolo_schema import assert_contract, extract_yaml_lineage
from waferYolo_day3_train.waferYolo_eval_utils import evaluate_model_on_val


def _make_gaussian_kernel_2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(-2, 3, device=device, dtype=dtype)
    g1d = torch.exp(-(coords ** 2) / (2.0 * max(1e-4, sigma) ** 2))
    g1d = g1d / g1d.sum()
    return torch.outer(g1d, g1d).view(1, 1, 5, 5)


def apply_strong_preprocess_perturbation(imgs: torch.Tensor, cfg_perturb: dict[str, Any]) -> tuple[torch.Tensor, int]:
    """v2 强化训练端域漂移抗扰（模糊/USM锐化/增益偏置/轻度散斑噪声，零几何偏移、保纯黑水槽）。"""
    prob = float(cfg_perturb.get("prob", 0.60))
    blur_lo, blur_hi = [float(x) for x in cfg_perturb.get("blur_sigma_range", [0.35, 1.20])]
    usm_lo, usm_hi = [float(x) for x in cfg_perturb.get("usm_amount_range", [0.15, 0.55])]
    gain_lo, gain_hi = [float(x) for x in cfg_perturb.get("gain_range", [0.88, 1.12])]
    bias_lo, bias_hi = [float(x) for x in cfg_perturb.get("bias_range", [-0.04, 0.04])]
    n_lo, n_hi = [float(x) for x in cfg_perturb.get("extra_noise_sigma_range", [0.0, 0.018])]

    out = imgs.clone()
    applied = 0
    for i in range(out.shape[0]):
        if float(torch.rand(1).item()) > prob:
            continue
        gray = out[i : i + 1, 0:1, :, :]
        active = (gray > 0.02).to(gray.dtype)
        sigma = float(torch.empty(1).uniform_(blur_lo, blur_hi).item())
        kernel = _make_gaussian_kernel_2d(sigma, gray.device, gray.dtype)
        blurred = F.conv2d(F.pad(gray, (2, 2, 2, 2), mode="reflect"), kernel)

        if float(torch.rand(1).item()) < 0.5:
            pert = blurred
        else:
            amt = float(torch.empty(1).uniform_(usm_lo, usm_hi).item())
            pert = gray + amt * (gray - blurred)

        gain = float(torch.empty(1).uniform_(gain_lo, gain_hi).item())
        bias = float(torch.empty(1).uniform_(bias_lo, bias_hi).item())
        nsig = float(torch.empty(1).uniform_(n_lo, n_hi).item())
        if nsig > 1e-4:
            pert = pert + torch.randn_like(pert) * nsig
        pert = torch.clamp(pert * gain + bias, 0.0, 1.0) * active
        out[i : i + 1] = pert.repeat(1, 3, 1, 1)
        applied += 1
    return out, applied


def build_perturb_trainer_class(cfg_perturb: dict[str, Any], stats_sink: dict[str, int]):
    enabled = bool(cfg_perturb.get("enabled", True))

    class WaferV2PerturbSegmentationTrainer(SegmentationTrainer):
        def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
            batch = super().preprocess_batch(batch)
            if enabled and getattr(self, "model", None) is not None and self.model.training:
                imgs_pert, cnt = apply_strong_preprocess_perturbation(batch["img"], cfg_perturb)
                batch["img"] = imgs_pert
                stats_sink["batches_seen"] += 1
                stats_sink["images_perturbed"] += cnt
            return batch

    return WaferV2PerturbSegmentationTrainer


def _train_one_model(
    model_key: str,
    init_weights: Path,
    dataset_yaml: Path,
    out_dir: Path,
    cfg_train: dict[str, Any],
    cfg_perturb: dict[str, Any],
    epochs_override: int | None = None,
) -> dict[str, Any]:
    model_dir = out_dir / model_key
    run_dir = model_dir / "train_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    assert float(cfg_train["hsv_h"]) == 0.0
    assert float(cfg_train["hsv_s"]) == 0.0
    assert float(cfg_train["perspective"]) == 0.0

    use_device = str(cfg_train.get("device", "0")) if torch.cuda.is_available() else "cpu"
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
        "hsv_v": float(cfg_train.get("hsv_v", 0.16)),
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

    upstream_labels_dir = dataset_yaml.parent / "labels"
    pre_caches = set(upstream_labels_dir.glob("*.cache")) if upstream_labels_dir.is_dir() else set()
    print(f"[Day 3 v2] 开始 GPU 独立训练 {model_key} | epochs={epochs} | batch={overrides['batch']} | device={use_device}")
    t0 = datetime.now()
    trainer = trainer_cls(overrides=overrides)
    trainer.train()
    elapsed_sec = (datetime.now() - t0).total_seconds()

    # 自动清理 Ultralytics 副作用 .cache 文件，保护上游冻结 Day 2 基线零新增污染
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
    dst_best = model_dir / "best.pt"
    shutil.copy2(src_best, dst_best)

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Day 3 v2] 完成 {model_key} -> {dst_best} | 耗时={elapsed_sec:.1f}s | 扰动样本={perturb_stats['images_perturbed']}")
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
    fieldnames = [
        "model", "head_type", "conf", "scope",
        "gt", "pred", "tp", "fp", "fn",
        "recall", "precision", "f1",
        "weak_recall", "cross_seam_recall",
        "pred_to_gt_ratio", "hard_neg_fp_boxes", "fp_per_wafer", "avg_infer_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for mkey, ev in eval_results.items():
            w.writerow({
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
                "weak_recall": ev["weak_recall"],
                "cross_seam_recall": ev["cross_seam_recall"],
                "pred_to_gt_ratio": ev["pred_to_gt_ratio"],
                "hard_neg_fp_boxes": ev["hard_neg_fp_boxes"],
                "fp_per_wafer": ev["fp_per_wafer"],
                "avg_infer_ms": ev["avg_infer_ms"],
            })
            for cname, cm in ev["per_class"].items():
                w.writerow({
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
                    "weak_recall": "",
                    "cross_seam_recall": "",
                    "pred_to_gt_ratio": round(cm["pred"] / max(1, cm["gt"]), 4),
                    "hard_neg_fp_boxes": "",
                    "fp_per_wafer": "",
                    "avg_infer_ms": "",
                })


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day 3 v2: 4 路高难考卷双模型 GPU 训练")
    parser.add_argument("--config", default=str(_DAY3_DIR / "waferYolo_day3_config.yaml"))
    parser.add_argument("--upstream", default=None)
    parser.add_argument("--model", default="both", choices=["both", "yolo11n_seg", "yolo26n_seg"])
    parser.add_argument("--exp", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_yaml(cfg_path)

    out_dir, track = resolve_out_dir(_DAY3_DIR, args.exp)
    assert_baseline_not_frozen(out_dir, track)

    upstream_dir = resolve_project_path(args.upstream or cfg["upstream_dir"])
    up_m = load_json(upstream_dir / "manifest.json")
    assert_contract(up_m, "waferYolo_day2_manifest_v2")
    lineage = extract_yaml_lineage(up_m)
    dataset_yaml = upstream_dir / up_m["dataset_yaml_relpath"]

    tile_tags_by_id = {t["tile_id"]: t.get("instance_tags", []) for t in up_m.get("tiles", [])}
    hn_wafers = {wid for wid, g in up_m.get("wafer_geometries", {}).items() if g.get("is_hard_negative")}

    selected = ["yolo11n_seg", "yolo26n_seg"] if args.model == "both" else [args.model]
    train_records: dict[str, Any] = {}
    eval_results: dict[str, dict[str, Any]] = {}

    for mkey in selected:
        init_w = resolve_project_path(cfg["models"][mkey]["weights"])
        trec = _train_one_model(
            model_key=mkey,
            init_weights=init_w,
            dataset_yaml=dataset_yaml,
            out_dir=out_dir,
            cfg_train=cfg["train"],
            cfg_perturb=cfg["preprocess_perturbation"],
            epochs_override=args.epochs,
        )
        train_records[mkey] = trec

        ev = evaluate_model_on_val(
            weights_path=out_dir / trec["best_pt_relpath"],
            val_images_dir=upstream_dir / "images" / "val",
            val_labels_dir=upstream_dir / "labels" / "val",
            conf=float(cfg["eval"]["conf"]),
            iou_match=float(cfg["eval"].get("iou_match", 0.45)),
            imgsz=int(cfg["train"]["imgsz"]),
            device=0 if torch.cuda.is_available() else "cpu",
            collect_details=False,
            tile_tags_by_id=tile_tags_by_id,
            hn_wafer_ids=hn_wafers,
        )
        eval_results[mkey] = ev
        print(
            f"[Day 3 v2 | {track} | {mkey}] val @0.15 | R={ev['total_recall']:.4f} P={ev['total_precision']:.4f} | "
            f"weak_R={ev['weak_recall']:.4f} ({ev['weak_tp']}/{ev['weak_gt']}) | "
            f"seam_R={ev['cross_seam_recall']:.4f} ({ev['cross_seam_tp']}/{ev['cross_seam_gt']}) | "
            f"HN_FP={ev['hard_neg_fp_boxes']} FP/Wafer={ev['fp_per_wafer']}"
        )

    _write_metrics_csv(out_dir / "waferYolo_train_metrics.csv", eval_results)

    manifest = {
        "schema": "waferYolo_day3_manifest_v2",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "track": track,
        "config_path": str(cfg_path),
        "upstream_day2_dir": str(upstream_dir),
        "pixel_size_um": float(up_m["pixel_size_um"]),
        **lineage,
        "locked_augmentations": {
            "hsv_h": float(cfg["train"]["hsv_h"]),
            "hsv_s": float(cfg["train"]["hsv_s"]),
            "perspective": float(cfg["train"]["perspective"]),
        },
        "preprocess_perturbation": cfg["preprocess_perturbation"],
        "metrics_csv_relpath": "waferYolo_train_metrics.csv",
        "models": train_records,
        "val_eval_at_015": eval_results,
    }
    assert_contract(manifest, "waferYolo_day3_manifest_v2")
    save_json(out_dir / "manifest.json", manifest)

    if track == "baseline":
        sha_file = write_baseline_sha256(out_dir)
        print(f"[Day 3 v2 | baseline] 已冻结基线指纹: {sha_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
