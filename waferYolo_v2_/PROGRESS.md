# PROGRESS.md — waferYolo_v2_ 产线级重构进度与指纹台账

## 升级完成总览（完全独立于原版 `E:\UPM_Yolo\waferYolo_\`，原版 5 份基线 100% 零改动）
- [x] 步骤 1：独立副本 `E:\UPM_Yolo\waferYolo_v2_\` + `waferYolo_yaml_policy.py`（78 L1 红线 + 8 L2 黄线）+ `waferYolo_schema.py`（全链路契约校验）+ 桥接升级
- [x] 步骤 2：Day 1 v2（48 片真走 C++ `v2.5` 4 路拼接，含 82 弱缺陷 + 105 跨缝缺陷 + 25% 硬负 + `hybrid_4ch_dir` 热插拔实测通过）
- [x] 步骤 3：Day 2 v2（透传整片几何 `wafer_geometries` 与切块 `origin_xy`）+ Day 3 v2（双模型完整 40 epochs GPU 实训 + 强化域漂移抗扰）
- [x] 步骤 4：Day 4 v2（6 档扫参 + 弱缺陷/跨缝拆分 + 三区置信路由 `PASS/REVIEW/REJECT`）+ Day 5 v2（整片坐标拼回去重定量 + 双 ONNX + 分级 YAML 锁 + `--shadow-mode`）
- [x] 步骤 5：`v1 vs v2` 同卷高难考卷实测对比（`waferYolo_v1_vs_v2_report.md`/`.csv`）+ 全链路隔离总验 `waferYolo_verify_isolated.py` 全绿

## v2 冻结指纹登记（SHA-256）
| 模块 / 脚本 | SHA-256 | 锁定时间 |
| :--- | :--- | :--- |
| `waferYolo_day1_data/waferYolo_verify_day1.py` | `8796ff453209a3947078b12e1e0d6477e081e223d492729dfce6a3f3ec7f44d2` | 2026-12-22 23:15 |
| `waferYolo_day2_tiling/waferYolo_verify_day2.py` | `ea3ac7b89c1f9823a520b3e896743b2f5425350c5f36c63ce0d6690438bfff26` | 2026-12-22 23:17 |
| `waferYolo_day3_train/waferYolo_verify_day3.py` | `f59681d95b32ba332abfbb7db383945884df2986db6c1a4e4f39ef38295989fc` | 2026-12-22 23:37 |
| `waferYolo_day4_eval/waferYolo_verify_day4.py` | `3b3be3d7f882fdadf85123343b203ac41a21c89350c2ab84877327e73de584de` | 2026-12-22 23:39 |
| `waferYolo_day5_quant_onnx/waferYolo_verify_day5.py` | `26362ae3ac32c82689fe90aee55bbc523b4f34b58292996aa3c99c1952f1de36` | 2026-12-22 23:39 |
| `waferYolo_verify_isolated.py` | `a6c5ff6cc3f4966037f0f53914c783034b93600f46b6c0c39d03d0ae72182b13` | 2026-12-22 23:39 |
| `waferYolo_day1_data/out/baseline/baseline_sha256.json` | `b650751a626bf106bca0a448471df20775fa10481313f7ae059d2c1672546708` | 2026-12-22 23:15 |
| `waferYolo_day2_tiling/out/baseline/baseline_sha256.json` | `6ffed5af9852b21b7703595533e1b45617456eac62d32012c628e0690c66d975` | 2026-12-22 23:17 |
| `waferYolo_day3_train/out/baseline/baseline_sha256.json` | `66c227ead8ffb0cd52eb74ca06e6c780011a57b8330b50ddc74cb58666acb271` | 2026-12-22 23:37 |
| `waferYolo_day4_eval/out/baseline/baseline_sha256.json` | `dc8bb5578b94ac6c8ff51f8747b88866b7325523e340f62ee3ba66eb20cb2f7d` | 2026-12-22 23:38 |
| `waferYolo_day5_quant_onnx/out/baseline/baseline_sha256.json` | `d2c33259d1287acd7b9e144c0c488ad64c02064af523ba8a710bb5db86582421` | 2026-12-22 23:38 |
