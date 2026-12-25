# waferYolo_v2_ — 产线级重构版晶圆超声 C-scan YOLO-Seg 工程

> 本目录是原版 `E:\UPM_Yolo\waferYolo_\` 的完全独立重构副本（原版及桌面只读 `v2.5` 零改动），针对真实工业部署复盘暴露的三大硬伤完成了系统性工程升级。

## 一、v2 三大产线级升级

1. **4 路拼接物理考卷 + 真实 4 路良品混合注入接口（治“合成捷径与域鸿沟”）**：
   - Day 1 全部 48 片晶圆真走 C++ `v2.5` 4 路拼接全链路（锯齿、通道衰减、水距斜坡、异质散斑、机械偏移、跨缝缺陷），移除统一黑环捷径并引入 38% 弱对比度微缺陷（`+24~+45 gray`）与良性亮铜点硬负干扰。
   - 正式开放 `--mode hybrid_4ch_dir` 热插拔接口：接入 20～50 片真实机台 4 路良品目录即可直接在其底板上跨通道一致注入缺陷并生成同源训练集。
2. **整片晶圆级坐标拼回与去重面积定量（治“滑窗重叠重复计面积”）**：
   - 新增 [waferYolo_wafer_stitch_quant.py](file:///E:/UPM_Yolo/waferYolo_v2_/waferYolo_day5_quant_onnx/waferYolo_wafer_stitch_quant.py)，将全部切块掩膜按 `origin_xy` 贴回整片晶圆画布做全局并集去重，输出 `waferYolo_wafer_level_report.csv` 与整片叠画图，彻底消除重叠带面积虚高。
3. **分级 YAML 指纹锁 + 三区置信路由 + 影子运行模式（治“产线摩擦与告警疲劳”）**：
   - [waferYolo_yaml_policy.py](file:///E:/UPM_Yolo/waferYolo_v2_/waferYolo_bridge/waferYolo_yaml_policy.py)：**L1 像素红线组**（如 `usmAmount`）改动触发红牌硬熔断；**L2 告警黄线组**（如 `bubbleAlertAreaPx`）改动仅打黄牌日志，放行不停线。
   - Day 4 新增三区路由 `waferYolo_triage_policy.json`（`PASS / REVIEW / REJECT` + `FP/Wafer`），Day 5 新增 `--shadow-mode` 影子审计与输入漂移监测（Z-Score）。
   - 新增 [waferYolo_schema.py](file:///E:/UPM_Yolo/waferYolo_v2_/waferYolo_bridge/waferYolo_schema.py) 强校验 Day 1–5 上下游 JSON 契约，消除隐式字段假设。

## 二、一键复验命令（只读复用原版 `.venv`）

```powershell
Set-Location E:\UPM_Yolo\waferYolo_v2_
$py = 'E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe'

# 逐日验收
& $py waferYolo_day1_data\waferYolo_verify_day1.py
& $py waferYolo_day2_tiling\waferYolo_verify_day2.py
& $py waferYolo_day3_train\waferYolo_verify_day3.py
& $py waferYolo_day4_eval\waferYolo_verify_day4.py
& $py waferYolo_day5_quant_onnx\waferYolo_verify_day5.py

# 全链路隔离 + L1红牌/L2黄牌 + 影子模式 + 原版零改动总验
& $py waferYolo_verify_isolated.py

# 原版 v1 vs 改造版 v2 同卷高难考卷实测对比
& $py waferYolo_compare_v1_vs_v2.py
```
