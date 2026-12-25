# Day 5 v2 说明书：整片去重定量、分级 YAML 指纹锁与影子运行模式

---

## 一、人话讲明白（v2 解决的 2 个上线必踩大坑）

1. **坑 1：切块面积直接相加导致整片面积虚高 30%~80%**
   - 1280×1280 切 9 块 640×640，重叠带宽度 128~512 px，很多缺陷会被 2~4 块同时看到。
   - v2 新增 [waferYolo_wafer_stitch_quant.py](file:///E:/UPM_Yolo/waferYolo_v2_/waferYolo_day5_quant_onnx/waferYolo_wafer_stitch_quant.py)，把 9 块 ONNX 分割掩膜按 `origin_xy` 贴回整片晶圆全局画布做像素并集去重，生成 `waferYolo_wafer_level_report.csv` 与整片叠画图 `wafer_overlays/`，并直接对比未去重瓦片和的虚高幅度。
2. **坑 2：改一个告警日志参数也触发停线熔断 & 没有无痛上线缓冲期**
   - v2 引入**分级 YAML 指纹锁**（[waferYolo_yaml_policy.py](file:///E:/UPM_Yolo/waferYolo_v2_/waferYolo_bridge/waferYolo_yaml_policy.py)）：
     - 改 **L1 像素形态红线参数**（如 `usmAmount`/`bilateralSigmaColor`/`detectMode`）→ **`RED_ABORT` 红牌硬熔断**；
     - 仅改 **L2 告警门禁黄线参数**（如 `bubbleAlertAreaPx`/`blankMeanThreshold`）→ **`YELLOW_WARN` 黄牌告警，不停产线继续推理**。
   - 同时支持 **`--shadow-mode` 影子运行模式**：只做三区路由（`PASS / REVIEW / REJECT`）＋输入分布漂移监测（Z-Score）＋把灰区图抄送 `shadow_review_queue/`，绝不拦截机台。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
# 1. 导出双份 ONNX + 整片去重定量 + 分级 YAML 元数据
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day5_quant_onnx\waferYolo_quant_onnx.py

# 2. 正向验收
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day5_quant_onnx\waferYolo_verify_day5.py

# 3. 影子模式审计（不改基线，输出 waferYolo_shadow_audit.json 与灰区复判队列）
E:\UPM_Yolo\waferYolo_\.venv\Scripts\python.exe waferYolo_day5_quant_onnx\waferYolo_quant_onnx.py --shadow-mode --exp exp_shadow
```
