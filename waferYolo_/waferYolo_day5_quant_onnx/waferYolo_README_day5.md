# Day 5 说明书：物理面积定量、双 ONNX 导出与 YAML 指纹熔断锁

---

## 一、人话讲明白（为什么要算物理面积、为什么要给 ONNX 挂 YAML 指纹锁）

1. **像素面积 → 物理面积（`µm²`）与缺陷占比**：
   - 模型输出的只是“多少个像素有缺陷”。乘上机台物理步距平方（`6.0 µm/px × 6.0 µm/px = 36.0 µm²/px`），就能直接算出每片晶圆的空洞、分层、虚焊真实面积（`µm²`）以及占晶圆有效面积的百分比。
   - **关键细节**：采用**像素并集（Pixel Union）**统计总缺陷面积，同一物理像素绝不会被重叠掩膜重复算两次面积。
2. **为什么两份 `best.onnx` 必须分开解析？**
   - **`yolo11n_seg/best.onnx`**（常规检测头）：实测输出张量形状为 `(1, 39, 8400)` 与 `(1, 32, 160, 160)`（`39 = 4框 + 3类 + 32掩膜系数`），必须做 **类感知 NMS** 去重后再乘原型掩膜。
   - **`yolo26n_seg/best.onnx`**（免 NMS 端到端头 `Segment26`，`nms=False` 导出）：实测输出张量形状为 `(1, 1000, 38)` 与 `(1, 32, 160, 160)`（`38 = 4框xyxy + 1置信度 + 1类别号 + 32掩膜系数`），**零 NMS 直接按置信度过滤**即可恢复掩膜。
3. **YAML `SHA-256` 指纹强绑定熔断是什么？**
   - 导出 ONNX 时，把当前 C++ `v2.5` 预处理配置 `wafer_preprocess.yaml` 的 `SHA-256` 写死在 `waferYolo_model_meta.json`。
   - 每次 ONNX 推理前，先重新算一遍当前磁盘上预处理 YAML 的指纹；只要有人把 `usmAmount` 从 `0.8` 改成 `1.2`（哪怕只改一个数字！），指纹立刻对不上，程序**当场熔断报错拒绝推理**，绝不让不匹配的预处理参数悄悄污染产线定量数据。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
# 1. 导出双份 best.onnx、生成 waferYolo_model_meta.json 与物理面积定量表（写入 out/baseline/ 并冻结指纹）
.\.venv\Scripts\python.exe waferYolo_day5_quant_onnx\waferYolo_quant_onnx.py

# 2. 运行 Day 5 自动化验收（实跑双 .onnx 对比 .pt：类别一致、面积>0、总面积误差<=5%、YAML指纹核验）
.\.venv\Scripts\python.exe waferYolo_day5_quant_onnx\waferYolo_verify_day5.py

# 3. 运行根目录全链路双轨隔离总验（改单日配置跑进 out/exp_smoke/，确认全 out/baseline/ 指纹零变化且 5 天节点全绿）
.\.venv\Scripts\python.exe waferYolo_verify_isolated.py
```

---

## 三、实验与调参（关键参数调大/调小现象）

| 参数 (`waferYolo_day5_config.yaml`) | 默认值 | 调大后的现象 | 调小后的现象 |
| :--- | :--- | :--- | :--- |
| `pixel_size_um` | `6.0` | 单像素物理面积按平方放大（换真机台时按真实扫描步距填，如 `10.0 um/px` → `100 um²/px`） | 单像素物理面积按平方缩小 |
| `conf` | `0.15` | 过滤低分碎掩膜，统计面积略收敛、Precision 更高 | 保留更多边缘弱缺陷掩膜，防漏检更彻底 |
| `iou_nms`（仅常规头 YOLO11） | `0.70` | 容忍更近的相邻缺陷框（不易误删密排白凸点），但同缺陷偶发重叠框 | 抑框更激进，密排白凸点容易被误删 |

---

## 四、常见排错与领导亲验清单

### 常见排错
1. **报错 `[YAML指纹熔断] 当前预处理 YAML 指纹不匹配，禁止执行 ONNX 推理！`**：
   - 这是保护机制生效！请确认是谁改动了 `wafer_preprocess.yaml`。若确实需要升级预处理参数，请按 Day 1–5 走 `--exp <新版本名>` 重新过同源预处理、微调并导出新 `waferYolo_model_meta.json`。
2. **报错 `[输入尺寸熔断] 期望输入尺寸 (640, 640)`**：
   - 切勿直接把 1280×1280 整片晶圆塞给 640×640 的 ONNX；必须先经 Day 2 滑窗切块（640×640，重叠 128 px）再推理。

### 领导亲验（30 秒手检）
1. 打开 `waferYolo_day5_quant_onnx/out/baseline/waferYolo_model_meta.json`，确认 `preprocess_yaml_sha256`、`yolo11n_seg` 输出形状 `[1, 39, 8400]`（`standard_nms`）与 `yolo26n_seg` 输出形状 `[1, 1000, 38]`（`nms_free_end2end`）均清晰记录。
2. 打开 `waferYolo_day5_quant_onnx/out/baseline/waferYolo_onnx_vs_pt.json`，确认两份 ONNX 的 `total_area_err_pct` 均远低于 `5.0%` 且 `class_set_match_rate = 1.0`。
3. 执行 `waferYolo_verify_day5.py` 与根目录 `waferYolo_verify_isolated.py`，确认全部输出 `[PASS]`。
