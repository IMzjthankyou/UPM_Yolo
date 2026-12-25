# Day 3 说明书：双模型（YOLO11n-Seg vs YOLO26n-Seg）GPU 隔离训练与轻度抗扰

---

## 一、人话讲明白（为什么锁参数、为什么加轻度抗扰、YOLO11 与 YOLO26 核心区别）

### 1. 为什么要锁死 `hsv_h=0.0`、`hsv_s=0.0`、`perspective=0.0`？
- **色相 `hsv_h` / 饱和度 `hsv_s` 必须为 0**：超声 C-scan 图是单通道灰阶反射强度图，根本没有红黄蓝颜色概念，开色相/饱和度扰动纯属无效或乱改通道。
- **透视畸变 `perspective` 必须为 0**：超声探头是垂直晶圆表面做二维正射扫描的，不会像手机斜着拍马路那样出现“近大远小”的梯形透视变形；开启透视会把圆形空洞拉歪、破坏后续面积定量精度。

### 2. 为什么要加“训练端轻度预处理抗扰”？
- 产线机台跑久了，耦合水温会有波动、探头长期工作会轻微失焦，或者 C++ `v2.5` 的锐化效果会在极小范围内漂移。
- 我们不改变验证集（验证集 100% 保持原汁原味 C++ `v2.5` 基线输出），只在**训练阶段**按 50% 概率对图像施加轻微高斯模糊（`sigma=0.35~0.85`）或轻微 USM 锐化（`amount=0.15~0.40`）＋小幅探头增益/基线漂移（`±6%`），而且**零几何平移**。这样训出来的模型既能锁住 50% 过渡带边界，又能免疫机台轻度漂移。

### 3. YOLO11n-Seg（需 NMS 去重框）与 YOLO26n-Seg（免 NMS 端到端）有何本质差异？
- **YOLO11n-Seg（常规多候选头 `Segment`）**：
  - 采用一对多（one-to-many）标签分配，同一个空洞周围会有好几个相邻锚点同时给出高分预测框（原始输出类似 `(1, 4+3+32, 8400)`）。
  - 推理后**必须做 NMS（非极大值抑制）**，把重叠度高的重复框压成一个。如果两个相邻白凸点贴得很近，NMS 的 `iou` 阈值没调好，就可能把其中一个白凸点错删（漏检）或留下叠框（误杀）。
- **YOLO26n-Seg（免 NMS 端到端头 `Segment26`）**：
  - 内置 `one2one` 双分支蒸馏与无 DFL 轻量化回归（`reg_max=1`），训练阶段就逼迫网络对每个真实缺陷**只输出唯一一个最高分预测框**。
  - 推理/导出 ONNX 时免去手写 NMS 后处理步骤（直接按置信度过滤即可，例如 `(1, 300, 38)`），后处理更干净、延迟更稳定，在密集白凸点场景下不会因为 NMS 阈值误删邻近缺陷。

---

## 二、一键执行命令（Windows PowerShell）

```powershell
# 1. GPU 双模型隔离训练（默认读 Day 2 基线，分别输出到 out/baseline/yolo11n_seg/ 与 yolo26n_seg/）
.\.venv\Scripts\python.exe waferYolo_day3_train\waferYolo_train_dual.py

# 2. 固定 conf=0.15 自动化验收（实跑两份 best.pt 推 val，硬卡总/三类 Recall 与预测数<=3x）
.\.venv\Scripts\python.exe waferYolo_day3_train\waferYolo_verify_day3.py

# 3. 单独训练某一个模型进实验轨（绝不碰 out/baseline/）
.\.venv\Scripts\python.exe waferYolo_day3_train\waferYolo_train_dual.py --model yolo26n_seg --exp exp_e60 --epochs 60
```

---

## 三、实验与调参（关键参数调大/调小现象）

| 参数 (`waferYolo_day3_config.yaml`) | 默认值 | 调大后的现象 | 调小后的现象 |
| :--- | :--- | :--- | :--- |
| `train.epochs` | `40` | 收敛更充分、小空洞边界更紧，但过大会在小数据上过拟合背景散斑 | 训练快，但白凸点/微空洞容易欠拟合导致召回率不达标 |
| `train.batch` | `8` | 梯度更稳、速度略快，但在 6 GB 显存上调到 `16+` 容易触发 CUDA OOM | 更省显存，但 BN 统计波动略大 |
| `preprocess_perturbation.prob` | `0.50` | 抗水温/探头漂移能力更强，但过高（如 `0.95`）会拉低在标准基线上的极限精度 | 更贴合当前固定参数，但换机台/水温漂移时容易掉点 |
| `blur_sigma_range` | `[0.35, 0.85]` | 调到 `>1.5` 会把小空洞与白凸点糊平、导致召回下降 | 调到 `<0.2` 几乎无抗扰作用 |
| `mosaic` | `0.5` | 增加小目标拼图多样性，但过高会破坏晶圆整体 Die 阵列上下文 | 保留完整晶圆结构，但小样本场景泛化略弱 |

---

## 四、常见排错与领导亲验清单

### 常见排错
1. **CUDA Out of Memory（显存不足）**：
   - 将 `waferYolo_day3_config.yaml` 中 `train.batch` 从 `8` 降至 `4`，并确保 `workers: 0`、`amp: true`。
2. **报错 `[防作弊熔断] yolo11n_seg 与 yolo26n_seg 权重 SHA-256 完全相同`**：
   - 严禁把同一份权重复制成两份目录冒充双模型；必须通过 `--model both` 或分别运行两次完整训练。
3. **验证集 `void` 召回略低于 0.85**：
   - 先看 Day 2 的 `overlays/` 检查标签是否对准 50% 过渡带，再适当增大 `epochs`（如 `50`）或微降 `blur_sigma_range` 上限。

### 领导亲验（30 秒手检）
1. 打开 `waferYolo_day3_train/out/baseline/waferYolo_train_metrics.csv`，核对 `yolo11n_seg` 与 `yolo26n_seg` 在固定 `conf=0.15` 下的总 Recall、三类 Recall（`delam/white_bump >= 0.90`, `void >= 0.85`）与 `pred_to_gt_ratio <= 3.0`。
2. 打开两个目录各自的 `train_run/results.png`，确认两条损失曲线平滑下降、两套模型确实独立训练。
3. 执行 `.\.venv\Scripts\python.exe waferYolo_day3_train\waferYolo_verify_day3.py`，看到 `[PASS] Day 3 验收全部通过` 即可进入 Day 4。
