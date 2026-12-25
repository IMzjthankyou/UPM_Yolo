# Day 1 说明书：热插拔 C++ 同源预处理桥接 + 缺陷判据卡 + 合成数据集

---

## 一、人话讲明白（今天干了什么、为什么要这么做）

在超声 C-scan 缺陷检测里，最容易踩的坑叫 **“训练和产线图像不是同一个预处理算出来的”**：
- 产线机台吐出来的原始超声图，要先经过 `wafer_cscan_preprocess_v2.5`（去往复锯齿、4 路拼接、亮度均衡、双边滤波保边去噪 + 防过冲 USM 锐化），吐出 `wafer_detect_8bit.png`。
- 如果训练 YOLO 的时候直接喂未预处理的生图，或者误拿了给人类看的羽化展示图 `wafer_display_8bit.png`，模型上线后边界会漂、漏检会飙升、面积定量会不准。

所以 Day 1 做了三件打地基的事：
1. **造了一个“热插拔电源转接头”（`waferYolo_preprocess_bridge.py`）**：Python 不重写任何 C++ 滤波公式，而是黑盒调用只读副本 `waferYolo_preprocess_v2.5/build/wafer_preprocess_cli.exe`；强制**只拿 `wafer_detect_8bit.png`**，并且给当下使用的 `wafer_preprocess.yaml` 算一个 **SHA-256 文件指纹**（类似防伪二维码），只要以后谁偷偷改了锐化参数，下游马上报警熔断。
2. **明确了“三类真缺陷 vs 三类假缺陷（硬负样本）”的判据卡**：把空洞、分层、虚焊和容易误报的铜框、暗边、散斑讲清楚。
3. **生成了 48 张 1280×1280 同源晶圆训练图（含 25% 纯硬负空标签图）**：每张都先画原始超声物理图，再逐张真正跑一遍 C++ `v2.5` 单图模式，且核验奇偶行偏移为 `0.00 px`，保证标签多边形和像素 **100% 对齐**。

---

## 二、一键执行命令（Windows PowerShell）

以下命令均在根目录 `E:\UPM_Yolo\waferYolo_` 下执行（使用隔离环境 `.venv`）：

```powershell
# 1. 生成 Day 1 基线同源数据集（48张，写入 out/baseline/ 并冻结 baseline_sha256.json）
.\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_gen_synth.py

# 2. 运行 Day 1 自动化验收（校验同源输出、3类样本、>=20%空标签、坐标范围、假分层无正框、单图+4路热插拔实测）
.\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_verify_day1.py

# 3. 单独体验热插拔桥接：外部单图模式 / 四路拼接模式
.\.venv\Scripts\python.exe waferYolo_bridge\waferYolo_preprocess_bridge.py `
  --mode single_file --input waferYolo_day1_data\fixtures\fixture_01_void.png --out-dir waferYolo_day1_data\out\demo_single

.\.venv\Scripts\python.exe waferYolo_bridge\waferYolo_preprocess_bridge.py `
  --mode four_channel_dir --input waferYolo_day1_data\fixtures\sample_4ch --out-dir waferYolo_day1_data\out\demo_4ch

# 4. 可插拔公开超声数据集热身导入（断网不阻主线；有本地图像时自动走 --full-fov 同源预处理）
.\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_import_ut.py --dataset tsam400
```

---

## 三、实验与调参（含三类缺陷与硬负样本判据卡）

### 1. 三类真缺陷与硬负样本判据卡（贴合 50% 过渡带标注规范）

| 类别 / 编号 | 中文名 | 典型超声 C-scan 物理形态 | 标注规则（50% 过渡带贴合） | 关键参数调大/调小现象 |
| :--- | :--- | :--- | :--- | :--- |
| `0: void` | 空洞 | 硅片/底填层内孤立的圆润或微椭圆亮白反射斑（直径约 30–56 px，约 180–336 µm），外缘紧贴细黑声学干涉环 | 多边形紧贴亮白核心与周围基底灰度的 **50% 半高过渡带**，不把外侧细黑线包进去 | `focal_spot_sigma_px` 调大→边缘变糊、小空洞更难认；调小→边缘过锐偏理想化 |
| `1: delam` | 分层 | 大面积不规则多叶瓣/新月形亮白空气间隙剥离区（跨度约 62–132 px），内部有轻微回波起伏，外缘带细黑干涉线 | 沿完整剥离区 50% 半高外轮廓圈出封闭多边形 | `dark_rim_strength` 调大→真缺陷与铜框对比更强但易过度突出；调小→边界变弱 |
| `2: white_bump` | 虚焊/白凸点 | 严格出现在 Die 内规则微凸点阵列格点上的高亮白色凸点（直径约 16–20 px），周围是中等灰度的正常微凸点阵 | 紧贴高亮白凸点 50% 半高圆形边界圈出 | `bump_pitch_px` 调小→凸点更密、相邻易粘连；调大→稀疏易与小空洞混淆 |
| **硬负样本（空 `.txt`）** | 铜框假分层 | 规整矩形引线框/铜环强反射（灰度 166–190，直角边界清晰，**无声学细黑线**） | **严禁画正框**，纯硬负图配 0 字节空 `.txt` | `hard_negative_ratio` 调大（如 0.35）→压误杀但减少正缺陷数；调小（<0.15）→铜框易误报 |
| **硬负样本（空 `.txt`）** | 暗边衰减 | 晶圆外圆倒角区声波散射形成的暗带（灰度 24–54） | **严禁画正框** | — |
| **硬负样本（空 `.txt`）** | 声学散斑 | 焦斑尺度的空间相关颗粒噪点 + 正常 Die 切割道/RDL 走线 | **严禁画正框** | `speckle_sigma` 调大→背景更花、弱空洞召回下降；调小→抗噪泛化变差 |

### 2. 双轨实验示范（不动 `out/baseline/`，独立写 `out/exp_xxx/`）

```powershell
# 示例：测试换用不同图片数或自定义 YAML 时，只写进 out/exp_test_day1/ 并自动输出 exp_vs_baseline.json
.\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_gen_synth.py --exp exp_test_day1 --num-images 12
```

### 3. 未来换真图改哪里？
只需修改 `waferYolo_day1_data/waferYolo_day1_config.yaml` 中的 `pixel_size_um`（换机台真实步距）与 `input_source`（改 `mode` 为 `single_dir` 或 `four_channel_dir` 指向真图目录），下游 Day 2–5 全部沿用同一份 `manifest.json` 契约，无需改代码。

---

## 四、常见排错与领导亲验清单

### 常见排错
1. **报错 `wafer_preprocess_cli.exe` 返回异常码 `3221225781`（0xC0000135 缺 DLL）**：
   - 原因：未找到 `opencv_world510.dll`。
   - 解决：在 `waferYolo_day1_config.yaml` 的 `preprocess.opencv_bin_dir` 填写本机 OpenCV `bin` 目录（默认已自动检测 `D:\opencv\build\x64\vc16\bin` 并在子进程临时注入，不碰全局环境变量）。
2. **报错 `[桥接熔断] 预处理 YAML 配置文件不存在`**：
   - 原因：传入的 `--yaml` 路径拼写错误或文件被移动；桥接故意直接熔断，防止默默回退到 C++ 默认内置参数破坏同源性。
3. **报错 `[基线保护熔断] 目录 out/baseline 已锁定 baseline_sha256.json`**：
   - 原因：防止误覆盖冻结基线；请改传 `--exp exp_你的实验名`。

### 领导亲验（30 秒手检）
1. 打开 `waferYolo_day1_data/out/baseline/manifest.json`，核对 `pixel_size_um` 为 `6.0`、`preprocess_yaml_sha256` 与 `waferYolo_preprocess_v2.5/config/wafer_preprocess.yaml` 一致、`hard_negative_ratio >= 0.20`。
2. 随便打开一张正样本 `wafer_000.png` 与硬负样本 `wafer_003.png`，确认：正样本真缺陷亮白清晰且有细黑轮廓线；硬负样本 `wafer_003.txt` 大小为 `0 KB`（完全为空）。
3. 跑一遍 `.\.venv\Scripts\python.exe waferYolo_day1_data\waferYolo_verify_day1.py`，看到最后打印 `[PASS] Day 1 验收全部通过` 即可进入 Day 2。
