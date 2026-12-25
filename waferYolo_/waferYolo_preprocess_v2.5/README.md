# 先进封装晶圆超声 C 扫预处理与四路拼接工程（V2.5 → V2.6 通用强化与专家优化版）

本工程基于 **C++17 + OpenCV（兼容 4.x / 5.1.0）+ CMake** 构建。在 **V2.5**（`T01~T08` 极限物理边界熔断 `2001~2004` + 气泡/饱和质量门禁 `3001` + 纯 C ABI `.dll/.so`）基础上，按《四通道拼接内核独立提取说明》与超声显微镜（SAM/C-SAM）领域算法经验完成了 **五维通用化扩展** 与 **五大核心算法升级**：

* **五维通用化扩展（真正支持“任意超声 C-Scan 图像”）**：
  1. **任意工件形状与满视野基板**：新增 `fullFovMode`（无黑底耦合水槽模式），无缝支持 IGBT、PCB、BGA 托盘与复合材料等满视野矩形基板。
  2. **多拓扑排布与乱序自动发现**：支持 `0 = 1×N 纵排`、`1 = N×1 横排`（快扫轴 `backlashScanAxis` 与阵列方向物理独立解耦）、`2 = 2×2 田字格`（4 边闭环全局位姿平差 + 2D 全局辐射度平差，消除闭环累积撕裂与亮度台阶）、`3 = AUTO_TOPOLOGY`（任意乱序通道自动识别拓扑与空间排序）。
  3. **未知重叠量盲拼（Stage 1.5）**：新增 **Padfield 掩膜 FFT ZNCC** 全局粗配准（支持 `5%~48%` 任意未知重叠与 `±25%` 大横向错位），无缝衔接 Stage 2 亚像素精修至 `< 0.1 px`。
  4. **16-bit 原始图与伪彩 RGB 保色拼接**：原生支持 `CV_16UC1/C3`（12/14/16-bit DAQ 无损输入输出，纯 C ABI `.dll` 同步透传 `bit_depth = 16`）；伪彩双极性/彩虹 C-Scan 采用 **Di Zenzo 多通道颜色张量梯度** 配准并保留原始 LUT 映射（`detectImg` 零假色混叠）。
  5. **任意不等高/不等宽通道**：解除通道等尺寸限制，按各通道独立 `(W_i, H_i)` 计算重叠带与动态画布。
* **超声显微镜算法专家级内核升级**：
  1. **Stage 1 物理 1D Welch-SCOT 互功率谱消锯齿**：严格强制 `dy = 0` 并跨行相干累加，抗斜边/粗散斑干扰更强，Stage 1 提速约 1.6×–4×。
  2. **Stage 2 2D 3×3 二次曲面亚像素拟合 + MAD 置信加权融合 + 前缀和提速**：显著压低跨缝缺陷与衰落通道配准误差（`T03` 误差 `-38%` 至 `0.130 px`，`T05` 误差 `-42%` 至 `0.065 px`）。
  3. **Stage 3 亚像素重采样对齐 + 真实噪声方差比 $\lambda=\sigma_{\text{ref}}^2/\sigma_{\text{tgt}}^2$ 广义 Huber-Deming + 平坦区护栏**：消除异方差高噪回归稀释，`T06` 弱空洞最大对比度降幅再减半至 **`3.48%`**。
  4. **Stage 4 无偏全局坐标小数缝对齐 + DP 最优避缺陷硬缝（`detectMode: 2` / `MIN_ERROR_SEAM`）+ 2D 平滑羽化**：动态规划单探头硬缝自动绕开单探头附着气泡与强边缘（零重影）。
  5. **Stage 5 自适应多核分块 + 单遍融合零分配 USM 锐化**：端到端全链路提速约 **17%~27%**，同时保持与原公式位级一致。

---

## 一、 架构评估：可接入性与模块化设计

### 1. 代码具有良好的可接入性
**当前 V2.5 版本已具备工业级双接口可接入性**，既支持 C++ 原生调用，也支持跨编译器/跨语言纯 C ABI 动态库零耦合集成：
* **静态库 + 纯 C ABI v2 动态库双产出**：`CMakeLists.txt` 同时编出 `wafer_preprocess` 静态库、`wafer_preprocess_dll` 纯 C ABI 动态库（头文件 `include/wafer_preprocess_c_api.h` 零 OpenCV/零 STL 污染，可直接被 UPM V3 总装台、C#/LabVIEW/Python `ctypes` 加载）以及 `wafer_preprocess_cli` 命令行工具与 `wafer_preprocess_v24_tests` 回归测试集。
* **DLL 友好与防崩溃**：对外接口严禁使用会导致上位机闪退的 `CV_Assert` 或裸 `std::cout`，统一返回 `WaferPreprocessResult`（含 4 位数分段 `PreprocessStatus` 状态码、错误信息、三联输出图、气泡/饱和面积统计与逐通道诊断数据），日志通过可注入的 `LogCallback` 回调输出。
* **零第三方配置依赖与入口安检门**：所有参数通过 OpenCV 原生 `cv::FileStorage` 读写 `config/wafer_preprocess.yaml`，并经 `WaferPreprocessConfig::validateConfig()` 硬校验合法物理范围，绝不让脏参数进入核心循环。
* **输入自适应**：自动兼容单通道灰度图与 3/4 通道 BGR/BGRA 图，同时安全拦截空图、尺寸不一致或非法位深（如未适配的 16-bit 图）。

### 2. 已按模块化函数分别完成功能
**所有核心算子均按物理阶段拆分为独立、可单独调用或通过 YAML 独立开关的函数（位于命名空间 `wafer_sam`）**：

| 阶段 | 独立函数接口 (`include/wafer_preprocess.hpp`) | 独立开关（YAML） | 核心职责 |
| :--- | :--- | :--- | :--- |
| **输入适配** | `convertInputToFloatGray` / `validateConfig` | `colorMode`<br>`preserve16BitOutput` | 入口安检门：兼容 8-bit/16-bit 灰度与伪彩 RGB，校验 YAML 物理范围 |
| **Stage 1** | `alignBidirectionalScanlinesFloat` | `enableBacklashAlign`<br>`useWelch1DBacklash`<br>`backlashScanAxis` | 往复弓字形奇偶行/列锯齿对齐（1D Welch-SCOT 互功率谱 + 满视野/黑底自适应掩膜 + 机械超限熔断 `2002`） |
| **Stage 1.5** | `estimateCoarseOverlapFFT` | `autoEstimateOverlap`<br>`minOverlapRatio`<br>`maxOverlapRatio` | 未知重叠量全局盲搜（Padfield 掩膜 FFT ZNCC，支持 5%~48% 任意重叠与不等尺寸/伪彩张量梯度） |
| **Stage 2** | `calcChannelOverlapOffsetFloat`<br>`solveGlobalPoses2D` | `topology` | 多子块 2D 二次曲面亚像素配准 + MAD 置信加权 + 2D 全局位姿图闭环平差（支持 `1×N`/`N×1`/`2×2`/乱序 `AUTO`） |
| **Stage 2.5** | `deTiltChannelsFloat` | `enableTiltCorrection` | 探头微倾斜刚体反向旋转纠偏（黑底/满视野安全边界填充），并对受影响通道对重精修平移 |
| **Stage 3** | `normalizeChannelGrayscaleFloat` | `enableShadingCompensation`<br>`useDemingGainFit` | 亚像素对齐 + 真实方差比 $\lambda$ 广义 **Huber-Deming** 归一化 + 1D 水距斜坡 + 2D 闭环全局辐射均衡 |
| **Stage 3.5** | `estimateChannelNoiseAndSnrFloat`<br>`equalizeChannelNoiseFloat` | `enableSnrEqualization` | 双尺度（细+粗 $2\times$）估噪与 SNR 计算；闭环自适应保边噪声均衡与极低 SNR 熔断 `2004` |
| **Stage 4** | `stitchChannelsLocalROIFloat` | `generateDisplayImg`<br>`detectMode` | 局部 ROI 无偏小数缝拼接（支持 `0=中线硬缝` / `1=保峰最大` / `2=DP最优避缺陷硬缝`）与 2D 拼接三联输出 |
| **Stage 5** | `sharpenUltrasonicImageFloat` | `enableSharpen` | 自适应多核分块双边滤波 + 单遍融合零分配防过冲 USM 锐化（真彩支持仅亮度域锐化） |
| **熔断与告警** | 内置于 `processWaferChannels` | `enablePhysicalFuses`<br>`enableQualityWarning` | 空扫/饱和（`2001`）、超限（`2002`）、失锁（`2003`）、极低 SNR（`2004`）物理熔断，以及内部气泡/强反光质量告警（`3001`） |
| **总控入口** | `processSingleWaferImage`<br>`processWaferChannels` | — | 单图直出 / 多路全链路一键调度 |
| **质量验收** | `evaluateSharpeningQuality` | — | 输出良品区噪声 $\sigma$、强边缘梯度增益、2D 过冲、残差热力图与剖面 CSV |

---

## 二、 拿到超声 C-scan 图像后的标准操作流程

### 1. 编译工程（Windows VS 2022 + OpenCV）
```powershell
cd E:\wafer_cscan_preprocess_v2.3

# 1. 生成工程并编译 Release（工业图像处理务必用 Release）
cmake -B build -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR="D:/opencv/build"
cmake --build build --config Release

# 2. 注入 OpenCV DLL 路径并切到 UTF-8 避免中文日志乱码
$env:PATH = "D:\opencv\build\x64\vc16\bin;$env:PATH"
chcp 65001
```

### 2. 第一步：确认图像前提与填写基础物理参数
拿到真实机台的 8-bit 超声图后，先打开 `config/wafer_preprocess.yaml` 核对 4 个基础物理项：
1. **确认图像方向**：四路图必须按**从上到下（Y 轴方向）**的物理顺序排列为 `ch0, ch1, ch2, ch3`。
2. **填写步距与焦斑**：`stepX_um`、`stepY_um` 填机台扫描步距；`focalSpotRadiusPx` 填探头焦斑直径对应像素数的一半（例如焦斑跨 4 像素则填 `2.0`）。
3. **填写标称重叠高度（仅四路图）**：`nominalOverlapY` 填相邻两路图在 Y 方向的理论重叠像素数（须满足 `nominalOverlapY > 2 * searchMarginY`）。
4. **确认水槽底噪**：查看晶圆外纯黑耦合水区的最大灰度值，将 `activeGrayThreshold` 设为略高于水槽底噪的值（默认 `5.0`）。

### 3. 第二步：命令行一键预处理
支持可选参数 `--diag-json <path>` 导出结构化 JSON 诊断报告（含分段状态码、各阶段偏移/增益、4 通道均值及气泡/饱和告警面积），且读写已兼容 Windows 中文路径。
* **情况 A：拿到单张超声晶圆图**（自动执行 Stage 1 消锯齿 $\rightarrow$ Stage 3.5 SNR 诊断 $\rightarrow$ Stage 5 保边锐化）
  ```powershell
  .\build_mcp\wafer_preprocess_cli.exe --config config\wafer_preprocess.yaml --out out_single --diag-json out_single\diag.json wafer_raw.png
  ```
* **情况 B：拿到四路超声晶圆图**（按从上到下顺序传入，执行完整全链路 + 物理熔断 + 质量门禁）
  ```powershell
  .\build\wafer_preprocess_cli.exe --config config\wafer_preprocess.yaml --out out_4ch --diag-json out_4ch\diag.json ch0.png ch1.png ch2.png ch3.png
  ```
* **情况 C：通用任意超声 C-Scan（满视野基板 / 2×2 或乱序盲拼 / 16-bit / 伪彩 RGB / DP 最优避缺陷硬缝）**
  ```powershell
  # 乱序 4 通道 + 未知重叠量 + 满视野矩形基板 + DP 最优硬缝
  .\build\wafer_preprocess_cli.exe --config config\wafer_preprocess.yaml --full-fov --topology 3 --auto-overlap --detect-mode 2 --out out_auto --diag-json out_auto\diag.json tile_a.png tile_b.png tile_c.png tile_d.png
  ```
  > 若触发 `1xxx / 2xxx / 9001` 熔断，进程将返回对应非零错误码且不写出废图；16-bit 输入将无损写出 `wafer_detect_16bit.png` 与 `wafer_display_16bit.png`。

### 4. C++ 项目代码接入示例（供上位机或下游 YOLO 模块调用）
```cpp
#include "wafer_preprocess.hpp"
#include <iostream>

void runInHostApp(const std::vector<cv::Mat>& raw4Ch) {
    wafer_sam::WaferPreprocessConfig cfg;
    std::string err;
    if (!cfg.loadFromYaml("config/wafer_preprocess.yaml", &err)) {
        std::cerr << "配置加载失败: " << err << "\n";
        return;
    }

    // 注入自定义日志回调（可对接上位机日志系统）
    auto logger = [](wafer_sam::LogLevel lv, const std::string& msg) {
        std::cout << msg << "\n";
    };

    // 四路拼接调用 processWaferChannels；单图直接调用 processSingleWaferImage(rawImg, cfg, logger)
    wafer_sam::WaferPreprocessResult res = wafer_sam::processWaferChannels(raw4Ch, cfg, logger);
    if (res.ok()) {
        cv::Mat forYolo    = res.detectImg;   // 送入下游滑窗切块与 YOLO 定量
        cv::Mat forReport  = res.displayImg;  // 用于界面展示与出报告
        cv::Mat covCheck   = res.coverageMap; // 用于自检是否漏扫
    }
}
```

---

## 三、 怎么调参、怎么看效果

调参严禁所有参数一起乱改，务必遵循 **“先几何（Stage 1/2/2.5）$\rightarrow$ 再亮度与质感（Stage 3/3.5）$\rightarrow$ 最后锐化（Stage 5）”** 的顺序，边看终端日志边看输出图：

### 1. 常见现象与精准调参对照表

| 观察到的异常现象 | 对应阶段 | 应该调哪个参数（`config/wafer_preprocess.yaml`） | 调整方向与原理 |
| :--- | :--- | :--- | :--- |
| 单图或某通道圆弧/斜线仍有锯齿，或临界大错位误熔断 | **Stage 1** | `maxBacklashPx`、`backlashOverflowTolerancePx`、`stage1ErodeWaferMask` | 极限错位紧贴机械上限时可留 `backlashOverflowTolerancePx: 0.5`；保持 `stage1ErodeWaferMask: 1` 剥离外圆/Notch 边防拉偏；非往复扫描设 `enableBacklashAlign: 0`。 |
| 拼缝处切割道错位，或 Notch 缺口落在重叠带有效子块偏少 | **Stage 2** | `nominalOverlapY`、`searchMarginX/Y`、`stage2MinActiveRatio`、`minMatchConfidence` | 先核对标称重叠高度；Notch/黑区压缝时按有效晶圆占比调 `stage2MinActiveRatio`（默认 `0.12`）；高噪粗散斑确认 `enableCoarseFallback: 1`。 |
| 晶圆左右两端接缝处出现错位，中间对齐 | **Stage 2.5** | `enableTiltCorrection`、`minTiltCorrectDeg` | 检查日志中 `残余倾角`，确保 `enableTiltCorrection: 1`；若倾角在 `0.06°~0.08°` 之间可微调降低 `minTiltCorrectDeg`。 |
| 上下通道整体明暗不一、单通道衰减截断，或高噪通道对比度被稀释 | **Stage 3** | `minGain` / `maxGain`、`useDemingGainFit`、`enableShadingCompensation` | 默认已放宽至 `minGain: 0.45` / `maxGain: 2.20`（支持 40%~50% 衰减无截断恢复），并开启 `useDemingGainFit: 1`（Huber-Deming 消除高噪回归稀释）；单侧明暗台阶确保 `enableShadingCompensation: 1`。 |
| 亮度一致，但某一路噪点明显比相邻路粗糙 | **Stage 3.5** | `enableSnrEqualization`、`snrCoarsenessThreshold`、`snrMaxPasses` | 开启 `enableSnrEqualization: 1`；若粗散斑未完全压平，可将 `snrMaxPasses` 增至 `3` 或微调 `snrBilateralColorScale`。 |
| 弱对比度微空洞变淡或被抹平 | **Stage 3.5 / 5** | `snrMaxSigmaColor`、`snrCoarseMaxSigmaColor`、`bilateralSigmaColor` | 默认已按保弱缺陷调优为 `snrMaxSigmaColor: 28.0`、`snrCoarseMaxSigmaColor: 22.0`、`bilateralSigmaColor: 16.0`；极弱空洞可进一步下调至 `12~15`。 |
| 背景出现雪花噪点或空洞外围长出假白边 | **Stage 5** | `usmThreshold`、`usmAmount`、`usmOvershootMargin` | 默认 `usmThreshold: 2.5`、`usmAmount: 0.8`、`usmOvershootMargin: 0.0`；噪点偏多时可适当提高 `usmThreshold`（如 `3.5~5.0`）。 |
| 空扫/异常图未拒判，或气泡/强反光告警过严/过松 | **熔断与质量门禁** | `enablePhysicalFuses`、`blankMeanThreshold`、`minChannelSnrFuseDb`、`enableQualityWarning`、`bubbleAlertAreaPx`、`saturatedAlertGray` | 产线建议保持 `enablePhysicalFuses: 1` 与 `enableQualityWarning: 1`；按机台底噪与强分层灰度微调 `saturatedAlertGray`（默认 `248.0`）和 `bubbleAlertAreaPx` / `saturatedAlertAreaPx`（默认 `400 px`）。 |

### 2. 怎么看效果（输出文件分工）
运行结束后，在 `--out` 指定目录下会生成 3 张图：
* **`wafer_detect_8bit.png`（核心检测图）**：重叠区采用硬缝（`detectMode: 0`）或保峰最大值（`detectMode: 1`），无羽化重影，**专门用于下游 YOLO 训练、推理与面积定量**。
* **`wafer_display_8bit.png`（视觉展示图）**：重叠区采用窄带线性羽化，接缝过渡最平滑，**专门用于人工复判与报告展示**。
* **`wafer_coverage_map.png`（覆盖计数图，仅多通道输出）**：黑 = 0 路覆盖、灰 = 1 路覆盖、白 = 2 路重叠，**专门用于排查漏扫与大错位**。

---

## 四、 怎么确保输出是没问题的（5 步质量验收门禁）

在将预处理结果送入下游 YOLO 训练或产线定量前，按以下 **5 道卡控标准**逐项核验，全部达标即可放行：

### 第 1 关：分段状态码与终端诊断日志检查
`PreprocessStatus` 已采用与产线 `.dll` 规范统一的分段状态码（`res.statusCode()` / `diag.json` 中的 `status_code`）：

| 状态码 | 枚举名 | 分类 | 说明与处理建议 |
| :--- | :--- | :--- | :--- |
| `0` | `OK` (`WAFER_OK`) | 正常通过 | 全链路处理通过，可安全送入下游 YOLO 检测 |
| `1001` ~ `1004` | `ERR_EMPTY_INPUT` / `ERR_INVALID_TYPE_OR_SIZE` / `ERR_YAML_LOAD_FAILED` / `ERR_INVALID_CONFIG` | 入口安检 | 输入为空、格式非法、YAML 加载失败或参数越界 |
| `2001` | `ERR_EMPTY_OR_SATURATED` | 物理熔断 | 全黑空扫、全白饱和或死通道（低均值/高均值且低方差），拒绝硬拼 |
| `2002` | `ERR_ROW_ALIGN_OVERFLOW` | 物理熔断 | 奇偶行错位超出 `maxBacklashPx + backlashOverflowTolerancePx`，拒绝硬拼 |
| `2003` | `ERR_STITCH_LOW_CONFIDENCE` | 物理熔断 | 所有相邻通道对重叠配准全部失锁，拒绝硬拼 |
| `2004` | `ERR_CHANNEL_SNR_CRITICAL` | 物理熔断 | 单通道信噪比跌破 `minChannelSnrFuseDb` 底线 |
| `3001` | `WARN_NEED_REVIEW` | 质量告警 | 流程完成未崩溃，但检出晶圆内部封闭死黑气泡或强反光饱和伪影，建议人工复判 |
| `3002` | `WARN_FALLBACK_USED` | 业务预警 | 局部通道配准/归一化回退到静态标定参数，需核查对应通道区域 |
| `9001` | `ERR_INTERNAL` | 内部兜底 | 内部捕获 OpenCV / STL / 未知异常 |

* **配准健康度**：每对相邻通道 `有效子块 >= 3`、`置信度 >= 0.55`、`残余倾角` 绝对值 $< 0.05^\circ$。
* **底噪收敛度**：Stage 3.5 日志中，4 路通道均衡后的 `noiseSigmaAfter` 应紧密收敛在目标底噪 $\pm 10\%$ 以内。

### 第 2 关：覆盖计数图（`wafer_coverage_map.png`）自检
* **合格**：晶圆内部呈现 4 段灰色单探头区夹着 3 条连续白色双探头重叠带，**晶圆内部零黑色横向漏扫缝隙**。
* **说明**：左右最外侧边缘出现几像素到十几像素的“阶梯状错位”属于**正常现象**（说明 Stage 2 正在补偿探头横向机械安装偏差）；但若错位超过几十像素，需警惕周期性 Die 跳周期误匹配。

### 第 3 关：肉眼局部放大复核（`wafer_detect_8bit.png`）
* **几何连续性**：放大 3 条拼缝处，竖直芯片切割道（Die Street）应笔直无断层，跨缝空洞应保持完整圆形、无重影。
* **背景与质感**：晶圆外侧水槽必须保持纯黑（无灰色横带）；接缝两侧正常硅片颗粒感一致，无“一边细腻、一边雪花”的割裂感。
* **弱缺陷存活**：对比原图，确认低对比度微小空洞与细微裂纹清晰保留，未被双边滤波抹掉。

### 第 4 关：定量调参体检（`evaluateSharpeningQuality`）
在 C++ 测试代码中调用 `evaluateSharpeningQuality(beforeU8, afterU8, goodAreaROI, profileRowY, "audit")` 生成定量报告与可视化文件，卡控 3 项硬指标：
1. **良品区噪声标准差**：处理后 $\sigma_{\text{bg,after}} \le 1.02 \times \sigma_{\text{bg,before}}$（日志显示 `[PASS]`，未把正常纹理锐化成假缺陷）。
2. **残差伪彩热力图**（`audit_residual_heatmap.png`）：整图大面积为深蓝色，**仅真实空洞/裂纹轮廓线亮起细红黄边**，正常 Die 阵列与硅片背景无密密麻麻红斑。
3. **一维灰度剖面线**（`audit_profile.csv`）：用 Excel 画折线图检查穿过空洞的边界——斜坡明显变陡，且边缘顶部/底部无超出原图局部极值的“小耳朵”振铃过冲（`maxOvershoot` 接近 `0`），确保 **50% 半高宽物理边界**不被破坏。

### 第 5 关：一键极端边界自动化回归（`T01 ~ T08`）
每次改动 C++ 算法或 `config/wafer_preprocess.yaml` 后，务必运行标准 8 类（9 组）极端边界压力测试集回归验收，全部 `PASS` 方可放行：
```powershell
# 1. 生成 T01_baseline ~ T08_must_reject_{blank,zigzag} 标准考题与 ground_truth.json
python -X utf8 gen_test_wafer.py --scenario regression

# 2. 自动跑通全套考题并校验面积误差、对齐残差、均值极差、弱缺陷对比度、气泡告警(3001)与物理熔断(2001/2002)
python -X utf8 run_regression.py
```
> 若需指定其他可执行文件或配置，可附加 `--cli build\Release\wafer_preprocess_cli.exe --config config\wafer_preprocess.yaml`。

---

## 五、 工程目录结构速查

```text
wafer_cscan_preprocess_v2.5/
├── CMakeLists.txt                       # CMake 构建脚本（静态库 + 纯C ABI动态库 wafer_preprocess_dll + CLI + 回归测试）
├── README.md                            # 本说明文档
├── config/
│   └── wafer_preprocess.yaml            # 全链路 7 阶段 + Huber-Deming + 物理熔断(2001~2004)与质量告警(3001)配置
├── include/
│   ├── wafer_preprocess.hpp             # C++ 公共头文件（结构体、4位数分段状态码与全部模块化算子声明）
│   └── wafer_preprocess_c_api.h         # 纯 C ABI v2 零 OpenCV/零 STL 动态库接口（供 UPM V3 / C# / LabVIEW / Python）
├── src/
│   ├── wafer_preprocess.cpp             # 核心算法库实现（V2.5：T01~T08 优化 + V2.4 五大修复 + Stage 1 高斯柔边掩膜）
│   ├── wafer_preprocess_c_api.cpp       # 纯 C ABI v2 动态库导出实现（含 4 位数状态码与气泡/饱和字段透传）
│   └── main.cpp                         # 单图 / 四路拼接命令行入口（支持 --diag-json 与 Unicode 路径）
├── tests/
│   ├── v24_bugfix_regression.cpp        # C++ 7 项工程修复 + 熔断/告警 + C ABI v2 零误差回归套件
│   └── v26_universal_regression.cpp     # C++ 11 项五维通用化(满视野/多拓扑/盲搜/16-bit/伪彩/不等尺寸) + DP缝/异方差Deming 回归套件
├── gen_test_wafer.py                    # 仿真测试集生成器（支持旧 7 场景与 T01~T08 极限边界回归集）
├── run_regression.py                    # T01~T08 极端物理边界自动化回归验收脚本（跨 Windows/Linux）
└── sample_outputs/
    ├── v25_t01_t08_report.json          # V2.5 基线 9/9 ALL PASS 回归报告样本
    └── v26_t01_t08_report.json          # V2.6 优化后 9/9 ALL PASS 回归报告样本
```