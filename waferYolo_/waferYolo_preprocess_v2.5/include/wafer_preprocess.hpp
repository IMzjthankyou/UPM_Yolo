#pragma once

#include <opencv2/opencv.hpp>
#include <functional>
#include <string>
#include <vector>

namespace wafer_sam {

// ============================================================================
// 分段状态码枚举（V2.5：统一对齐产线 .dll 物理熔断 2xxx + 质量告警 3xxx 规范）
// ============================================================================
enum class PreprocessStatus : int {
    OK                        = 0,     // 正常通过 (WAFER_OK)
    ERR_EMPTY_INPUT           = 1001,  // 入口安检：输入为空
    ERR_INVALID_TYPE_OR_SIZE  = 1002,  // 入口安检：图像通道/位深/尺寸不合法
    ERR_YAML_LOAD_FAILED      = 1003,  // 入口安检：YAML 加载或解析失败
    ERR_INVALID_CONFIG        = 1004,  // 入口安检：参数配置越界或不合法
    ERR_EMPTY_OR_SATURATED    = 2001,  // 物理熔断：全黑空扫、全白饱和或死通道
    ERR_ROW_ALIGN_OVERFLOW    = 2002,  // 物理熔断：奇偶行错位超出机械物理上限
    ERR_STITCH_LOW_CONFIDENCE = 2003,  // 物理熔断：所有相邻通道对重叠配准全部失锁
    ERR_CHANNEL_SNR_CRITICAL  = 2004,  // 物理熔断：单通道信噪比跌破红线
    WARN_NEED_REVIEW          = 3001,  // 质量告警：检出晶圆内部封闭气泡或强反光饱和伪影，需人工复判
    WARN_FALLBACK_USED        = 3002,  // 业务预警：局部通道配准/归一化回退到静态标定参数
    ERR_INTERNAL              = 9001   // 内部异常兜底捕获
};

inline const char* statusName(PreprocessStatus st) {
    switch (st) {
        case PreprocessStatus::OK:                        return "WAFER_OK";
        case PreprocessStatus::ERR_EMPTY_INPUT:           return "ERR_EMPTY_INPUT";
        case PreprocessStatus::ERR_INVALID_TYPE_OR_SIZE:  return "ERR_INVALID_TYPE_OR_SIZE";
        case PreprocessStatus::ERR_YAML_LOAD_FAILED:      return "ERR_YAML_LOAD_FAILED";
        case PreprocessStatus::ERR_INVALID_CONFIG:        return "ERR_INVALID_CONFIG";
        case PreprocessStatus::ERR_EMPTY_OR_SATURATED:    return "ERR_EMPTY_OR_SATURATED";
        case PreprocessStatus::ERR_ROW_ALIGN_OVERFLOW:    return "ERR_ROW_ALIGN_OVERFLOW";
        case PreprocessStatus::ERR_STITCH_LOW_CONFIDENCE: return "ERR_STITCH_LOW_CONFIDENCE";
        case PreprocessStatus::ERR_CHANNEL_SNR_CRITICAL:  return "ERR_CHANNEL_SNR_CRITICAL";
        case PreprocessStatus::WARN_NEED_REVIEW:          return "WARN_NEED_REVIEW";
        case PreprocessStatus::WARN_FALLBACK_USED:        return "WARN_FALLBACK_USED";
        case PreprocessStatus::ERR_INTERNAL:              return "ERR_INTERNAL";
        default:                                          return "ERR_UNKNOWN";
    }
}

// 检测图重叠区融合策略
enum class DetectStitchMode {
    HARD_SEAM      = 0,        // 重叠区中线硬切（每个像素严格来自单探头，零重影，推荐面积定量）
    PEAK_MAX       = 1,        // 重叠区逐像素取最大值（保峰高召回，防弱缺陷削弱）
    MIN_ERROR_SEAM = 2         // V2.6: 动态规划最小代价硬缝（零重影，自动绕开缺陷/切割道/单探头气泡）
};

// V2.6: 通道空间排布拓扑模式
enum class ChannelTopology : int {
    VERTICAL_1XN   = 0,        // 1xN 纵向排布（默认，兼容标准 4 探头 Y 轴纵排 ch0..chN-1）
    HORIZONTAL_NX1 = 1,        // Nx1 横向排布（如 4x1 X 轴横排 ch0..chN-1）
    GRID_2X2       = 2,        // 2x2 田字格排布（[0,1; 2,3]，闭环全局位姿与亮度平差）
    AUTO_TOPOLOGY  = 3         // 任意乱序自动拓扑发现（自动识别 1xN / Nx1 / 2x2 及拼接顺序）
};

// V2.6: 色彩与位深处理策略
enum class ColorProcessMode : int {
    AUTO_DETECT          = 0,  // 自动识别：灰度/等值3通道走灰度链路；含色度差伪彩 BGR 自动保色
    FORCE_GRAYSCALE      = 1,  // 强制转灰度（严格兼容旧版 V2.5 行为）
    PRESERVE_PSEUDOCOLOR = 2,  // 伪彩 C-Scan 模式：颜色张量梯度配准 + 原 RGB 几何变换（保留 LUT 映射）
    PRESERVE_TRUE_COLOR  = 3   // 真彩模式：几何变换 + 同步亮度均衡与亮度域锐化
};

// 日志级别与回调类型（DLL 友好，替代裸 std::cout）
enum class LogLevel {
    INFO = 0,
    WARN = 1,
    ERR  = 2
};

using LogCallback = std::function<void(LogLevel, const std::string&)>;

// 探头线性灰度静态兜底参数 (I_norm = gain * I + bias)
struct GainBiasParam {
    double gain = 1.0;
    double bias = 0.0;
};

// 单通道双尺度背景噪声与信噪比估计结果（兼顾像素级白噪声与焦斑尺度空间相关散斑）
struct ChannelNoiseEstimate {
    double noiseSigmaFine   = 0.0;  // 全分辨率 3x3 Immerkaer 噪声标准差（敏感于白噪声）
    double noiseSigmaCoarse = 0.0;  // 2x 降采样等效噪声标准差（敏感于焦斑尺度相关散斑）
    double noiseSigma       = 0.0;  // 综合有效噪声标准差 max(fine, coarse)
    double coarsenessRatio  = 1.0;  // 散斑粗细比 coarse / fine（>1.35 表示存在明显空间相关粗散斑）
    double signalMedian     = 0.0;  // 有效晶圆区信号中位数（8-bit 灰度单位）
    double snrDb            = 0.0;  // 有效信噪比 20*log10(signalMedian / noiseSigma) (dB)
    bool   valid            = false;
};

// ============================================================================
// 全局配置结构体（V2.5：完整合入 T01~T08 压测调优参数、Deming 去偏与 2xxx/3xxx 熔断）
// ============================================================================
struct WaferPreprocessConfig {
    // --- 硬件物理元数据 ---
    double stepX_um = 10.0;                  // X 方向单像素物理步距 (um/px)
    double stepY_um = 10.0;                  // Y 方向单像素物理步距 (um/px)
    double activeGrayThreshold = 5.0;        // 判定非纯黑水槽的有效信号下限 (8-bit 等效量纲)

    // --- V2.6 通用化场景、多拓扑、位深与伪彩配置（默认值 100% 兼容 V2.5 晶圆产线） ---
    bool             fullFovMode = false;    // 满视野矩形基板/IGBT/PCB 模式（无黑底水槽边界）
    ChannelTopology  topology = ChannelTopology::VERTICAL_1XN; // 通道拓扑 (0=1xN纵排, 1=Nx1横排, 2=2x2, 3=自动乱序)
    int              backlashScanAxis = 0;   // Stage 1 往复快扫轴: 0=X(奇偶行水平错位), 1=Y(奇偶列垂直错位)
    ColorProcessMode colorMode = ColorProcessMode::AUTO_DETECT;// 色彩处理策略 (0=自动, 1=强制灰度, 2=伪彩LUT保色, 3=真彩)
    bool             preserve16BitOutput = true;   // 输入为 16-bit (CV_16U) 时无损输出 16-bit 结果图
    double           input16BitMaxValue = 65535.0; // 16-bit 输入满量程（16-bit=65535, 12-bit=4095, 14-bit=16383）

    // --- Stage 1: 往复弓字形奇偶行锯齿对齐 ---
    bool   enableBacklashAlign = true;       // 是否启用奇偶行锯齿校正
    bool   useWelch1DBacklash = true;        // V2.6: 物理 1D 逐行相干 Welch 互功率谱估移（快 4x 且强制 dy=0）
    double maxBacklashPx = 10.0;             // 机械反向间隙上限（像素）
    double backlashOverflowTolerancePx = 0.5;// 临界大错位（如恰好 +10px）亚像素波动容差，防误熔断
    bool   stage1ErodeWaferMask = true;      // 内腐蚀剥离外圆/Notch 强斜边，防止拉偏奇偶行对齐
    int    stage1MaskErodePx = 14;           // 外圆内腐蚀半径（像素）
    double minPhaseResponse = 0.05;          // 相位相关置信度下限
    double minEffectiveShiftPx = 0.05;       // 小于此偏移则短路跳过插值
    int    stage1NumBlocks = 5;              // 横向分块投票数量

    // --- Stage 1.5 (V2.6 新增): 未知重叠量全局盲搜（Padfield 掩膜 FFT ZNCC） ---
    bool   autoEstimateOverlap = false;      // 开启重叠量盲搜（nominalOverlapY<=0 或 AUTO_TOPOLOGY 时自动启用）
    double minOverlapRatio = 0.05;           // 盲搜最小重叠占比 [0.02, 0.45]
    double maxOverlapRatio = 0.48;           // 盲搜最大重叠占比 (minOverlapRatio, 0.75]
    double maxLateralShiftRatio = 0.25;      // 盲搜允许的最大垂直拼接轴横向错位占比 [0.02, 0.60]

    // --- Stage 2: 相邻通道重叠区多尺度多子块亚像素配准 ---
    int    nominalOverlapY = 80;             // 机械标称 Y 向重叠高度（像素）
    int    searchMarginX = 20;               // X 向搜索余量（像素）
    int    searchMarginY = 15;               // Y 向搜索余量（像素）
    int    stage2NumSubBlocks = 7;           // 重叠带沿 X 向切分的子块数
    int    stage2MinBlockWidth = 128;        // 单个有效子块最小宽度（像素）
    double stage2MinActiveRatio = 0.12;      // 子块有效晶圆像素占比下限（防 Notch/空水区干扰）
    double minMatchConfidence = 0.50;        // 全分辨率梯度模板匹配主峰置信度下限
    double minPeakMargin = 0.08;             // 主峰与次峰最小差值（防周期性 Die 误匹配）
    int    minValidSubBlocks = 2;            // 至少需要几个可信子块才采信动态配准
    bool   useGradientForMatch = true;       // 使用 Sobel 梯度幅值匹配，抵抗水距明暗斜坡
    bool   enableCoarseFallback = true;      // 全分辨率有效子块不足时启用 2x 粗尺度梯度匹配
    double coarseMinMatchConfidence = 0.45;
    double coarseMinPeakMargin = 0.06;
    std::vector<cv::Point2d> fallbackOffsets;

    // --- Stage 2.5: 探头阵列微倾斜刚体旋转纠偏 ---
    bool   enableTiltCorrection = true;
    double minTiltCorrectDeg = 0.08;
    double maxTiltCorrectDeg = 1.50;
    double maxTiltFitRmsPx = 0.65;
    int    minTiltSubBlocks = 3;

    // --- Stage 3: 多通道 Huber-Deming 误差变量去偏线性归一化 + 1D 水距斜坡补偿 ---
    int    refChannelIdx = 1;                // 基准通道索引（4路选中间通道 Ch1）
    double minValidGray = 11.0;              // 剔除 <= 10 的无耦合极暗区
    double maxValidGray = 239.0;             // 剔除 >= 240 的强分层饱和区
    int    minValidPixels = 500;
    double minGain = 0.45;                   // V2.5 放宽至 [0.45, 2.20]，支持 40%~50% 单路衰减无截断恢复
    double maxGain = 2.20;
    bool   useDemingGainFit = true;          // V2.5: 开启 Huber-Deming 正交/EIV 拟合消除高噪回归稀释
    double huberDelta = 8.0;
    int    huberMaxIters = 10;
    bool   enableShadingCompensation = true;
    double maxShadingSlope = 0.35;
    double shadingMinSpanRatio = 0.35;       // 搭配 Fix #2 (2.0 * ratio) 精确对应 35% 物理图宽
    double shadingMinEffect = 0.015;
    std::vector<GainBiasParam> fallbackGainBias;

    // --- Stage 3.5: 双尺度分通道 SNR 估计与自适应噪声均衡（按 T06 弱缺陷保真调优） ---
    bool   enableSnrEqualization = true;
    bool   snrUseRefAsTarget = true;
    double snrToleranceRatio = 0.12;
    double snrMinExcessSigma = 0.60;
    double snrBilateralColorScale = 2.8;
    double snrMaxSigmaColor = 28.0;          // V2.5 保弱微空洞调优（原 42.0 -> 28.0）
    double snrCoarseMaxSigmaColor = 22.0;    // V2.5 保弱微空洞调优（原 30.0 -> 22.0）
    double snrCoarsenessThreshold = 1.35;
    int    snrMaxPasses = 2;
    double snrFlatGradPercentile = 45.0;

    // --- Stage 4: 局部 ROI 全局网格拼接 ---
    int    featherBandWidth = 20;
    DetectStitchMode detectMode = DetectStitchMode::HARD_SEAM;
    bool   generateDisplayImg = true;
    double seamGradWeight = 0.35;            // V2.6: MIN_ERROR_SEAM 避让强梯度/缺陷边缘权重
    double seamMidWeight  = 0.05;            // V2.6: MIN_ERROR_SEAM 居中平滑正则权重

    // --- Stage 5: 分块并行保边去噪与软阈值防过冲 USM 锐化（按 T06 弱缺陷保真调优） ---
    bool   enableSharpen = true;
    int    bilateralD = 5;
    double bilateralSigmaColor = 16.0;       // V2.5 保弱微空洞调优（原 25.0 -> 16.0）
    double bilateralSigmaSpace = 25.0;
    double focalSpotRadiusPx = 2.0;
    double usmAmount = 0.8;
    double usmThreshold = 2.5;               // V2.5 保弱微空洞调优（原 3.0 -> 2.5）
    double usmOvershootMargin = 0.0;
    int    stage5TileRows = 512;

    // --- V2.5 新增：物理熔断 (2001~2004) 与 质量告警门禁 (3001) ---
    bool   enablePhysicalFuses = true;       // 开启 2001(空扫/饱和)/2002(回程超限)/2003(全失锁)/2004(极低SNR) 熔断
    double blankMeanThreshold = 3.0;         // 通道全局均值低于此值触发 2001 空扫熔断
    double minChannelSnrFuseDb = 12.0;       // 单通道 SNR 跌破此值(dB)触发 2004 极低信噪比熔断
    bool   enableQualityWarning = true;      // 开启 3001 晶圆内部封闭死黑气泡 / 强反光饱和质量告警
    int    bubbleAlertAreaPx = 400;          // 晶圆内部封闭死黑气泡面积告警阈值 (px)
    double saturatedAlertGray = 248.0;       // 强反光饱和灰度阈值 (8-bit)
    int    saturatedAlertAreaPx = 400;       // 强反光饱和区面积告警阈值 (px)

    // 参数物理合法性安检门
    bool validateConfig(std::string* outErr = nullptr) const;
    // 从 YAML 文件加载配置（加载后自动执行安检）
    bool loadFromYaml(const std::string& yamlPath, std::string* outErr = nullptr);
    // 将当前配置保存为 YAML 模板文件
    bool saveToYaml(const std::string& yamlPath, std::string* outErr = nullptr) const;
};

// ============================================================================
// 单通道及全链路诊断输出结构体
// ============================================================================
struct ChannelDiagInfo {
    int         channelIdx = 0;
    double      backlashShiftX = 0.0;           // Stage 1 校正量 (px)
    double      backlashResponse = 0.0;         // Stage 1 相位响应中位数
    int         backlashValidBlocks = 0;        // Stage 1 通过校验的有效块数
    bool        backlashSkipped = false;        // 是否触发健康零偏移短路
    bool        backlashGuardrailTripped = false;// Stage 1 触发护栏（响应不足或超机械上限）
    bool        backlashOverflowDetected = false;// V2.5: 明确测得奇偶行错位 > maxBacklashPx + tol (触发 2002!)

    // Stage 2 诊断
    cv::Point2d overlapOffset{0.0, 0.0};
    double      discoveredOverlapPx = 0.0;   // V2.6: Stage 1.5 盲搜发现的实际重叠像素数
    bool        usedAutoOverlap = false;     // V2.6: 是否由 Stage 1.5 盲搜提供初值
    double      matchConfidence = 0.0;
    double      matchPeakMargin = 0.0;
    int         validSubBlocks = 0;
    double      estimatedTiltDeg = 0.0;
    double      tiltFitRmsPx = 0.0;
    bool        usedCoarseMatch = false;
    bool        usedFallbackOffset = false;

    // V2.6: 通道在最终拼接画布上的全局左上角坐标
    cv::Point2d globalPose{0.0, 0.0};

    // Stage 2.5 诊断
    double      appliedDeTiltDeg = 0.0;

    // Stage 3 诊断
    double      normGain = 1.0;
    double      normBias = 0.0;
    double      shadingSlope = 0.0;
    double      shadingIntercept = 0.0;
    bool        usedFallbackNorm = false;

    // Stage 3.5 诊断
    double      signalMedianGray = 0.0;
    double      noiseSigmaFineBefore = 0.0;
    double      noiseSigmaCoarseBefore = 0.0;
    double      coarsenessBefore = 1.0;
    double      noiseSigmaBefore = 0.0;
    double      noiseSigmaAfter  = 0.0;
    double      snrDbBefore      = 0.0;
    double      snrDbAfter       = 0.0;
    int         noiseEqPasses    = 0;
    double      noiseEqBlendAlpha = 0.0;
    bool        noiseEqApplied   = false;

    // V2.5: 通道归一化并拼接后有效背景均值（供 diag.json 质检）
    double      postChannelMean  = 0.0;
};

struct WaferPreprocessResult {
    PreprocessStatus status = PreprocessStatus::OK;
    std::string message;

    cv::Mat displayImg;   // 8-bit 羽化+锐化展示图
    cv::Mat detectImg;    // 8-bit 硬缝/保峰+锐化检测图
    cv::Mat coverageMap;  // 8-bit 探头覆盖计数图

    std::vector<ChannelDiagInfo> channelDiags;
    double targetNoiseSigma = 0.0;
    double totalTimeMs = 0.0;

    // V2.5 质量告警诊断字段（3001 WARN_NEED_REVIEW）
    bool qualityWarning = false;
    int  bubbleAreaPx = 0;
    int  saturatedAreaPx = 0;

    // V2.6 通用化多拓扑/位深/闭环平差诊断字段
    ChannelTopology  resolvedTopology = ChannelTopology::VERTICAL_1XN;
    std::vector<int> resolvedOrder;          // 最终通道空间排布顺序（AUTO_TOPOLOGY 下记录发现顺序）
    double           loopClosureErrorPx = 0.0; // 2x2 / 闭环位姿图平差后的最大边残差 (px)
    int              outputBitDepth = 8;     // 输出位深: 8 或 16
    int              outputChannels = 1;     // 输出通道数: 1(灰度) 或 3(BGR)

    int statusCode() const {
        return static_cast<int>(status);
    }

    bool ok() const {
        return status == PreprocessStatus::OK ||
               status == PreprocessStatus::WARN_NEED_REVIEW ||
               status == PreprocessStatus::WARN_FALLBACK_USED;
    }
};

// ============================================================================
// V2.6 新增结构体：Stage 1.5 盲搜结果与 2D 全局位姿图边描述
// ============================================================================
struct CoarseOverlapEstimate {
    bool   valid = false;
    double overlapPx = 0.0;      // 发现的重叠带高度（或横向时的宽度，px）
    double lateralDx = 0.0;      // 下方/右侧通道相对上方/左侧通道的横向错位 (px)
    double znccScore = 0.0;      // Padfield 掩膜 FFT ZNCC 峰值 [0, 1]
    double peakMargin = 0.0;     // 主峰与次峰间距
    int    validOverlapPixels = 0;
};

struct PoseEdge2D {
    int    fromIdx = 0;
    int    toIdx = 0;
    double dx = 0.0;             // pose[to].x - pose[from].x
    double dy = 0.0;             // pose[to].y - pose[from].y
    double weight = 1.0;         // 匹配置信度权重
    double confidence = 0.0;
    bool   horizontal = false;   // true=左右拼接边, false=上下拼接边
};

// ============================================================================
// 各阶段核心算子声明
// ============================================================================
bool convertInputToFloatGray(
    const cv::Mat& src,
    cv::Mat& dstFloat,
    std::string* outErr = nullptr,
    double input16BitMaxValue = 65535.0);

// V2.6: Stage 1.5 未知重叠量全局盲搜（Padfield 掩膜 FFT ZNCC，支持 5%~48% 任意重叠与不等尺寸通道）
CoarseOverlapEstimate estimateCoarseOverlapFFT(
    const cv::Mat& chUpperFloat,
    const cv::Mat& chLowerFloat,
    const WaferPreprocessConfig& cfg);

// V2.6: 2D 全局位姿图闭环加权最小二乘平差（消除 2x2 等闭环累积误差）
bool solveGlobalPoses2D(
    int numNodes,
    int anchorIdx,
    const std::vector<PoseEdge2D>& edges,
    std::vector<cv::Point2d>& outPoses,
    double* outMaxResidualPx = nullptr);

cv::Mat alignBidirectionalScanlinesFloat(
    const cv::Mat& rawFloat,
    const WaferPreprocessConfig& cfg,
    double* outShiftX = nullptr,
    double* outResponse = nullptr,
    bool* outSkipped = nullptr,
    bool* outGuardrailTripped = nullptr,
    int* outValidBlocks = nullptr,
    bool* outOverflowDetected = nullptr);

cv::Point2d calcChannelOverlapOffsetFloat(
    const cv::Mat& chUpperFloat,
    const cv::Mat& chLowerFloat,
    const WaferPreprocessConfig& cfg,
    const cv::Point2d& fallbackOffset,
    ChannelDiagInfo* outDiag = nullptr,
    int overrideNominalOverlapY = -1,
    const cv::Point2d& initLateralGuess = cv::Point2d(0.0, 0.0));

std::vector<cv::Mat> deTiltChannelsFloat(
    const std::vector<cv::Mat>& alignedChannelsFloat,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags = nullptr,
    bool* outAnyRotated = nullptr);

std::vector<cv::Mat> normalizeChannelGrayscaleFloat(
    const std::vector<cv::Mat>& alignedChannelsFloat,
    const std::vector<cv::Point2d>& relativeOffsets,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags = nullptr);

ChannelNoiseEstimate estimateChannelNoiseAndSnrFloat(
    const cv::Mat& chFloat,
    const WaferPreprocessConfig& cfg);

std::vector<cv::Mat> equalizeChannelNoiseFloat(
    const std::vector<cv::Mat>& normChannelsFloat,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags = nullptr,
    double* outTargetSigma = nullptr);

bool stitchChannelsLocalROIFloat(
    const std::vector<cv::Mat>& normChannelsFloat,
    const std::vector<cv::Point2d>& relativeOffsets,
    const WaferPreprocessConfig& cfg,
    cv::Mat& outDetectFloat,
    cv::Mat& outDisplayFloat,
    cv::Mat& outCoverageMap,
    std::string* outErr = nullptr);

cv::Mat sharpenUltrasonicImageFloat(
    const cv::Mat& stitchedFloat,
    const WaferPreprocessConfig& cfg);

WaferPreprocessResult processSingleWaferImage(
    const cv::Mat& rawImg,
    const WaferPreprocessConfig& cfg,
    const LogCallback& logCb = nullptr);

WaferPreprocessResult processWaferChannels(
    const std::vector<cv::Mat>& rawChannels,
    const WaferPreprocessConfig& cfg,
    const LogCallback& logCb = nullptr);

struct QualityAuditReport {
    double bgStdBefore = 0.0;
    double bgStdAfter  = 0.0;
    double edgeGradBefore = 0.0;
    double edgeGradAfter  = 0.0;
    double gradGainPct    = 0.0;
    double maxOvershoot   = 0.0;
    bool   noisePass      = false;
};

QualityAuditReport evaluateSharpeningQuality(
    const cv::Mat& beforeU8,
    const cv::Mat& afterU8,
    const cv::Rect& goodAreaROI,
    int profileRowY,
    const std::string& savePrefix,
    const LogCallback& logCb = nullptr);

} // namespace wafer_sam
