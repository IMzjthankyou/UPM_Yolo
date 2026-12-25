#include "wafer_preprocess.hpp"
#include "wafer_preprocess_c_api.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;

static void Check(bool cond, const std::string& label, const std::string& detail = "") {
    if (cond) { g_pass++; std::cout << "  [GREEN PASS] " << label; }
    else      { g_fail++; std::cout << "  [RED   FAIL] " << label; }
    if (!detail.empty()) std::cout << " | " << detail;
    std::cout << "\n";
}

// 生成带有非周期丰富纹理的满视野矩形 IGBT/PCB 基板仿真图（8-bit 浮点基底）
static cv::Mat makeRichSubstrateFloat(int H, int W, uint64_t seed = 2026) {
    cv::RNG rng(seed);
    cv::Mat img(H, W, CV_32FC1, cv::Scalar(108.0f));

    // 柔和基底渐变
    for (int r = 0; r < H; ++r) {
        float* p = img.ptr<float>(r);
        for (int c = 0; c < W; ++c) {
            p[c] = 102.0f + 8.0f * std::sin(c * 0.008f) + 6.0f * std::cos(r * 0.009f);
        }
    }
    // 铜箔焊盘、非周期走线、微孔与器件结构（避免严格周期性）
    for (int k = 0; k < 220; ++k) {
        int x = rng.uniform(16, W - 48);
        int y = rng.uniform(16, H - 48);
        int rw = rng.uniform(14, 52);
        int rh = rng.uniform(12, 46);
        float val = (k % 3 == 0) ? rng.uniform(140.0f, 185.0f) : rng.uniform(55.0f, 88.0f);
        cv::rectangle(img, cv::Rect(x, y, rw, rh), cv::Scalar(val), -1);
        cv::rectangle(img, cv::Rect(x, y, rw, rh), cv::Scalar(val + 18.0f), 1);
    }
    for (int k = 0; k < 180; ++k) {
        cv::Point p1(rng.uniform(10, W - 10), rng.uniform(10, H - 10));
        cv::Point p2(std::clamp(p1.x + rng.uniform(-70, 70), 8, W - 8),
                     std::clamp(p1.y + rng.uniform(-70, 70), 8, H - 8));
        float val = (k % 2 == 0) ? 172.0f : 62.0f;
        cv::line(img, p1, p2, cv::Scalar(val), rng.uniform(1, 4));
    }
    for (int k = 0; k < 160; ++k) {
        cv::Point c(rng.uniform(16, W - 16), rng.uniform(16, H - 16));
        int rad = rng.uniform(3, 13);
        float val = (k % 2 == 0) ? 195.0f : 48.0f;
        cv::circle(img, c, rad, cv::Scalar(val), -1);
    }
    cv::Mat blurred;
    cv::GaussianBlur(img, blurred, cv::Size(0, 0), 1.3);
    return blurred;
}

// 从大基底图像按浮点坐标 (sx, sy) 亚像素裁切一个通道，并施加可选增益/偏置/噪声/奇偶行回程
static cv::Mat extractSubpixelTileFloat(
    const cv::Mat& baseFloat,
    double sx, double sy,
    int tileW, int tileH,
    double gain = 1.0,
    double bias = 0.0,
    double noiseStd = 1.5,
    double backlashX = 0.0,
    uint64_t seed = 100)
{
    cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
    M.at<double>(0, 0) = 1.0; M.at<double>(0, 2) = sx;
    M.at<double>(1, 1) = 1.0; M.at<double>(1, 2) = sy;
    cv::Mat tile;
    cv::warpAffine(baseFloat, tile, M, cv::Size(tileW, tileH),
                   cv::INTER_CUBIC | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);

    tile = tile * gain + bias;
    if (std::abs(backlashX) > 1e-6) {
        const int evN = (tileH + 1) / 2;
        cv::Mat ev(evN, tileW, tile.type());
        for (int r = 0; r < tileH; r += 2) tile.row(r).copyTo(ev.row(r / 2));
        cv::Mat Mb = cv::Mat::zeros(2, 3, CV_64F);
        Mb.at<double>(0, 0) = 1.0; Mb.at<double>(0, 2) = backlashX;
        Mb.at<double>(1, 1) = 1.0;
        cv::Mat evSh;
        cv::warpAffine(ev, evSh, Mb, ev.size(), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
        for (int r = 0; r < tileH; r += 2) evSh.row(r / 2).copyTo(tile.row(r));
    }
    if (noiseStd > 1e-6) {
        cv::RNG rng(seed);
        cv::Mat n(tileH, tileW, tile.type());
        rng.fill(n, cv::RNG::NORMAL, 0.0, noiseStd);
        tile += n;
    }
    cv::threshold(tile, tile, 255.0, 255.0, cv::THRESH_TRUNC);
    cv::threshold(tile, tile, 0.0, 0.0, cv::THRESH_TOZERO);
    return tile;
}

int main() {
    std::cout << "\n================ wafer_cscan_preprocess V2.6 通用化五维能力 + 算法专家优化回归 ================\n";

    // ========================================================================
    // Test 1 (维度 1): 满视野矩形基板 / IGBT / PCB 模式 (无黑底水槽)
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(1100, 960, 101);
        const int chH = 340, chW = 900;
        const std::vector<cv::Point2d> gtPos = {
            {20.0,  20.0},
            {26.4, 277.3},
            {18.2, 540.6},
            {23.8, 798.1}
        };
        const double gains[4] = {0.82, 1.0, 1.18, 0.88};
        const double biases[4] = {10.0, 0.0, -12.0, 7.0};
        const double bl[4] = {3.2, -2.4, 2.8, -1.9};

        std::vector<cv::Mat> chs(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[i].x, gtPos[i].y, chW, chH,
                                                 gains[i], biases[i], 2.0, bl[i], 1000 + i);
            f.convertTo(chs[i], CV_8UC1);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.activeGrayThreshold = 0.0;
        cfg.nominalOverlapY = 80;
        cfg.enableQualityWarning = true; // 满视野应自动跳过外围水槽气泡误报
        auto res = wafer_sam::processWaferChannels(chs, cfg);

        double maxErr = 0.0;
        for (int i = 1; i < 4; ++i) {
            double gtDx = gtPos[i].x - gtPos[i - 1].x;
            double gtDy = (gtPos[i].y - gtPos[i - 1].y) - (chH - cfg.nominalOverlapY);
            double err = std::hypot(res.channelDiags[i].overlapOffset.x - gtDx,
                                    res.channelDiags[i].overlapOffset.y - gtDy);
            maxErr = std::max(maxErr, err);
        }
        double maxGainErr = 0.0;
        for (int i = 0; i < 4; ++i) {
            double expectedGain = gains[1] / gains[i];
            maxGainErr = std::max(maxGainErr, std::abs(res.channelDiags[i].normGain - expectedGain));
        }

        Check(res.status == wafer_sam::PreprocessStatus::OK && !res.qualityWarning && maxErr < 0.25 && maxGainErr < 0.05,
              "Dim1 满视野矩形基板(IGBT/PCB): 零黑底水槽 + 去锯齿 + 亚像素配准 + 增益精准恢复",
              "maxErr=" + std::to_string(maxErr) + "px, maxGainErr=" + std::to_string(maxGainErr) +
              ", ms=" + std::to_string(res.totalTimeMs));
    }

    // ========================================================================
    // Test 2 (维度 2a): 4x1 横向排布 (HORIZONTAL_NX1) + 真实 X 向快扫回程解耦
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(860, 1280, 202);
        const int chH = 800, chW = 360;
        const int nomOv = 80;
        const std::vector<cv::Point2d> gtPos = {
            {20.0,  20.0},
            {296.5, 25.3},
            {581.2, 19.4},
            {859.6, 23.8}
        };
        const double bl[4] = {2.7, -3.1, 2.2, -1.6};
        std::vector<cv::Mat> chs(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[i].x, gtPos[i].y, chW, chH,
                                                 1.0, 0.0, 1.8, bl[i], 2000 + i);
            f.convertTo(chs[i], CV_8UC1);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.topology = wafer_sam::ChannelTopology::HORIZONTAL_NX1;
        cfg.backlashScanAxis = 0; // X 轴物理往复快扫，与 4x1 横向拼接完全解耦
        cfg.nominalOverlapY = nomOv;
        auto res = wafer_sam::processWaferChannels(chs, cfg);

        double maxPoseErr = 0.0;
        double minGtX = gtPos[0].x, minGtY = gtPos[0].y;
        for (const auto& p : gtPos) { minGtX = std::min(minGtX, p.x); minGtY = std::min(minGtY, p.y); }
        for (int i = 0; i < 4; ++i) {
            double gx = gtPos[i].x - minGtX, gy = gtPos[i].y - minGtY;
            double err = std::hypot(res.channelDiags[i].globalPose.x - gx,
                                    res.channelDiags[i].globalPose.y - gy);
            maxPoseErr = std::max(maxPoseErr, err);
        }
        Check(res.status == wafer_sam::PreprocessStatus::OK && maxPoseErr < 0.35 &&
              res.detectImg.cols > 1100 && res.detectImg.rows >= 800,
              "Dim2a 4x1横向排布(HORIZONTAL_NX1) + 独立物理快扫轴消锯齿",
              "maxPoseErr=" + std::to_string(maxPoseErr) + "px, out=" +
              std::to_string(res.detectImg.cols) + "x" + std::to_string(res.detectImg.rows));
    }

    // ========================================================================
    // Test 3 (维度 2b): 2x2 田字格 (GRID_2X2) + 闭环全局位姿平差 + 2D 全局亮度均衡
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(960, 960, 303);
        const int chH = 480, chW = 480;
        const std::vector<cv::Point2d> gtPos = {
            {20.0,  20.0},   // 0: top-left
            {416.4, 24.7},   // 1: top-right (ovX ~ 83.6)
            {25.3,  418.2},  // 2: bot-left  (ovY ~ 81.8)
            {421.8, 422.6}   // 3: bot-right
        };
        const double gains[4] = {0.78, 1.00, 1.22, 0.85};
        const double biases[4] = {9.0, 0.0, -14.0, 6.0};
        std::vector<cv::Mat> chs(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[i].x, gtPos[i].y, chW, chH,
                                                 gains[i], biases[i], 1.8, 0.0, 3000 + i);
            f.convertTo(chs[i], CV_8UC1);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.topology = wafer_sam::ChannelTopology::GRID_2X2;
        cfg.nominalOverlapY = 80;
        cfg.enableBacklashAlign = false;
        auto res = wafer_sam::processWaferChannels(chs, cfg);

        double minGtX = gtPos[0].x, minGtY = gtPos[0].y;
        for (const auto& p : gtPos) { minGtX = std::min(minGtX, p.x); minGtY = std::min(minGtY, p.y); }
        double maxPoseErr = 0.0;
        for (int i = 0; i < 4; ++i) {
            double gx = gtPos[i].x - minGtX, gy = gtPos[i].y - minGtY;
            double err = std::hypot(res.channelDiags[i].globalPose.x - gx,
                                    res.channelDiags[i].globalPose.y - gy);
            maxPoseErr = std::max(maxPoseErr, err);
        }
        double maxCov = 0.0;
        cv::minMaxLoc(res.coverageMap, nullptr, &maxCov);
        double maxGainErr = 0.0;
        for (int i = 0; i < 4; ++i) {
            maxGainErr = std::max(maxGainErr, std::abs(res.channelDiags[i].normGain - (gains[1] / gains[i])));
        }

        Check(res.status == wafer_sam::PreprocessStatus::OK &&
              res.loopClosureErrorPx < 0.35 && maxPoseErr < 0.35 && maxCov == 4.0 && maxGainErr < 0.05,
              "Dim2b 2x2田字格(GRID_2X2): 闭环全局位姿平差 + 4路交汇覆盖 + 全局辐射均衡",
              "loopErr=" + std::to_string(res.loopClosureErrorPx) + "px, maxPoseErr=" +
              std::to_string(maxPoseErr) + "px, maxGainErr=" + std::to_string(maxGainErr));
    }

    // ========================================================================
    // Test 4 (维度 2c): 乱序输入自动拓扑发现 (AUTO_TOPOLOGY) - 乱序 1x4 & 乱序 2x2
    // ========================================================================
    {
        // 4a: 乱序 2x2: 传入顺序 [3, 0, 2, 1]，且 nominalOverlapY = 0 完全盲拼！
        cv::Mat base = makeRichSubstrateFloat(960, 960, 404);
        const int chH = 490, chW = 490;
        const std::vector<cv::Point2d> gtGrid = {
            {20.0,  20.0},   // logical 0
            {390.5, 23.2},   // logical 1 (ovX ~ 120)
            {24.6,  380.4},  // logical 2 (ovY ~ 130)
            {394.8, 383.9}   // logical 3
        };
        const int perm[4] = {3, 0, 2, 1}; // 彻底打乱传入顺序
        std::vector<cv::Mat> shuffled(4);
        for (int i = 0; i < 4; ++i) {
            int p = perm[i];
            cv::Mat f = extractSubpixelTileFloat(base, gtGrid[p].x, gtGrid[p].y, chW, chH,
                                                 1.0, 0.0, 1.8, 0.0, 4000 + i);
            f.convertTo(shuffled[i], CV_8UC1);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.topology = wafer_sam::ChannelTopology::AUTO_TOPOLOGY;
        cfg.autoEstimateOverlap = true;
        cfg.nominalOverlapY = 0;
        cfg.enableBacklashAlign = false;
        auto res = wafer_sam::processWaferChannels(shuffled, cfg);

        double minGtX = gtGrid[0].x, minGtY = gtGrid[0].y;
        for (const auto& pt : gtGrid) { minGtX = std::min(minGtX, pt.x); minGtY = std::min(minGtY, pt.y); }
        double maxPoseErr = 0.0;
        for (int i = 0; i < 4; ++i) {
            int p = perm[i];
            double err = std::hypot(res.channelDiags[i].globalPose.x - (gtGrid[p].x - minGtX),
                                    res.channelDiags[i].globalPose.y - (gtGrid[p].y - minGtY));
            maxPoseErr = std::max(maxPoseErr, err);
        }
        Check(res.status == wafer_sam::PreprocessStatus::OK &&
              res.resolvedTopology == wafer_sam::ChannelTopology::GRID_2X2 &&
              res.loopClosureErrorPx < 0.5 && maxPoseErr < 0.5,
              "Dim2c 乱序2x2完全盲拼(AUTO_TOPOLOGY, [3,0,2,1], ovX=120/ovY=130未知)",
              "loopErr=" + std::to_string(res.loopClosureErrorPx) + "px, maxPoseErr=" + std::to_string(maxPoseErr) + "px");
    }

    // ========================================================================
    // Test 5 (维度 3): Stage 1.5 未知重叠量盲搜 (Padfield FFT ZNCC: 12%小重叠 + 34%大重叠 + 65px大横向错位)
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(1300, 1100, 505);
        const int chH = 380, chW = 900;
        // 3 条缝故意设置截然不同的未知重叠高度：ov01=48px(12.6%), ov12=132px(34.7%), ov23=95px(25%) 且含 +65px 大横向偏移！
        const std::vector<cv::Point2d> gtPos = {
            {80.0,  20.0},
            {145.3, 20.0 + chH - 48.4},
            {92.7,  20.0 + chH - 48.4 + chH - 132.6},
            {128.4, 20.0 + chH - 48.4 + chH - 132.6 + chH - 95.2}
        };
        std::vector<cv::Mat> chs(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[i].x, gtPos[i].y, chW, chH,
                                                 1.0, 0.0, 2.0, 0.0, 5000 + i);
            f.convertTo(chs[i], CV_8UC1);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.autoEstimateOverlap = true;
        cfg.nominalOverlapY = 0; // 完全不提供重叠先验
        cfg.enableBacklashAlign = false;
        auto res = wafer_sam::processWaferChannels(chs, cfg);

        double maxErr = 0.0;
        for (int i = 1; i < 4; ++i) {
            double gtDx = gtPos[i].x - gtPos[i - 1].x;
            double gtOv = chH - (gtPos[i].y - gtPos[i - 1].y);
            double estDx = res.channelDiags[i].overlapOffset.x;
            double estOv = res.channelDiags[i].discoveredOverlapPx;
            maxErr = std::max(maxErr, std::hypot(estDx - gtDx, estOv - gtOv));
        }
        Check(res.status == wafer_sam::PreprocessStatus::OK && maxErr < 0.35,
              "Dim3 Stage1.5未知重叠盲搜(12.6%~34.7%混合重叠 + +65px大横移 -> 亚像素精修)",
              "maxErr=" + std::to_string(maxErr) + "px, discovered=[" +
              std::to_string(res.channelDiags[1].discoveredOverlapPx) + ", " +
              std::to_string(res.channelDiags[2].discoveredOverlapPx) + ", " +
              std::to_string(res.channelDiags[3].discoveredOverlapPx) + "]");
    }

    // ========================================================================
    // Test 6 (维度 4a): 16-bit 原始 C-Scan 无损输入输出（C++ 与 纯 C ABI DLL 双验）
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(1000, 880, 606);
        const int chH = 310, chW = 820;
        const std::vector<cv::Point2d> gtPos = {
            {20.0, 20.0}, {24.5, 250.3}, {18.7, 480.8}, {22.1, 710.2}
        };
        std::vector<cv::Mat> ch16(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[i].x, gtPos[i].y, chW, chH,
                                                 1.0, 0.0, 1.5, 0.0, 6000 + i);
            f.convertTo(ch16[i], CV_16UC1, 65535.0 / 255.0);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.nominalOverlapY = 80;
        cfg.preserve16BitOutput = true;
        cfg.input16BitMaxValue = 65535.0;
        cfg.enableBacklashAlign = false;
        auto res = wafer_sam::processWaferChannels(ch16, cfg);

        // 同时验证纯 C ABI DLL 支持 16-bit 输入与 16-bit 零拷贝视图导出！
        WspImageView views[4];
        for (int i = 0; i < 4; ++i) {
            views[i] = {ch16[i].data, ch16[i].cols, ch16[i].rows, static_cast<int>(ch16[i].step), 16, 1};
        }
        // 生成临时 YAML 供 C-API 测试
        const std::string tmpYaml = "v26_tmp_16bit.yaml";
        cfg.saveToYaml(tmpYaml);
        WspResultHandle h = nullptr;
        WspResultSummary sum{};
        int rc = wsp_process_channels(views, 4, tmpYaml.c_str(), &h, &sum);
        WspImageView detV{};
        int topo = -1, bitD = 0, outCh = 0;
        double loopE = -1.0;
        bool dllOk = (rc == WSP_OK && h != nullptr &&
                      wsp_result_get_detect_image(h, &detV) == WSP_OK &&
                      wsp_result_get_topology_info(h, &topo, &loopE, &bitD, &outCh) == WSP_OK &&
                      detV.bit_depth == 16 && detV.channels == 1 && bitD == 16 && outCh == 1 &&
                      detV.width == res.detectImg.cols && detV.height == res.detectImg.rows);
        wsp_result_destroy(h);
        std::remove(tmpYaml.c_str());

        double minV = 0.0, maxV = 0.0;
        cv::minMaxLoc(res.detectImg, &minV, &maxV);
        Check(res.status == wafer_sam::PreprocessStatus::OK &&
              res.detectImg.type() == CV_16UC1 && res.outputBitDepth == 16 && maxV > 30000.0 && dllOk,
              "Dim4a 16-bit原始超声图(CV_16UC1)无损拼接 + 纯C ABI DLL 16-bit 透传",
              "outType=CV_16UC1, maxVal=" + std::to_string(maxV) + ", dll16bit=" + (dllOk ? "OK" : "FAIL"));
    }

    // ========================================================================
    // Test 7 (维度 4b): 伪彩双极性红蓝 C-Scan 保色拼接 (颜色张量梯度配准 + 零色偏 LUT 保护)
    // ========================================================================
    {
        // 构造双极性红蓝伪彩声学图（等亮度红/蓝相位反转边界 + 纯蓝分层斑 + 纯红强回波）
        const int H = 960, W = 880;
        cv::Mat baseGray = makeRichSubstrateFloat(H, W, 707);
        cv::Mat baseBgr(H, W, CV_32FC3, cv::Scalar(18.0f, 18.0f, 18.0f));
        for (int r = 0; r < H; ++r) {
            const float* pg = baseGray.ptr<float>(r);
            cv::Vec3f* pc = baseBgr.ptr<cv::Vec3f>(r);
            for (int c = 0; c < W; ++c) {
                float d = pg[c] - 105.0f;
                if (d >= 0.0f) {
                    // 正相位回波 -> 红色通道映射
                    pc[c] = cv::Vec3f(10.0f, 12.0f, std::clamp(80.0f + 2.2f * d, 0.0f, 250.0f));
                } else {
                    // 负相位分层 -> 蓝色通道映射
                    pc[c] = cv::Vec3f(std::clamp(80.0f + 2.2f * (-d), 0.0f, 250.0f), 12.0f, 10.0f);
                }
            }
        }
        // 在接缝附近放纯红/纯蓝特征点检验绝不混出假紫色
        cv::circle(baseBgr, cv::Point(440, 265), 18, cv::Scalar(0.0f, 0.0f, 240.0f), -1);
        cv::circle(baseBgr, cv::Point(520, 265), 18, cv::Scalar(240.0f, 0.0f, 0.0f), -1);

        const int chH = 300, chW = 820;
        const std::vector<cv::Point2d> gtPos = {
            {20.0, 20.0}, {25.8, 241.6}, {19.4, 463.2}, {23.6, 682.5}
        };
        std::vector<cv::Mat> chColor(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f3 = extractSubpixelTileFloat(baseBgr, gtPos[i].x, gtPos[i].y, chW, chH,
                                                  1.0, 0.0, 0.0, (i % 2 == 0) ? 2.5 : -2.2, 7000 + i);
            f3.convertTo(chColor[i], CV_8UC3);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.nominalOverlapY = 80;
        cfg.colorMode = wafer_sam::ColorProcessMode::AUTO_DETECT; // 自动检测伪彩并保色
        auto res = wafer_sam::processWaferChannels(chColor, cfg);

        double maxErr = 0.0;
        for (int i = 1; i < 4; ++i) {
            double gtDx = gtPos[i].x - gtPos[i - 1].x;
            double gtDy = (gtPos[i].y - gtPos[i - 1].y) - (chH - cfg.nominalOverlapY);
            maxErr = std::max(maxErr, std::hypot(res.channelDiags[i].overlapOffset.x - gtDx,
                                                 res.channelDiags[i].overlapOffset.y - gtDy));
        }
        // 检验红点与蓝点在 detectImg 中严格保持纯色（未退化成灰度，也未混成假紫）
        const int checkXRed = static_cast<int>(std::round(440.0 - 19.4));
        const int checkXBlu = static_cast<int>(std::round(520.0 - 19.4));
        const int checkY    = static_cast<int>(std::round(265.0 - 20.0));
        cv::Vec3b pRed = res.detectImg.at<cv::Vec3b>(checkY, checkXRed);
        cv::Vec3b pBlu = res.detectImg.at<cv::Vec3b>(checkY, checkXBlu);
        bool colorPure = (pRed[2] > 210 && pRed[0] < 20) && (pBlu[0] > 210 && pBlu[2] < 20);

        Check(res.status == wafer_sam::PreprocessStatus::OK &&
              res.detectImg.type() == CV_8UC3 && res.outputChannels == 3 && maxErr < 0.30 && colorPure,
              "Dim4b 双极性红蓝伪彩C-Scan: 颜色张量梯度配准 + 保色LUT零失真",
              "maxErr=" + std::to_string(maxErr) + "px, red=(" + std::to_string(pRed[0]) + "," +
              std::to_string(pRed[2]) + "), blue=(" + std::to_string(pBlu[0]) + "," + std::to_string(pBlu[2]) + ")");
    }

    // ========================================================================
    // Test 8 (维度 5): 各通道不等高且不等宽 + 未知重叠盲拼
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(1200, 1050, 808);
        const int chHs[4] = {340, 410, 310, 380};
        const int chWs[4] = {920, 960, 890, 940};
        const std::vector<cv::Point2d> gtPos = {
            {30.0, 20.0},
            {18.4, 20.0 + 340 - 72.5},
            {44.2, 20.0 + 340 - 72.5 + 410 - 108.3},
            {22.6, 20.0 + 340 - 72.5 + 410 - 108.3 + 310 - 64.8}
        };
        std::vector<cv::Mat> chs(4);
        for (int i = 0; i < 4; ++i) {
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[i].x, gtPos[i].y, chWs[i], chHs[i],
                                                 1.0, 0.0, 1.8, 0.0, 8000 + i);
            f.convertTo(chs[i], CV_8UC1);
        }

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.autoEstimateOverlap = true;
        cfg.nominalOverlapY = 0;
        cfg.enableBacklashAlign = false;
        auto res = wafer_sam::processWaferChannels(chs, cfg);

        double minGtX = gtPos[0].x, minGtY = gtPos[0].y;
        for (const auto& p : gtPos) { minGtX = std::min(minGtX, p.x); minGtY = std::min(minGtY, p.y); }
        double maxPoseErr = 0.0;
        for (int i = 0; i < 4; ++i) {
            double err = std::hypot(res.channelDiags[i].globalPose.x - (gtPos[i].x - minGtX),
                                    res.channelDiags[i].globalPose.y - (gtPos[i].y - minGtY));
            maxPoseErr = std::max(maxPoseErr, err);
        }
        Check(res.status == wafer_sam::PreprocessStatus::OK && maxPoseErr < 0.40,
              "Dim5 任意不等高/不等宽4通道(340/410/310/380 x 920/960/890/940)盲拼",
              "maxPoseErr=" + std::to_string(maxPoseErr) + "px");
    }

    // ========================================================================
    // Test 9 (SAM 专家升级): MIN_ERROR_SEAM (DP 最优避缺陷/单探头气泡硬缝)
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(700, 860, 909);
        const int chH = 380, chW = 800;
        cv::Mat ch0f = extractSubpixelTileFloat(base, 20.0, 20.0,  chW, chH, 1.0, 0.0, 1.0, 0.0, 9001);
        cv::Mat ch1f = extractSubpixelTileFloat(base, 20.0, 300.0, chW, chH, 1.0, 0.0, 1.0, 0.0, 9002);
        // 模拟仅附着在 Ch0 探头声学透镜上的局部微气泡伪影（落在重叠带中线附近 y = chH - 42 = 338）
        cv::circle(ch0f, cv::Point(400, chH - 42), 14, cv::Scalar(2.0f), -1);

        cv::Mat ch0, ch1;
        ch0f.convertTo(ch0, CV_8UC1);
        ch1f.convertTo(ch1, CV_8UC1);

        wafer_sam::WaferPreprocessConfig cfgMid;
        cfgMid.fullFovMode = true;
        cfgMid.nominalOverlapY = 100;
        cfgMid.enableBacklashAlign = false;
        cfgMid.enableSharpen = false;
        cfgMid.detectMode = wafer_sam::DetectStitchMode::HARD_SEAM;
        auto resMid = wafer_sam::processWaferChannels({ch0, ch1}, cfgMid);

        wafer_sam::WaferPreprocessConfig cfgDp = cfgMid;
        cfgDp.detectMode = wafer_sam::DetectStitchMode::MIN_ERROR_SEAM;
        auto resDp = wafer_sam::processWaferChannels({ch0, ch1}, cfgDp);

        // 统计中线气泡区域 [y=324..352, x=386..414] 残留的死黑像素数（< 20）
        cv::Rect bubRect(386, 324, 28, 28);
        int darkMid = cv::countNonZero(resMid.detectImg(bubRect) < 20);
        int darkDp  = cv::countNonZero(resDp.detectImg(bubRect) < 20);

        Check(resDp.status == wafer_sam::PreprocessStatus::OK && darkMid > 100 && darkDp == 0,
              "SAM专家升级 Stage4 DP最优硬缝(MIN_ERROR_SEAM): 自动绕开单探头透镜附着气泡",
              "darkPx_midline=" + std::to_string(darkMid) + " -> darkPx_DP=" + std::to_string(darkDp));
    }

    // ========================================================================
    // Test 10 (维度 2d): 乱序 1x4 纵排自动发现 (AUTO_TOPOLOGY 识别 VERTICAL_1XN + 正确重排)
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(1100, 920, 1010);
        const int chH = 340, chW = 860;
        const std::vector<cv::Point2d> gtPos = {
            {20.0, 20.0}, {24.2, 268.5}, {17.6, 514.2}, {22.8, 756.7}
        };
        const int perm[4] = {2, 0, 3, 1};
        std::vector<cv::Mat> shuffled(4);
        for (int i = 0; i < 4; ++i) {
            int p = perm[i];
            cv::Mat f = extractSubpixelTileFloat(base, gtPos[p].x, gtPos[p].y, chW, chH,
                                                 1.0, 0.0, 1.8, 0.0, 10000 + i);
            f.convertTo(shuffled[i], CV_8UC1);
        }
        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.topology = wafer_sam::ChannelTopology::AUTO_TOPOLOGY;
        cfg.autoEstimateOverlap = true;
        cfg.nominalOverlapY = 0;
        cfg.enableBacklashAlign = false;
        auto res = wafer_sam::processWaferChannels(shuffled, cfg);

        // perm={2,0,3,1} 对应真实从上到下顺序应为 输入索引 [1, 3, 0, 2]
        const std::vector<int> expOrder = {1, 3, 0, 2};
        Check(res.status == wafer_sam::PreprocessStatus::OK &&
              res.resolvedTopology == wafer_sam::ChannelTopology::VERTICAL_1XN &&
              res.resolvedOrder == expOrder,
              "Dim2d 乱序1x4纵排完全盲拼(AUTO_TOPOLOGY自动识别VERTICAL_1XN及精确排序)",
              "resolvedOrder=[" + std::to_string(res.resolvedOrder[0]) + "," +
              std::to_string(res.resolvedOrder[1]) + "," + std::to_string(res.resolvedOrder[2]) + "," +
              std::to_string(res.resolvedOrder[3]) + "]");
    }

    // ========================================================================
    // Test 11 (SAM 专家升级): 异方差高噪精确方差比 Huber-Deming 去稀释验证
    // ========================================================================
    {
        cv::Mat base = makeRichSubstrateFloat(640, 860, 1111);
        const int chH = 340, chW = 800;
        // Ch0 极干净(sigma=1.2), Ch1 极高噪(sigma=10.5) 且 0.65x 衰减 + 偏置 -8
        cv::Mat ch0f = extractSubpixelTileFloat(base, 20.0, 20.0,  chW, chH, 1.00,  0.0, 1.2,  0.0, 11001);
        cv::Mat ch1f = extractSubpixelTileFloat(base, 23.4, 276.6, chW, chH, 0.65, -8.0, 10.5, 0.0, 11002);
        cv::Mat ch0, ch1;
        ch0f.convertTo(ch0, CV_8UC1);
        ch1f.convertTo(ch1, CV_8UC1);

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.fullFovMode = true;
        cfg.refChannelIdx = 0;
        cfg.nominalOverlapY = 80;
        cfg.enableBacklashAlign = false;
        cfg.enableSnrEqualization = false;
        cfg.enableSharpen = false;
        cfg.useDemingGainFit = true;
        auto res = wafer_sam::processWaferChannels({ch0, ch1}, cfg);

        const double expGain = 1.0 / 0.65; // ~1.5385
        const double gainErr = std::abs(res.channelDiags[1].normGain - expGain);
        Check(res.status == wafer_sam::PreprocessStatus::OK && gainErr < 0.06,
              "SAM专家升级 Stage3 异方差(sigma 1.2 vs 10.5)精确方差比Deming无稀释增益恢复",
              "estGain=" + std::to_string(res.channelDiags[1].normGain) +
              " vs true=" + std::to_string(expGain) + " (err=" + std::to_string(gainErr) + ")");
    }

    std::cout << "================================================================================\n";
    std::cout << "V2.6 通用化与专家优化回归总结: PASS=" << g_pass << "  FAIL=" << g_fail << "\n";
    return (g_fail == 0) ? 0 : 1;
}
