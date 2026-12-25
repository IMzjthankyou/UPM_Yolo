#include "wafer_preprocess.hpp"
#include "wafer_preprocess_c_api.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
static void Check(bool cond, const std::string& label, const std::string& detail = "") {
    if (cond) { g_pass++; std::cout << "  [GREEN PASS] " << label; }
    else      { g_fail++; std::cout << "  [RED   FAIL] " << label; }
    if (!detail.empty()) std::cout << " | " << detail;
    std::cout << "\n";
}

int main(int argc, char** argv) {
    fs::path root = (argc >= 2) ? fs::path(argv[1]) : fs::current_path();
    fs::path cfgPath = root / "config" / "wafer_preprocess.yaml";
    fs::path testRoot = root / "build" / "test_data";

    std::cout << "\n================ wafer_cscan_preprocess V2.4 五大暗坑修复 + 7场景实测 ================\n";

    // --- Test 1: 修复暗坑 3 (YAML 入口范围安检门) ---
    {
        wafer_sam::WaferPreprocessConfig bad;
        bad.minGain = 1.6;
        bad.maxGain = 0.8;  // 倒挂区间!
        std::string err;
        bool ok1 = bad.validateConfig(&err);

        wafer_sam::WaferPreprocessConfig bad2;
        bad2.focalSpotRadiusPx = -2.0;  // 负数焦斑半径 -> 过去会令 OpenCV 抛异常!
        std::string err2;
        bool ok2 = bad2.validateConfig(&err2);

        wafer_sam::WaferPreprocessConfig bad3;
        bad3.stepX_um = 0.0;
        std::string err3;
        bool ok3 = bad3.validateConfig(&err3);

        // 实测经 processWaferChannels 也能安全返回 ERR_INVALID_CONFIG 而非崩溃
        cv::Mat dummy(64, 64, CV_8UC1, cv::Scalar(120));
        auto r = wafer_sam::processSingleWaferImage(dummy, bad2);
        Check(!ok1 && !ok2 && !ok3 && r.status == wafer_sam::PreprocessStatus::ERR_INVALID_CONFIG,
              "Fix#3 YAML/Config范围安检门: 拦截倒挂gain/负焦斑/零步距，0异常崩溃",
              err + " ; " + err2);
    }

    // --- Test 2: 修复暗坑 1 (Stage 1 全部有效块越界/失效 -> 显式触发护栏告警，不再静默装成正常跳过!) ---
    {
        // 构造非周期特征 (防周期网格 +18px 混叠成 -10px!)，再把偶数行强行错位 +18 px (> maxBacklashPx = 10.0)!
        cv::Mat img(128, 384, CV_8UC1, cv::Scalar(100));
        cv::RNG rng(2026);
        for (int k = 0; k < 24; ++k) {
            int rx = rng.uniform(24, 340);
            int ry = rng.uniform(14, 100);
            int rw = rng.uniform(5, 17);
            int rh = rng.uniform(12, 28);
            int val = (k % 2 == 0) ? 185 : 55;
            cv::rectangle(img, cv::Rect(rx, ry, rw, rh), cv::Scalar(val), -1);
        }
        cv::Mat warped = img.clone();
        cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
        M.at<double>(0, 0) = 1.0;
        M.at<double>(0, 2) = 18.0;
        M.at<double>(1, 1) = 1.0;
        cv::Mat evenRows(64, 384, CV_8UC1), evenShifted;
        for (int r = 0; r < 64; ++r) img.row(2 * r).copyTo(evenRows.row(r));
        cv::warpAffine(evenRows, evenShifted, M, evenRows.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        for (int r = 0; r < 64; ++r) evenShifted.row(r).copyTo(warped.row(2 * r));

        wafer_sam::WaferPreprocessConfig cfg;
        cfg.maxBacklashPx = 10.0;
        cfg.enableSharpen = false;
        auto res = wafer_sam::processSingleWaferImage(warped, cfg);
        // 同时测纯白噪脱耦无纹理图 -> 同样必须显式触发 Stage 1 护栏告警!
        cv::Mat flatNoise(128, 256, CV_8UC1);
        cv::randn(flatNoise, 110.0, 2.0);
        auto resFlat = wafer_sam::processSingleWaferImage(flatNoise, cfg);
        Check(res.status == wafer_sam::PreprocessStatus::ERR_ROW_ALIGN_OVERFLOW &&
              res.channelDiags[0].backlashGuardrailTripped &&
              res.channelDiags[0].backlashOverflowDetected &&
              !res.channelDiags[0].backlashSkipped &&
              resFlat.status == wafer_sam::PreprocessStatus::WARN_FALLBACK_USED &&
              resFlat.channelDiags[0].backlashGuardrailTripped,
              "Fix#1+V2.5 Stage1 18px超界熔断(2002) & 无纹理脱耦护栏(3002): 严格区分物理熔断与降级",
              "overbound_status=" + std::to_string(res.statusCode()) +
              " flat_status=" + std::to_string(resFlat.statusCode()));
    }

    // --- Test 3: 修复暗坑 2 (Stage 3 shadingMinSpanRatio 2x跨度修正: 窄弦不外推，宽弦正常补偿) ---
    {
        cv::Mat ch0(160, 400, CV_32FC1, cv::Scalar(0.0f));
        cv::Mat ch1(160, 400, CV_32FC1, cv::Scalar(0.0f));
        for (int r = 0; r < 160; ++r) {
            for (int c = 150; c < 250; ++c) {
                double xn = (c - 200.0) / 200.0;
                ch0.at<float>(r, c) = static_cast<float>(110.0 + 15.0 * std::sin(c * 0.2));
                ch1.at<float>(r, c) = static_cast<float>((110.0 + 15.0 * std::sin(c * 0.2)) * (1.0 + 0.18 * xn));
            }
        }
        wafer_sam::WaferPreprocessConfig cfg;
        cfg.refChannelIdx = 0;
        cfg.nominalOverlapY = 80;
        cfg.enableShadingCompensation = true;
        cfg.shadingMinSpanRatio = 0.35;
        std::vector<wafer_sam::ChannelDiagInfo> diags(2);
        std::vector<cv::Point2d> offs = {{0.0, 0.0}};
        wafer_sam::normalizeChannelGrayscaleFloat({ch0, ch1}, offs, cfg, &diags);
        Check(std::abs(diags[1].shadingSlope) < 1e-6,
              "Fix#2 Stage3 25%窄弦重叠区 (spanNorm=0.50 < 0.70): 安全跳过水距斜坡外推",
              "shadingSlope=" + std::to_string(diags[1].shadingSlope));
    }

    // --- Test 4 & 5: 修复暗坑 4 (Stage 5 窄带显示图锐化位级一致) & 暗坑 5 (纯 C ABI v2 DLL) ---
    const std::vector<std::string> scenarios = {
        "baseline", "tilt", "water_shading", "overlap_artifacts",
        "weak_defects", "correlated_speckle", "full_stress"
    };
    int sc_ok = 0;
    double full_stress_ms = 0.0;
    double tilt_applied_deg = 0.0;
    bool stage5_bit_exact_checked = false;
    bool c_api_checked = false;

    wafer_sam::WaferPreprocessConfig prodCfg;
    std::string yErr;
    bool yLoaded = prodCfg.loadFromYaml(cfgPath.string(), &yErr);
    Check(yLoaded, "加载默认 V2.5 YAML 并通过安检门", yLoaded ? cfgPath.string() : yErr);

    for (const auto& sc : scenarios) {
        fs::path sdir = testRoot / sc;
        if (!fs::exists(sdir / "ch0.png")) continue;
        std::vector<cv::Mat> chs;
        for (int i = 0; i < 4; ++i) chs.push_back(cv::imread((sdir / ("ch" + std::to_string(i) + ".png")).string(), cv::IMREAD_GRAYSCALE));

        auto res = wafer_sam::processWaferChannels(chs, prodCfg, nullptr);
        const bool expectWarn3001 = (sc == "overlap_artifacts" || sc == "full_stress");
        bool statusOk = expectWarn3001
            ? (res.status == wafer_sam::PreprocessStatus::WARN_NEED_REVIEW && res.qualityWarning)
            : (res.status == wafer_sam::PreprocessStatus::OK && !res.qualityWarning);
        bool ok = statusOk && !res.detectImg.empty() && !res.displayImg.empty() && !res.coverageMap.empty();
        if (sc == "tilt") {
            tilt_applied_deg = res.channelDiags[2].appliedDeTiltDeg;
            ok = ok && (std::abs(tilt_applied_deg - 0.22) < 0.08) && (std::abs(res.channelDiags[2].estimatedTiltDeg) < 0.06);
        }
        if (sc == "full_stress") {
            full_stress_ms = res.totalTimeMs;
            cv::Mat diff;
            cv::absdiff(res.detectImg, res.displayImg, diff);
            double topMaxDiff = 0.0;
            cv::minMaxLoc(diff.rowRange(0, 120), nullptr, &topMaxDiff);
            stage5_bit_exact_checked = (topMaxDiff == 0.0);

            // 验证 Fix#5: 通过纯 C ABI v2 动态库 (wafer_preprocess_dll) 跑 full_stress，输出与 C++ 100% 一致!
            WspImageView views[4];
            for (int i = 0; i < 4; ++i) {
                views[i] = {chs[i].data, chs[i].cols, chs[i].rows, static_cast<int>(chs[i].step), 8, 1};
            }
            WspResultHandle h = nullptr;
            WspResultSummary sum{};
            int crc = wsp_process_channels(views, 4, cfgPath.string().c_str(), &h, &sum);
            WspImageView detV{}, dispV{}, covV{};
            WspChannelDiag ch2Diag{};
            bool got = (crc == WSP_WARN_NEED_REVIEW) && (sum.quality_warning == 1) && (h != nullptr) &&
                       (wsp_result_get_detect_image(h, &detV) == WSP_OK) &&
                       (wsp_result_get_display_image(h, &dispV) == WSP_OK) &&
                       (wsp_result_get_coverage_map(h, &covV) == WSP_OK) &&
                       (wsp_result_get_channel_diag(h, 2, &ch2Diag) == WSP_OK) &&
                       (detV.width == res.detectImg.cols && detV.height == res.detectImg.rows);
            if (got) {
                cv::Mat cDet(detV.height, detV.width, CV_8UC1, const_cast<uint8_t*>(detV.data), detV.stride);
                double cDiff = cv::norm(cDet, res.detectImg, cv::NORM_INF);
                c_api_checked = (cDiff == 0.0 && std::abs(ch2Diag.applied_de_tilt_deg) > 0.10);
            }
            wsp_result_destroy(h);
        }
        if (ok) sc_ok++;
    }

    if (fs::exists(testRoot / "full_stress" / "ch0.png")) {
        Check(sc_ok == 7,
              "7大真实压测场景(baseline~full_stress)全通: 5洁净场景OK(0) + 2气泡/饱和场景精准报3001",
              "passed=" + std::to_string(sc_ok) + "/7, tilt_Ch2_corrected=" + std::to_string(tilt_applied_deg) +
              " deg, full_stress_ms=" + std::to_string(full_stress_ms) + " ms");
        Check(stage5_bit_exact_checked,
              "Fix#4 Stage5 接缝窄带增量锐化: 非接缝区与检测图 0 差异 (省去近半重复滤波算力)");
        Check(c_api_checked,
              "Fix#5 纯 C ABI v2 动态库 (wafer_preprocess_dll) 跑 full_stress 与 C++ 位级 0 误差 + 3001 透传");
    }

    std::cout << "========================================================================\n";
    std::cout << "V2.5 融合修复回归总结: PASS=" << g_pass << "  FAIL=" << g_fail << "\n";
    return (g_fail == 0) ? 0 : 1;
}
