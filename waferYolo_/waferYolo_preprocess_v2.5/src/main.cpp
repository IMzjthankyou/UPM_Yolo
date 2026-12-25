#include "wafer_preprocess.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void consoleLogger(wafer_sam::LogLevel level, const std::string& msg) {
    const char* tag = (level == wafer_sam::LogLevel::ERR)  ? "[ERROR] " :
                      (level == wafer_sam::LogLevel::WARN) ? "[WARN]  " : "[INFO]  ";
    if (level == wafer_sam::LogLevel::ERR) {
        std::cerr << tag << msg << "\n";
    } else {
        std::cout << tag << msg << "\n";
    }
}

static void printUsage(const char* exeName) {
    std::cout
        << "用法:\n"
        << "  1) 生成默认 YAML 配置文件:\n"
        << "     " << exeName << " --init-config wafer_preprocess.yaml\n\n"
        << "  2) 直接处理单张超声 C-scan 图像 (支持 8-bit/16-bit 灰度及伪彩 RGB):\n"
        << "     " << exeName << " --config wafer_preprocess.yaml --out out_dir [--diag-json diag.json] wafer_raw.png\n\n"
        << "  3) 处理多通道超声 C-scan 拼接 (1xN / Nx1 / 2x2 / 乱序自动拓扑 / 盲搜重叠):\n"
        << "     " << exeName << " --config wafer_preprocess.yaml --out out_dir [可选覆写项] ch0.png ch1.png ch2.png ch3.png\n\n"
        << "  可选 CLI 覆写项 (V2.6):\n"
        << "     --topology <0|1|2|3>     0=1xN纵排, 1=Nx1横排, 2=2x2田字格, 3=乱序自动发现\n"
        << "     --auto-overlap           启用 Stage 1.5 未知重叠量全局盲搜 (Padfield FFT ZNCC)\n"
        << "     --full-fov               满视野矩形基板/IGBT/PCB模式 (无黑底水槽)\n"
        << "     --detect-mode <0|1|2>    0=中线硬缝, 1=保峰最大, 2=DP最优避缺陷硬缝\n"
        << "     --color-mode <0|1|2|3>   0=自动, 1=强制灰度, 2=伪彩LUT保色, 3=真彩\n";
}

// 兼容 Windows 中文路径与 Linux UTF-8 路径的图像读写（无损保留 8-bit/16-bit 与伪彩 RGB）
static cv::Mat imreadUnicodeUnchanged(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return {};
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<uchar> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    return cv::imdecode(buf, cv::IMREAD_UNCHANGED);
}

static bool imwriteUnicodePng(const fs::path& p, const cv::Mat& img) {
    std::vector<uchar> buf;
    if (!cv::imencode(".png", img, buf)) return false;
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return ofs.good();
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

static void writeDiagJson(const fs::path& diagPath, const wafer_sam::WaferPreprocessResult& res) {
    if (diagPath.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(diagPath.parent_path(), ec);
    }
    std::ofstream ofs(diagPath, std::ios::binary);
    if (!ofs.is_open()) return;

    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"status_code\": " << res.statusCode() << ",\n"
        << "  \"status_name\": \"" << wafer_sam::statusName(res.status) << "\",\n"
        << "  \"ok\": " << (res.ok() ? "true" : "false") << ",\n"
        << "  \"elapsed_ms\": " << res.totalTimeMs << ",\n"
        << "  \"quality_warning\": " << (res.qualityWarning ? "true" : "false") << ",\n"
        << "  \"bubble_area_px\": " << res.bubbleAreaPx << ",\n"
        << "  \"saturated_area_px\": " << res.saturatedAreaPx << ",\n"
        << "  \"target_noise_sigma\": " << res.targetNoiseSigma << ",\n"
        << "  \"resolved_topology\": " << static_cast<int>(res.resolvedTopology) << ",\n"
        << "  \"loop_closure_err_px\": " << res.loopClosureErrorPx << ",\n"
        << "  \"output_bit_depth\": " << res.outputBitDepth << ",\n"
        << "  \"output_channels\": " << res.outputChannels << ",\n"
        << "  \"resolved_order\": [";
    for (size_t i = 0; i < res.resolvedOrder.size(); ++i) {
        ofs << (i > 0 ? ", " : "") << res.resolvedOrder[i];
    }
    ofs << "],\n  \"stage1_shifts\": [";
    for (size_t i = 0; i < res.channelDiags.size(); ++i) {
        ofs << (i > 0 ? ", " : "") << res.channelDiags[i].backlashShiftX;
    }
    ofs << "],\n  \"stage2_offsets\": [";
    for (size_t i = 1; i < res.channelDiags.size(); ++i) {
        ofs << (i > 1 ? ", " : "") << "[" << res.channelDiags[i].overlapOffset.x
            << ", " << res.channelDiags[i].overlapOffset.y << "]";
    }
    ofs << "],\n  \"discovered_overlaps\": [";
    for (size_t i = 1; i < res.channelDiags.size(); ++i) {
        ofs << (i > 1 ? ", " : "") << res.channelDiags[i].discoveredOverlapPx;
    }
    ofs << "],\n  \"global_poses\": [";
    for (size_t i = 0; i < res.channelDiags.size(); ++i) {
        ofs << (i > 0 ? ", " : "") << "[" << res.channelDiags[i].globalPose.x
            << ", " << res.channelDiags[i].globalPose.y << "]";
    }
    ofs << "],\n  \"stage2_fallbacks\": [";
    for (size_t i = 1; i < res.channelDiags.size(); ++i) {
        ofs << (i > 1 ? ", " : "") << (res.channelDiags[i].usedFallbackOffset ? "true" : "false");
    }
    ofs << "],\n  \"ch_mean\": [";
    for (size_t i = 0; i < res.channelDiags.size(); ++i) {
        ofs << (i > 0 ? ", " : "") << res.channelDiags[i].postChannelMean;
    }
    ofs << "],\n  \"message\": \"" << jsonEscape(res.message) << "\"\n"
        << "}\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage(argv[0]);
        return 0;
    }

    std::string configPath;
    std::string outDir = "output";
    std::string diagJsonPath;
    std::vector<std::string> inputPaths;
    int overrideTopology = -1;
    int overrideDetectMode = -1;
    int overrideColorMode = -1;
    bool overrideAutoOverlap = false;
    bool overrideFullFov = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--init-config" && i + 1 < argc) {
            wafer_sam::WaferPreprocessConfig defaultCfg;
            defaultCfg.fallbackOffsets = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
            defaultCfg.fallbackGainBias = {{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
            std::string err;
            if (defaultCfg.saveToYaml(argv[++i], &err)) {
                std::cout << "已生成默认配置文件: " << argv[i] << "\n";
                return 0;
            }
            std::cerr << err << "\n";
            return 1;
        } else if (arg == "--config" && i + 1 < argc) {
            configPath = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            outDir = argv[++i];
        } else if (arg == "--diag-json" && i + 1 < argc) {
            diagJsonPath = argv[++i];
        } else if (arg == "--topology" && i + 1 < argc) {
            overrideTopology = std::stoi(argv[++i]);
        } else if (arg == "--detect-mode" && i + 1 < argc) {
            overrideDetectMode = std::stoi(argv[++i]);
        } else if (arg == "--color-mode" && i + 1 < argc) {
            overrideColorMode = std::stoi(argv[++i]);
        } else if (arg == "--auto-overlap") {
            overrideAutoOverlap = true;
        } else if (arg == "--full-fov") {
            overrideFullFov = true;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            inputPaths.push_back(arg);
        }
    }

    if (inputPaths.empty()) {
        std::cerr << "[ERROR] 未指定输入超声图像路径！\n";
        printUsage(argv[0]);
        return static_cast<int>(wafer_sam::PreprocessStatus::ERR_EMPTY_INPUT);
    }

    // 1. 加载配置
    wafer_sam::WaferPreprocessConfig cfg;
    if (!configPath.empty()) {
        std::string err;
        if (!cfg.loadFromYaml(configPath, &err)) {
            std::cerr << "[ERROR] " << err << "\n";
            if (!diagJsonPath.empty()) {
                wafer_sam::WaferPreprocessResult failRes;
                failRes.status = wafer_sam::PreprocessStatus::ERR_YAML_LOAD_FAILED;
                failRes.message = err;
                writeDiagJson(fs::path(diagJsonPath), failRes);
            }
            return static_cast<int>(wafer_sam::PreprocessStatus::ERR_YAML_LOAD_FAILED);
        }
        std::cout << "[INFO]  已加载 YAML 配置: " << configPath << "\n";
    } else {
        std::cout << "[INFO]  未指定 --config，使用内置默认预处理参数\n";
    }

    if (overrideTopology >= 0 && overrideTopology <= 3) {
        cfg.topology = static_cast<wafer_sam::ChannelTopology>(overrideTopology);
    }
    if (overrideDetectMode >= 0 && overrideDetectMode <= 2) {
        cfg.detectMode = static_cast<wafer_sam::DetectStitchMode>(overrideDetectMode);
    }
    if (overrideColorMode >= 0 && overrideColorMode <= 3) {
        cfg.colorMode = static_cast<wafer_sam::ColorProcessMode>(overrideColorMode);
    }
    if (overrideAutoOverlap) cfg.autoEstimateOverlap = true;
    if (overrideFullFov) {
        cfg.fullFovMode = true;
        cfg.activeGrayThreshold = 0.0;
        cfg.stage1ErodeWaferMask = false;
    }

    // 2. 读取输入超声 C-scan 图像（无损支持 8-bit / 16-bit / 伪彩 RGB）
    std::vector<cv::Mat> rawImages;
    rawImages.reserve(inputPaths.size());
    for (const auto& p : inputPaths) {
        cv::Mat img = imreadUnicodeUnchanged(fs::path(p));
        if (img.empty()) {
            std::cerr << "[ERROR] 无法读取图像文件: " << p << "\n";
            if (!diagJsonPath.empty()) {
                wafer_sam::WaferPreprocessResult failRes;
                failRes.status = wafer_sam::PreprocessStatus::ERR_EMPTY_INPUT;
                failRes.message = "无法读取图像文件: " + p;
                writeDiagJson(fs::path(diagJsonPath), failRes);
            }
            return static_cast<int>(wafer_sam::PreprocessStatus::ERR_EMPTY_INPUT);
        }
        rawImages.push_back(img);
    }

    // 3. 一键执行全链路预处理 + 物理熔断 + 质量门禁
    wafer_sam::WaferPreprocessResult res = wafer_sam::processWaferChannels(rawImages, cfg, consoleLogger);
    if (!diagJsonPath.empty()) {
        writeDiagJson(fs::path(diagJsonPath), res);
    }

    if (!res.ok()) {
        std::cerr << "[ERROR] 熔断拒判 [" << res.statusCode() << " "
                  << wafer_sam::statusName(res.status) << "]: " << res.message << "\n";
        return res.statusCode();
    }

    // 4. 保存结果图像（检测图、展示图、覆盖计数图，自动适配 8-bit/16-bit）
    std::error_code ec;
    fs::create_directories(outDir, ec);
    const fs::path outBase(outDir);
    if (res.outputBitDepth == 16) {
        imwriteUnicodePng(outBase / "wafer_detect_16bit.png",  res.detectImg);
        imwriteUnicodePng(outBase / "wafer_display_16bit.png", res.displayImg);
    } else {
        imwriteUnicodePng(outBase / "wafer_detect_8bit.png",  res.detectImg);
        imwriteUnicodePng(outBase / "wafer_display_8bit.png", res.displayImg);
    }
    if (rawImages.size() > 1 && !res.coverageMap.empty()) {
        cv::Mat covVis;
        res.coverageMap.convertTo(covVis, CV_8UC1, 63.0);
        if (rawImages.size() <= 4 && res.resolvedTopology != wafer_sam::ChannelTopology::GRID_2X2) {
            res.coverageMap.convertTo(covVis, CV_8UC1, 127.0);
        }
        imwriteUnicodePng(outBase / "wafer_coverage_map.png", covVis);
    }

    std::cout << "[INFO]  状态=[" << res.statusCode() << " " << wafer_sam::statusName(res.status)
              << "] 结果已保存至目录: " << fs::absolute(outBase).string() << "\n";
    return 0;
}
