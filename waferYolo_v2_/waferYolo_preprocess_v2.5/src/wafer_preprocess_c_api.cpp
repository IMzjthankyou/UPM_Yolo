#define WSP_BUILD_DLL
#include "wafer_preprocess_c_api.h"
#include "wafer_preprocess.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct WspResultBox {
    wafer_sam::WaferPreprocessResult res;
    double step_x_um = 10.0;
    double step_y_um = 10.0;
};

void WriteCStr(char* dst, int dst_len, const std::string& s) {
    if (!dst || dst_len <= 0) return;
    std::snprintf(dst, static_cast<size_t>(dst_len), "%s", s.c_str());
}

int FillViewFromMat(const cv::Mat& m, WspImageView* out_view) {
    if (!out_view) return WSP_ERR_NULL_POINTER;
    std::memset(out_view, 0, sizeof(*out_view));
    if (m.empty() || (m.depth() != CV_8U && m.depth() != CV_16U)) return WSP_ERR_EMPTY_INPUT;
    out_view->data = m.data;
    out_view->width = m.cols;
    out_view->height = m.rows;
    out_view->stride = static_cast<int>(m.step);
    out_view->bit_depth = (m.depth() == CV_16U) ? 16 : 8;
    out_view->channels = m.channels();
    return WSP_OK;
}

}  // namespace

extern "C" {

WSP_API int wsp_get_abi_version(void) {
    return WSP_C_ABI_VERSION;
}

WSP_API const char* wsp_status_name(int status_code) {
    if (status_code == WSP_ERR_NULL_POINTER) return "WSP_ERR_NULL_POINTER";
    return wafer_sam::statusName(static_cast<wafer_sam::PreprocessStatus>(status_code));
}

WSP_API int wsp_validate_yaml_file(const char* yaml_path, char* err_buf, int err_buf_len) {
    if (!yaml_path || std::strlen(yaml_path) == 0) {
        WriteCStr(err_buf, err_buf_len, "[V2.5 C-API安检] yaml_path 为空");
        return WSP_ERR_INVALID_CONFIG;
    }
    wafer_sam::WaferPreprocessConfig cfg;
    std::string err;
    if (!cfg.loadFromYaml(yaml_path, &err)) {
        WriteCStr(err_buf, err_buf_len, err);
        return WSP_ERR_INVALID_CONFIG;
    }
    WriteCStr(err_buf, err_buf_len, "V2.5 YAML 配置安检通过");
    return WSP_OK;
}

WSP_API int wsp_process_channels(const WspImageView* in_channels,
                                 int channel_count,
                                 const char* yaml_path,
                                 WspResultHandle* out_handle,
                                 WspResultSummary* out_summary) {
    if (out_handle) *out_handle = nullptr;
    if (out_summary) std::memset(out_summary, 0, sizeof(*out_summary));

    if (!in_channels || !out_handle || !out_summary) {
        if (out_summary) {
            out_summary->status_code = WSP_ERR_NULL_POINTER;
            out_summary->is_hard_fuse_rejected = 1;
            WriteCStr(out_summary->message, sizeof(out_summary->message), "[V2.5 C-API安检] 传入空指针");
        }
        return WSP_ERR_NULL_POINTER;
    }
    if (channel_count <= 0 || channel_count > WSP_MAX_CHANNELS) {
        out_summary->status_code = WSP_ERR_EMPTY_INPUT;
        out_summary->is_hard_fuse_rejected = 1;
        WriteCStr(out_summary->message, sizeof(out_summary->message), "[V2.5 C-API安检] 通道数必须在 [1, 16]");
        return WSP_ERR_EMPTY_INPUT;
    }

    wafer_sam::WaferPreprocessConfig cfg;
    if (yaml_path && std::strlen(yaml_path) > 0) {
        std::string err;
        if (!cfg.loadFromYaml(yaml_path, &err)) {
            out_summary->status_code = WSP_ERR_INVALID_CONFIG;
            out_summary->is_hard_fuse_rejected = 1;
            WriteCStr(out_summary->message, sizeof(out_summary->message), err);
            return WSP_ERR_INVALID_CONFIG;
        }
    }

    std::vector<cv::Mat> mats;
    mats.reserve(static_cast<size_t>(channel_count));
    for (int i = 0; i < channel_count; ++i) {
        const auto& v = in_channels[i];
        const int bytes_per_sample = (v.bit_depth == 16) ? 2 : 1;
        if (!v.data || v.width < 16 || v.height < 16 ||
            (v.bit_depth != 8 && v.bit_depth != 16) ||
            (v.channels != 1 && v.channels != 3 && v.channels != 4) ||
            v.stride < v.width * v.channels * bytes_per_sample) {
            out_summary->status_code = WSP_ERR_INVALID_TYPE_OR_SIZE;
            out_summary->is_hard_fuse_rejected = 1;
            WriteCStr(out_summary->message, sizeof(out_summary->message),
                      "[V2.6 C-API安检] 通道 " + std::to_string(i) + " 图像格式/位深(8或16)/stride 非法");
            return WSP_ERR_INVALID_TYPE_OR_SIZE;
        }
        int cv_type = 0;
        if (v.bit_depth == 16) {
            cv_type = (v.channels == 1) ? CV_16UC1 : ((v.channels == 3) ? CV_16UC3 : CV_16UC4);
        } else {
            cv_type = (v.channels == 1) ? CV_8UC1 : ((v.channels == 3) ? CV_8UC3 : CV_8UC4);
        }
        cv::Mat wrapped(v.height, v.width, cv_type, const_cast<uint8_t*>(v.data), static_cast<size_t>(v.stride));
        mats.push_back(wrapped);
    }

    auto* box = new WspResultBox();
    box->step_x_um = cfg.stepX_um;
    box->step_y_um = cfg.stepY_um;
    box->res = wafer_sam::processWaferChannels(mats, cfg, nullptr);

    const int rc = box->res.statusCode();
    out_summary->status_code = rc;
    out_summary->channel_count = static_cast<int>(box->res.channelDiags.size());
    out_summary->out_width = box->res.detectImg.cols;
    out_summary->out_height = box->res.detectImg.rows;
    out_summary->step_x_um = cfg.stepX_um;
    out_summary->step_y_um = cfg.stepY_um;
    out_summary->target_noise_sigma = box->res.targetNoiseSigma;
    out_summary->total_time_ms = box->res.totalTimeMs;
    out_summary->is_hard_fuse_rejected = box->res.ok() ? 0 : 1;
    out_summary->quality_warning = box->res.qualityWarning ? 1 : 0;
    out_summary->bubble_area_px = box->res.bubbleAreaPx;
    out_summary->saturated_area_px = box->res.saturatedAreaPx;
    out_summary->any_guardrail_tripped = (rc != WSP_OK) ? 1 : 0;
    WriteCStr(out_summary->message, sizeof(out_summary->message), box->res.message);

    // 即使触发硬熔断 (2001~2004)，仍保留诊断句柄供调用方读取 channelDiags（检测图为空视图）
    *out_handle = reinterpret_cast<WspResultHandle>(box);
    return rc;
}

WSP_API int wsp_result_get_detect_image(WspResultHandle handle, WspImageView* out_view) {
    if (!handle) return WSP_ERR_NULL_POINTER;
    return FillViewFromMat(reinterpret_cast<WspResultBox*>(handle)->res.detectImg, out_view);
}

WSP_API int wsp_result_get_display_image(WspResultHandle handle, WspImageView* out_view) {
    if (!handle) return WSP_ERR_NULL_POINTER;
    return FillViewFromMat(reinterpret_cast<WspResultBox*>(handle)->res.displayImg, out_view);
}

WSP_API int wsp_result_get_coverage_map(WspResultHandle handle, WspImageView* out_view) {
    if (!handle) return WSP_ERR_NULL_POINTER;
    return FillViewFromMat(reinterpret_cast<WspResultBox*>(handle)->res.coverageMap, out_view);
}

WSP_API int wsp_result_get_channel_diag(WspResultHandle handle, int channel_idx, WspChannelDiag* out_diag) {
    if (!handle || !out_diag) return WSP_ERR_NULL_POINTER;
    auto* box = reinterpret_cast<WspResultBox*>(handle);
    if (channel_idx < 0 || channel_idx >= static_cast<int>(box->res.channelDiags.size())) {
        return WSP_ERR_INVALID_TYPE_OR_SIZE;
    }
    const auto& d = box->res.channelDiags[static_cast<size_t>(channel_idx)];
    std::memset(out_diag, 0, sizeof(*out_diag));
    out_diag->channel_idx = d.channelIdx;
    out_diag->backlash_shift_x = d.backlashShiftX;
    out_diag->backlash_response = d.backlashResponse;
    out_diag->backlash_valid_blocks = d.backlashValidBlocks;
    out_diag->backlash_skipped = d.backlashSkipped ? 1 : 0;
    out_diag->backlash_guardrail_tripped = d.backlashGuardrailTripped ? 1 : 0;
    out_diag->backlash_overflow_detected = d.backlashOverflowDetected ? 1 : 0;
    out_diag->overlap_dx = d.overlapOffset.x;
    out_diag->overlap_dy = d.overlapOffset.y;
    out_diag->match_confidence = d.matchConfidence;
    out_diag->match_peak_margin = d.matchPeakMargin;
    out_diag->valid_sub_blocks = d.validSubBlocks;
    out_diag->estimated_tilt_deg = d.estimatedTiltDeg;
    out_diag->tilt_fit_rms_px = d.tiltFitRmsPx;
    out_diag->applied_de_tilt_deg = d.appliedDeTiltDeg;
    out_diag->used_coarse_match = d.usedCoarseMatch ? 1 : 0;
    out_diag->used_fallback_offset = d.usedFallbackOffset ? 1 : 0;
    out_diag->norm_gain = d.normGain;
    out_diag->norm_bias = d.normBias;
    out_diag->shading_slope = d.shadingSlope;
    out_diag->shading_intercept = d.shadingIntercept;
    out_diag->used_fallback_norm = d.usedFallbackNorm ? 1 : 0;
    out_diag->signal_median_gray = d.signalMedianGray;
    out_diag->noise_sigma_fine_before = d.noiseSigmaFineBefore;
    out_diag->noise_sigma_coarse_before = d.noiseSigmaCoarseBefore;
    out_diag->coarseness_before = d.coarsenessBefore;
    out_diag->noise_sigma_before = d.noiseSigmaBefore;
    out_diag->noise_sigma_after = d.noiseSigmaAfter;
    out_diag->snr_db_before = d.snrDbBefore;
    out_diag->snr_db_after = d.snrDbAfter;
    out_diag->noise_eq_passes = d.noiseEqPasses;
    out_diag->noise_eq_blend_alpha = d.noiseEqBlendAlpha;
    out_diag->noise_eq_applied = d.noiseEqApplied ? 1 : 0;
    out_diag->post_channel_mean = d.postChannelMean;
    return WSP_OK;
}

WSP_API int wsp_result_get_channel_pose(WspResultHandle handle, int channel_idx, double* out_x, double* out_y) {
    if (!handle || !out_x || !out_y) return WSP_ERR_NULL_POINTER;
    auto* box = reinterpret_cast<WspResultBox*>(handle);
    if (channel_idx < 0 || channel_idx >= static_cast<int>(box->res.channelDiags.size())) {
        return WSP_ERR_INVALID_TYPE_OR_SIZE;
    }
    const auto& pose = box->res.channelDiags[static_cast<size_t>(channel_idx)].globalPose;
    *out_x = pose.x;
    *out_y = pose.y;
    return WSP_OK;
}

WSP_API int wsp_result_get_topology_info(WspResultHandle handle,
                                         int* out_topology,
                                         double* out_loop_err_px,
                                         int* out_bit_depth,
                                         int* out_channels) {
    if (!handle) return WSP_ERR_NULL_POINTER;
    auto* box = reinterpret_cast<WspResultBox*>(handle);
    if (out_topology)    *out_topology    = static_cast<int>(box->res.resolvedTopology);
    if (out_loop_err_px) *out_loop_err_px = box->res.loopClosureErrorPx;
    if (out_bit_depth)   *out_bit_depth   = box->res.outputBitDepth;
    if (out_channels)    *out_channels    = box->res.outputChannels;
    return WSP_OK;
}

WSP_API void wsp_result_destroy(WspResultHandle handle) {
    delete reinterpret_cast<WspResultBox*>(handle);
}

}  // extern "C"
