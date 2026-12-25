#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef WSP_BUILD_DLL
    #define WSP_API __declspec(dllexport)
  #else
    #define WSP_API __declspec(dllimport)
  #endif
#else
  #define WSP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// wafer_cscan_preprocess V2.5 纯 C ABI (.dll/.so) 导出接口
// 特性：零 OpenCV 头文件依赖、零 STL 跨界传递，完整对齐 4 位数分段熔断/质量告警码！
// ============================================================================
#define WSP_C_ABI_VERSION 2
#define WSP_MAX_CHANNELS  16

typedef enum WspStatusCode {
    WSP_OK                        = 0,     // 正常通过 (WAFER_OK)
    WSP_ERR_NULL_POINTER          = 1000,  // 入口安检：传入空指针
    WSP_ERR_EMPTY_INPUT           = 1001,  // 入口安检：输入为空
    WSP_ERR_INVALID_TYPE_OR_SIZE  = 1002,  // 入口安检：图像位深/通道/尺寸不合法
    WSP_ERR_YAML_LOAD_FAILED      = 1003,  // 入口安检：YAML 加载失败
    WSP_ERR_INVALID_CONFIG        = 1004,  // 入口安检：参数越界
    WSP_ERR_EMPTY_OR_SATURATED    = 2001,  // 物理熔断：全黑空扫、全白饱和或死通道
    WSP_ERR_ROW_ALIGN_OVERFLOW    = 2002,  // 物理熔断：奇偶行错位超出机械物理上限
    WSP_ERR_STITCH_LOW_CONFIDENCE = 2003,  // 物理熔断：所有相邻通道对配准全部失锁
    WSP_ERR_CHANNEL_SNR_CRITICAL  = 2004,  // 物理熔断：单通道信噪比跌破红线
    WSP_WARN_NEED_REVIEW          = 3001,  // 质量告警：检出晶圆内部封闭气泡或强反光饱和，建议人工复判
    WSP_WARN_FALLBACK_USED        = 3002,  // 业务预警：局部通道配准/归一化回退静态标定
    WSP_ERR_INTERNAL              = 9001   // 内部异常捕获
} WspStatusCode;

typedef struct WspImageView {
    const uint8_t* data;
    int width;
    int height;
    int stride;      // 行字节步长 (必须 >= width * channels * (bit_depth / 8))
    int bit_depth;   // 支持 8 (CV_8U) 或 16 (CV_16U)
    int channels;    // 1(灰度) / 3(BGR) / 4(BGRA)
} WspImageView;

typedef struct WspChannelDiag {
    int channel_idx;
    double backlash_shift_x;
    double backlash_response;
    int backlash_valid_blocks;
    int backlash_skipped;
    int backlash_guardrail_tripped; // 1=Stage 1 护栏触发(全部有效块响应不足或越界!)
    int backlash_overflow_detected; // 1=明确测得越界错位 > maxBacklashPx + tol (触发 2002!)
    double overlap_dx;
    double overlap_dy;
    double match_confidence;
    double match_peak_margin;
    int valid_sub_blocks;
    double estimated_tilt_deg;
    double tilt_fit_rms_px;
    double applied_de_tilt_deg;
    int used_coarse_match;
    int used_fallback_offset;
    double norm_gain;
    double norm_bias;
    double shading_slope;
    double shading_intercept;
    int used_fallback_norm;
    double signal_median_gray;
    double noise_sigma_fine_before;
    double noise_sigma_coarse_before;
    double coarseness_before;
    double noise_sigma_before;
    double noise_sigma_after;
    double snr_db_before;
    double snr_db_after;
    int noise_eq_passes;
    double noise_eq_blend_alpha;
    int noise_eq_applied;
    double post_channel_mean;
} WspChannelDiag;

typedef struct WspResultSummary {
    int status_code;           // WspStatusCode (0 / 1xxx / 2xxx / 3xxx / 9001)
    int channel_count;
    int out_width;
    int out_height;
    double step_x_um;
    double step_y_um;
    double target_noise_sigma;
    double total_time_ms;
    int any_guardrail_tripped; // 1=触发任一物理熔断(2xxx)、质量告警(3001)或静态回退(3002)
    int is_hard_fuse_rejected; // 1=触发 1xxx/2xxx/9001 硬熔断拒判(无有效输出图!)
    int quality_warning;       // 1=检出晶圆内部封闭死黑气泡或强反光饱和区 (3001)
    int bubble_area_px;        // 检出的晶圆内部封闭气泡总像素面积
    int saturated_area_px;     // 检出的强反光饱和总像素面积
    char message[256];
} WspResultSummary;

typedef void* WspResultHandle;

WSP_API int wsp_get_abi_version(void);
WSP_API const char* wsp_status_name(int status_code);

// 仅做 YAML 加载与参数范围安检（返回 WSP_OK 或 WSP_ERR_INVALID_CONFIG，零崩溃）
WSP_API int wsp_validate_yaml_file(const char* yaml_path, char* err_buf, int err_buf_len);

// 执行单路或多路（如 4 探头 Y 轴）V2.5 全链路预处理，返回托管结果句柄（用完调 wsp_result_destroy 释放）
WSP_API int wsp_process_channels(const WspImageView* in_channels,
                                 int channel_count,
                                 const char* yaml_path,
                                 WspResultHandle* out_handle,
                                 WspResultSummary* out_summary);

// 零拷贝只读访问三联输出图（生命周期绑定到 handle，调用 wsp_result_destroy 前有效）
WSP_API int wsp_result_get_detect_image(WspResultHandle handle, WspImageView* out_view);
WSP_API int wsp_result_get_display_image(WspResultHandle handle, WspImageView* out_view);
WSP_API int wsp_result_get_coverage_map(WspResultHandle handle, WspImageView* out_view);
WSP_API int wsp_result_get_channel_diag(WspResultHandle handle, int channel_idx, WspChannelDiag* out_diag);

// V2.6 扩展查询（100% 向后兼容原 C-ABI 结构体布局）：查询 2D 全局位姿、拓扑、闭环误差与输出格式
WSP_API int wsp_result_get_channel_pose(WspResultHandle handle, int channel_idx, double* out_x, double* out_y);
WSP_API int wsp_result_get_topology_info(WspResultHandle handle,
                                         int* out_topology,
                                         double* out_loop_err_px,
                                         int* out_bit_depth,
                                         int* out_channels);

WSP_API void wsp_result_destroy(WspResultHandle handle);

#ifdef __cplusplus
}  // extern "C"
#endif
