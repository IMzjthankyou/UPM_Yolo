# waferYolo_ 桥接二期升级说明：pybind11 (`.pyd`) 与 C++ 软阈值防过冲改造接口预留

> **当前一期边界（严格遵守）**：一期不修改 `waferYolo_preprocess_v2.5/` 内任何 C++ 源码，通过 `WaferPreprocessCLIBridge` 黑盒调用只读副本 `wafer_preprocess_cli.exe` 完成像素级同源。本文档为二期性能与算法升级预留无缝替换接口，确保 Day 1–5 上层代码零改动切换。

---

## 一、从 CLI 黑盒无缝升级到 `pybind11`（`.pyd`）内存零落盘直调

### 1. 为什么要升级
- 一期每次预处理需要起一次子进程并经临时 PNG 编解码落盘（单张 1280×1280 约 130–200 ms，其中进程启动与磁盘 PNG 读写占 ~30%）。
- 升级为 `pybind11` 编译出的 `waferYolo_preprocess_ext.pyd`（或在过渡期通过 `ctypes` 直接挂载已编好的纯 C ABI 动态库 `wafer_preprocess_dll.dll`）后，NumPy 图像数组可零拷贝直传 C++ 内存，端到端吞吐可提升 **2×–4×**，且支持在 DataLoader / 产线实时推流中毫秒级调用。

### 2. Python 侧统一协议（已在 `waferYolo_preprocess_bridge.py` 预留）
一期已抽象 `WaferPreprocessBackend` Protocol，二期只需新增 `WaferPreprocessPybindBackend` 实现相同方法签名即可热插拔替换：

```python
class WaferPreprocessPybindBackend:
    """二期 pybind11 (.pyd) 后端，与 WaferPreprocessCLIBridge 共享接口契约。"""

    def __init__(self, yaml_path: Path) -> None:
        import waferYolo_preprocess_ext as ext  # 二期编译产物 (.pyd)
        self._ext = ext
        self.yaml_path = Path(yaml_path).resolve()
        self.preprocess_yaml_sha256 = compute_file_sha256(self.yaml_path)

    def run_single_array(self, raw_u8: np.ndarray, full_fov: bool = False) -> tuple[np.ndarray, dict]:
        # 直接传入 C-contiguous uint8 numpy 数组，强制只返回 detect_img（不返回羽化 display_img）
        detect_u8, diag_dict = self._ext.process_single_u8(raw_u8, str(self.yaml_path), full_fov)
        return detect_u8, diag_dict

    def run_channels_arrays(self, ch_list: list[np.ndarray], detect_mode: int = 0) -> tuple[np.ndarray, dict]:
        detect_u8, diag_dict = self._ext.process_channels_u8(ch_list, str(self.yaml_path), detect_mode)
        return detect_u8, diag_dict
```

### 3. C++ `pybind11` 绑定层参考骨架（二期独立新建 `pybind_wrapper.cpp`，零侵入原核心库）
基于 `waferYolo_preprocess_v2.5/include/wafer_preprocess.hpp`（或零 OpenCV 依赖的 `wafer_preprocess_c_api.h` 中的 `wsp_process_channels` + `wsp_result_get_detect_image`）：

```cpp
// 二期独立文件：pybind_wrapper.cpp（链接静态库 wafer_preprocess 或动态库 wafer_preprocess_dll）
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "wafer_preprocess.hpp"

namespace py = pybind11;

static py::tuple process_single_u8(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> raw,
    const std::string& yaml_path,
    bool full_fov)
{
    auto buf = raw.request();
    cv::Mat inMat(static_cast<int>(buf.shape[0]), static_cast<int>(buf.shape[1]), CV_8UC1, buf.ptr);

    wafer_sam::WaferPreprocessConfig cfg;
    std::string err;
    if (!cfg.loadFromYaml(yaml_path, &err)) {
        throw std::runtime_error("YAML load failed: " + err);
    }
    if (full_fov) cfg.fullFovMode = true;

    auto res = wafer_sam::processSingleWaferImage(inMat, cfg, nullptr);
    if (!res.ok()) {
        throw std::runtime_error("Preprocess fuse [" + std::to_string(res.statusCode()) + "]: " + res.message);
    }

    // 强制只导出 res.detectImg（严禁导出羽化 displayImg）
    py::array_t<uint8_t> out({res.detectImg.rows, res.detectImg.cols});
    std::memcpy(out.mutable_data(), res.detectImg.data, res.detectImg.total());

    py::dict diag;
    diag["status_code"] = res.statusCode();
    diag["status_name"] = wafer_sam::statusName(res.status);
    diag["elapsed_ms"]  = res.totalTimeMs;
    return py::make_tuple(out, diag);
}
```

> **过渡方案提示**：`waferYolo_preprocess_v2.5/build/wafer_preprocess_dll.dll` 已提供纯 C ABI v2 接口（`wsp_process_channels`、`wsp_result_get_detect_image`、`wsp_result_destroy`），二期亦可先用 Python 标准库 `ctypes` 直接封装，无需额外配置 C++ 编译器。

---

## 二、C++ Stage 5 软阈值防过冲 USM 改造预留（保护 50% 过渡带与弱微空洞）

### 1. 当前 `v2.5` 只读实现现状（`src/wafer_preprocess.cpp:3345-3357`）
当前版本在 `sharpenUltrasonicImageFloat` 中采用分段线性软阈值 + 3×3 局部极值硬截断：
- 高频分量：`hf = d - blurred`
- 分段软阈值：若 `|hf| > usmThreshold`，则 `mag = |hf| - usmThreshold`，否则 `0`
- 局部防过冲：`s = clamp(d ± usmAmount * mag, localMin - usmOvershootMargin, localMax + usmOvershootMargin)`

### 2. 二期针对 YOLO-Seg 面积定量的升级建议
1. **平滑软膝盖（Smooth Soft-Knee）替代硬拐点**：
   - 在 `|hf| ≈ usmThreshold` 处使用平滑权重 `w = hf^2 / (hf^2 + usmThreshold^2)` 或 Huber 过渡，消除微小弱空洞（+15~+22 gray）边缘一阶导数不连续带来的锯齿阶梯。
2. **双侧对称 50% 半高宽锚定护栏**：
   - 现有 `localMin / localMax` 使用 3×3 形态学极值，在斜坡宽度 > 3 px 时可能引入微弱非对称压缩；二期可按 `focalSpotRadiusPx` 自适应极值窗半径，并约束过冲裕量 `usmOvershootMargin = 0.0` 且正负半高对称增益，确保空洞面积定量误差 `< 1%`。
3. **YAML 版本指纹联动要求**：
   - 任何时候修改 C++ Stage 5 公式或调整 `wafer_preprocess.yaml` 中的 `usmAmount` / `usmThreshold` / `bilateralSigmaColor`：
     - 必须在 YAML 中新增或更新 `stage5SoftKneeMode` 字段（YAML 的 `SHA-256` 将自动变化）；
     - 下游 `waferYolo_model_meta.json` 会因指纹不匹配自动触发熔断，提醒工程师重新过桥接生成同源数据集并微调/重训 YOLO-Seg 模型，彻底杜绝“预处理悄悄改版导致线上面积漂移”的隐性事故。
