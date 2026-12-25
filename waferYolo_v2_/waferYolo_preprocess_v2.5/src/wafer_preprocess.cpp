#include "wafer_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace wafer_sam {

namespace {

// 内部日志分发辅助函数
void emitLog(const LogCallback& cb, LogLevel level, const std::string& msg) {
    if (cb) {
        cb(level, msg);
    }
}

inline bool isFullFovConfig(const WaferPreprocessConfig& cfg) {
    return cfg.fullFovMode || cfg.activeGrayThreshold <= 0.0;
}

inline float effectiveActiveThreshold(const WaferPreprocessConfig& cfg) {
    return isFullFovConfig(cfg) ? -1.0f : static_cast<float>(cfg.activeGrayThreshold);
}

// 原地截断 CV_32FC1 或 CV_32FC3 浮点矩阵到 [lo, hi]
void clampFloatInPlace(cv::Mat& mat, float lo, float hi) {
    CV_Assert(mat.depth() == CV_32F);
    const int totalCols = mat.cols * mat.channels();
    for (int r = 0; r < mat.rows; ++r) {
        float* ptr = mat.ptr<float>(r);
        for (int c = 0; c < totalCols; ++c) {
            ptr[c] = std::clamp(ptr[c], lo, hi);
        }
    }
}

// 检测 3/4 通道图像是否真的包含色彩差异（区分真实伪彩图与存成 3 通道的灰度图）
bool detectHasChroma(const cv::Mat& src) {
    if (src.empty() || src.channels() < 3) return false;
    const int ch = src.channels();
    const int stepR = std::max(1, src.rows / 64);
    const int stepC = std::max(1, src.cols / 64);
    if (src.depth() == CV_8U) {
        for (int r = 0; r < src.rows; r += stepR) {
            const uchar* p = src.ptr<uchar>(r);
            for (int c = 0; c < src.cols; c += stepC) {
                const int b = p[c * ch + 0];
                const int g = p[c * ch + 1];
                const int rr = p[c * ch + 2];
                if (std::abs(b - g) > 2 || std::abs(g - rr) > 2 || std::abs(b - rr) > 2) return true;
            }
        }
    } else if (src.depth() == CV_16U) {
        for (int r = 0; r < src.rows; r += stepR) {
            const uint16_t* p = src.ptr<uint16_t>(r);
            for (int c = 0; c < src.cols; c += stepC) {
                const int b = p[c * ch + 0];
                const int g = p[c * ch + 1];
                const int rr = p[c * ch + 2];
                if (std::abs(b - g) > 32 || std::abs(g - rr) > 32 || std::abs(b - rr) > 32) return true;
            }
        }
    } else if (src.depth() == CV_32F) {
        for (int r = 0; r < src.rows; r += stepR) {
            const float* p = src.ptr<float>(r);
            for (int c = 0; c < src.cols; c += stepC) {
                const float b = p[c * ch + 0];
                const float g = p[c * ch + 1];
                const float rr = p[c * ch + 2];
                if (std::abs(b - g) > 2.0f || std::abs(g - rr) > 2.0f || std::abs(b - rr) > 2.0f) return true;
            }
        }
    }
    return false;
}

// 将 3/4 通道输入图安全转为归一化 [0, 255] 的 CV_32FC3 (BGR)
bool convertInputToFloatColor3(const cv::Mat& src, cv::Mat& dstFloat3, double input16BitMaxValue) {
    if (src.empty() || (src.channels() != 3 && src.channels() != 4)) return false;
    cv::Mat bgr;
    if (src.channels() == 3) {
        bgr = src;
    } else {
        cv::cvtColor(src, bgr, cv::COLOR_BGRA2BGR);
    }
    if (bgr.depth() == CV_8U) {
        bgr.convertTo(dstFloat3, CV_32FC3);
        return true;
    } else if (bgr.depth() == CV_16U) {
        const double scale = 255.0 / std::max(255.0, input16BitMaxValue);
        bgr.convertTo(dstFloat3, CV_32FC3, scale);
        clampFloatInPlace(dstFloat3, 0.0f, 255.0f);
        return true;
    } else if (bgr.depth() == CV_32F) {
        dstFloat3 = bgr.clone();
        return true;
    }
    return false;
}

// 从 CV_32FC3 生成用于伪彩 C-Scan 配准的引导能量图（保色同时确保纯红/纯蓝双极性相位均高响应）
cv::Mat computePseudoColorGuidanceFloat(const cv::Mat& bgrFloat) {
    CV_Assert(bgrFloat.type() == CV_32FC3);
    cv::Mat out(bgrFloat.rows, bgrFloat.cols, CV_32FC1);
    for (int r = 0; r < bgrFloat.rows; ++r) {
        const cv::Vec3f* p = bgrFloat.ptr<cv::Vec3f>(r);
        float* q = out.ptr<float>(r);
        for (int c = 0; c < bgrFloat.cols; ++c) {
            const float b = p[c][0], g = p[c][1], rr = p[c][2];
            // 结合标准亮度与最大通道能量，确保红/蓝强回波绝不因低 luma 系数而被误判为黑底
            const float luma = 0.114f * b + 0.587f * g + 0.299f * rr;
            const float maxC = std::max({b, g, rr});
            q[c] = 0.5f * (luma + maxC);
        }
    }
    return out;
}

// Di Zenzo 多通道颜色张量梯度幅值（解决等亮度伪彩跳变如红->蓝/青->黄在灰度图上梯度消失的问题）
cv::Mat computeColorTensorGradMag(const cv::Mat& bgrFloat, int blurK, double blurSig) {
    CV_Assert(bgrFloat.type() == CV_32FC3);
    cv::Mat sm;
    if (blurK >= 3) {
        cv::GaussianBlur(bgrFloat, sm, cv::Size(blurK, blurK), blurSig);
    } else {
        sm = bgrFloat;
    }
    std::vector<cv::Mat> planes;
    cv::split(sm, planes);
    cv::Mat sumSq = cv::Mat::zeros(bgrFloat.size(), CV_32FC1);
    for (int ch = 0; ch < 3; ++ch) {
        cv::Mat gx, gy;
        cv::Sobel(planes[ch], gx, CV_32F, 1, 0, 3);
        cv::Sobel(planes[ch], gy, CV_32F, 0, 1, 3);
        cv::accumulateSquare(gx, sumSq);
        cv::accumulateSquare(gy, sumSq);
    }
    cv::Mat mag;
    cv::sqrt(sumSq, mag);
    return mag;
}

// 1D 逐行相干累加 Welch-SCOT 互功率谱亚像素水平位移估计（物理严格约束 dy=0，快 4x 且抑制高频电子白噪）
// 支持单通道或多平面（伪彩 BGR 联合相干累加）
bool welch1DHorizontalShift(
    const std::vector<cv::Mat>& oddGradPlanes,
    const std::vector<cv::Mat>& evenGradPlanes,
    double& outShiftX,
    double& outResponse)
{
    outShiftX = 0.0;
    outResponse = 0.0;
    if (oddGradPlanes.empty() || oddGradPlanes.size() != evenGradPlanes.size()) return false;
    const int R = oddGradPlanes[0].rows;
    const int W = oddGradPlanes[0].cols;
    if (R < 2 || W < 16) return false;

    // 适度零填充防大错位 (+60px) 环形混叠
    const int padExtra = std::min(W / 2, 96);
    const int dftW = cv::getOptimalDFTSize(W + padExtra);

    // 预计算 1D Hann 窗
    std::vector<float> hann(W);
    const double invWm1 = 2.0 * CV_PI / std::max(1, W - 1);
    for (int c = 0; c < W; ++c) {
        hann[c] = static_cast<float>(0.5 * (1.0 - std::cos(invWm1 * c)));
    }

    // 跨所有行与所有颜色平面相干累加互功率谱 Phi[k] 及自功率谱 Ee[k], Eo[k]
    std::vector<double> phiRe(dftW, 0.0), phiIm(dftW, 0.0);
    std::vector<double> engE(dftW, 0.0),  engO(dftW, 0.0);

    cv::Mat padE(R, dftW, CV_32FC1);
    cv::Mat padO(R, dftW, CV_32FC1);
    cv::Mat Fe, Fo;

    for (size_t p = 0; p < oddGradPlanes.size(); ++p) {
        const cv::Mat& oMat = oddGradPlanes[p];
        const cv::Mat& eMat = evenGradPlanes[p];
        if (oMat.rows != R || oMat.cols != W || eMat.rows != R || eMat.cols != W) continue;

        padE.setTo(0.0f);
        padO.setTo(0.0f);
        for (int r = 0; r < R; ++r) {
            const float* pe = eMat.ptr<float>(r);
            const float* po = oMat.ptr<float>(r);
            float* de = padE.ptr<float>(r);
            float* do_ = padO.ptr<float>(r);
            for (int c = 0; c < W; ++c) {
                const float w = hann[c];
                de[c]  = pe[c] * w;
                do_[c] = po[c] * w;
            }
        }

        cv::dft(padE, Fe, cv::DFT_ROWS | cv::DFT_COMPLEX_OUTPUT);
        cv::dft(padO, Fo, cv::DFT_ROWS | cv::DFT_COMPLEX_OUTPUT);

        for (int r = 0; r < R; ++r) {
            const cv::Vec2f* feRow = Fe.ptr<cv::Vec2f>(r);
            const cv::Vec2f* foRow = Fo.ptr<cv::Vec2f>(r);
            for (int k = 0; k < dftW; ++k) {
                const double er = feRow[k][0], ei = feRow[k][1];
                const double or_ = foRow[k][0], oi = foRow[k][1];
                // Fe * conj(Fo) = (er + j*ei)(or - j*oi) = (er*or + ei*oi) + j*(ei*or - er*oi)
                phiRe[k] += er * or_ + ei * oi;
                phiIm[k] += ei * or_ - er * oi;
                engE[k]  += er * er + ei * ei;
                engO[k]  += or_ * or_ + oi * oi;
            }
        }
    }

    double totalEnergy = 0.0;
    for (int k = 1; k < dftW; ++k) totalEnergy += std::sqrt(engE[k] * engO[k]);
    if (totalEnergy < 1e-6) return false;
    const double eps = 1e-6 * (totalEnergy / std::max(1, dftW));

    // SCOT (Smoothed Coherence Transform) 归一化：在信号频段实现完美相位白化，在纯噪声频段自动衰减
    cv::Mat scotSpec(1, dftW, CV_64FC2);
    cv::Vec2d* sp = scotSpec.ptr<cv::Vec2d>(0);
    sp[0] = cv::Vec2d(0.0, 0.0); // 置零 DC
    for (int k = 1; k < dftW; ++k) {
        const double denom = std::sqrt(engE[k] * engO[k]) + eps;
        sp[k][0] = phiRe[k] / denom;
        sp[k][1] = phiIm[k] / denom;
    }

    cv::Mat corr1D;
    cv::idft(scotSpec, corr1D, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    const double* corr = corr1D.ptr<double>(0);

    // 限制最大物理可搜索错位至 ±(W/2 - 2) 以内，避免零填充端边缘效应
    const int maxLag = std::min(dftW / 2 - 1, std::max(16, W / 2 - 2));
    int bestLag = 0;
    double bestVal = -1e9;
    for (int lag = -maxLag; lag <= maxLag; ++lag) {
        const int idx = (lag >= 0) ? lag : (dftW + lag);
        if (corr[idx] > bestVal) {
            bestVal = corr[idx];
            bestLag = lag;
        }
    }
    if (bestVal <= 0.0) return false;

    auto atLag = [&](int lag) -> double {
        int idx = lag % dftW;
        if (idx < 0) idx += dftW;
        return corr[idx];
    };

    // 3 点抛物线精确亚像素峰值定位
    const double yL = atLag(bestLag - 1);
    const double yC = atLag(bestLag);
    const double yR = atLag(bestLag + 1);
    const double denom = 2.0 * (yL - 2.0 * yC + yR);
    double sub = 0.0;
    if (std::abs(denom) > 1e-9) {
        sub = std::clamp((yL - yR) / denom, -0.5, 0.5);
    }

    outShiftX = static_cast<double>(bestLag) + sub;
    outResponse = bestVal;
    return true;
}

// 计算数组的中位数（会就地部分排序）
double computeMedian(std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    const size_t n = vals.size();
    const size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double m = vals[mid];
    if (n % 2 == 0) {
        double maxLow = *std::max_element(vals.begin(), vals.begin() + mid);
        m = 0.5 * (m + maxLow);
    }
    return m;
}

// 计算浮点数组的指定分位数 (pct in [0, 100])，会就地部分排序
float computePercentileFloat(std::vector<float>& vals, double pct) {
    if (vals.empty()) return 0.0f;
    const double clamped = std::clamp(pct, 0.0, 100.0);
    const size_t idx = static_cast<size_t>(std::round((clamped / 100.0) * static_cast<double>(vals.size() - 1)));
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    return vals[idx];
}

// 闭环混合辅助函数: out = (1 - alpha) * orig + alpha * denoised（仅对有效晶圆区生效）
cv::Mat blendActiveFloat(const cv::Mat& origFloat, const cv::Mat& candFloat, float alpha, float activeThresh) {
    cv::Mat out = origFloat.clone();
    const float w0 = 1.0f - alpha;
    const float w1 = alpha;
    for (int r = 0; r < out.rows; ++r) {
        const float* pO = origFloat.ptr<float>(r);
        const float* pC = candFloat.ptr<float>(r);
        float* pOut = out.ptr<float>(r);
        for (int c = 0; c < out.cols; ++c) {
            if (pO[c] > activeThresh) {
                pOut[c] = std::clamp(w0 * pO[c] + w1 * pC[c], 0.0f, 255.0f);
            }
        }
    }
    return out;
}

// 3 点抛物线亚像素峰值插值
double parabolicSubpixel(float left, float center, float right) {
    const double denom = 2.0 * (static_cast<double>(left) - 2.0 * center + right);
    if (std::abs(denom) < 1e-6) return 0.0;
    const double delta = (static_cast<double>(left) - right) / denom;
    return std::clamp(delta, -0.5, 0.5);
}

// V2.6: 3x3 邻域精确 2D 二次曲面拟合亚像素定位（求解 2x2 Hessian，消除斜裂纹/圆弧边界对 X/Y 耦合拉偏）
void parabolicSubpixel2D(const cv::Mat& res, int px, int py, double& outSubX, double& outSubY) {
    outSubX = 0.0;
    outSubY = 0.0;
    if (px > 0 && px < res.cols - 1 && py > 0 && py < res.rows - 1) {
        const double f00 = res.at<float>(py - 1, px - 1), f01 = res.at<float>(py - 1, px), f02 = res.at<float>(py - 1, px + 1);
        const double f10 = res.at<float>(py,     px - 1), f11 = res.at<float>(py,     px), f12 = res.at<float>(py,     px + 1);
        const double f20 = res.at<float>(py + 1, px - 1), f21 = res.at<float>(py + 1, px), f22 = res.at<float>(py + 1, px + 1);

        const double gx  = ((f02 - f00) + (f12 - f10) + (f22 - f20)) / 6.0;
        const double gy  = ((f20 - f00) + (f21 - f01) + (f22 - f02)) / 6.0;
        const double hxx = ((f02 - 2.0 * f01 + f00) + (f12 - 2.0 * f11 + f10) + (f22 - 2.0 * f21 + f20)) / 3.0;
        const double hyy = ((f20 - 2.0 * f10 + f00) + (f21 - 2.0 * f11 + f01) + (f22 - 2.0 * f12 + f02)) / 3.0;
        const double hxy = (f22 - f20 - f02 + f00) * 0.25;
        const double det = hxx * hyy - hxy * hxy;

        if (hxx < -1e-6 && hyy < -1e-6 && det > 1e-8) {
            outSubX = std::clamp(-(hyy * gx - hxy * gy) / det, -0.5, 0.5);
            outSubY = std::clamp(-(hxx * gy - hxy * gx) / det, -0.5, 0.5);
            return;
        }
    }
    if (px > 0 && px < res.cols - 1) {
        outSubX = parabolicSubpixel(res.at<float>(py, px - 1), res.at<float>(py, px), res.at<float>(py, px + 1));
    }
    if (py > 0 && py < res.rows - 1) {
        outSubY = parabolicSubpixel(res.at<float>(py - 1, px), res.at<float>(py, px), res.at<float>(py + 1, px));
    }
}

// 寻找水平方向上非纯黑水槽区的有效列区间 [xStart, xEnd)
std::pair<int, int> findActiveHorizontalSpan(const cv::Mat& floatImg, float activeThresh) {
    const int H = floatImg.rows;
    const int W = floatImg.cols;
    if (H <= 0 || W <= 0) return {0, 0};

    cv::Mat colMax;
    cv::reduce(floatImg, colMax, 0, cv::REDUCE_MAX, CV_32F);
    const float* p = colMax.ptr<float>(0);

    int xStart = 0;
    while (xStart < W && p[xStart] <= activeThresh) ++xStart;
    int xEnd = W;
    while (xEnd > xStart && p[xEnd - 1] <= activeThresh) --xEnd;

    if (xEnd - xStart < 16) {
        return {0, W};
    }
    return {xStart, xEnd};
}

// 基于 Huber 损失的 IRLS 鲁棒一元线性回归 (支持普通 OLS 与通用方差比 lambda 的 Huber-Deming EIV 去偏拟合): y ≈ slope * x + intercept
bool fitRobustLinearHuber(
    const std::vector<float>& xs,
    const std::vector<float>& ys,
    double huberDelta,
    int maxIters,
    double minSlope,
    double maxSlope,
    double& outSlope,
    double& outIntercept,
    double initSlopeDefault = 1.0,
    bool useDeming = false,
    double demingLambda = 1.0)
{
    const size_t n = xs.size();
    if (n < 16 || ys.size() != n) return false;

    // 1. 使用 Median + MAD 做鲁棒初值估计，抵抗大面积分层与气泡干扰
    std::vector<double> xCopy(n), yCopy(n);
    for (size_t i = 0; i < n; ++i) {
        xCopy[i] = static_cast<double>(xs[i]);
        yCopy[i] = static_cast<double>(ys[i]);
    }
    const double medX = computeMedian(xCopy);
    const double medY = computeMedian(yCopy);

    double slope = initSlopeDefault;
    if (minSlope >= 0.0) {
        std::vector<double> absDevX(n), absDevY(n);
        for (size_t i = 0; i < n; ++i) {
            absDevX[i] = std::abs(static_cast<double>(xs[i]) - medX);
            absDevY[i] = std::abs(static_cast<double>(ys[i]) - medY);
        }
        const double madX = computeMedian(absDevX);
        const double madY = computeMedian(absDevY);
        slope = (madX > 1e-4) ? std::clamp(madY / madX, minSlope, maxSlope) : initSlopeDefault;
    } else {
        double num0 = 0.0, den0 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dx = static_cast<double>(xs[i]) - medX;
            num0 += dx * (static_cast<double>(ys[i]) - medY);
            den0 += dx * dx;
        }
        slope = (den0 > 1e-4) ? std::clamp(num0 / den0, minSlope, maxSlope) : initSlopeDefault;
    }
    double intercept = medY - slope * medX;

    // 2. IRLS 迭代细化（Huber 权重抑制离群异常点；useDeming=true 时使用真实噪声方差比 lambda = var(y)/var(x) 的精确 Deming EIV）
    const double delta = std::max(1e-3, huberDelta);
    const double lam = std::clamp(demingLambda, 0.05, 20.0);
    double lastSxx = 0.0, lastSyy = 0.0, lastSxy = 0.0;
    for (int iter = 0; iter < maxIters; ++iter) {
        const double normDenom = useDeming ? std::sqrt(lam + slope * slope) : 1.0;
        double sumW = 0.0, sumWX = 0.0, sumWY = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double x = xs[i];
            const double y = ys[i];
            const double r = std::abs(y - (slope * x + intercept)) / normDenom;
            const double w = (r <= delta) ? 1.0 : (delta / r);
            sumW  += w;
            sumWX += w * x;
            sumWY += w * y;
        }
        if (sumW < 1e-6) break;

        const double meanX = sumWX / sumW;
        const double meanY = sumWY / sumW;

        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double x = xs[i];
            const double y = ys[i];
            const double r = std::abs(y - (slope * x + intercept)) / normDenom;
            const double w = (r <= delta) ? 1.0 : (delta / r);
            const double dx = x - meanX;
            const double dy = y - meanY;
            sxx += w * dx * dx;
            syy += w * dy * dy;
            sxy += w * dx * dy;
        }
        lastSxx = sxx; lastSyy = syy; lastSxy = sxy;

        double newSlope = initSlopeDefault;
        if (useDeming && sxy > 1e-5) {
            const double diff = syy - lam * sxx;
            const double disc = std::sqrt(diff * diff + 4.0 * lam * sxy * sxy);
            newSlope = std::clamp((diff + disc) / (2.0 * sxy), minSlope, maxSlope);
        } else if (sxx > 1e-5) {
            newSlope = std::clamp(sxy / sxx, minSlope, maxSlope);
        }
        double newInter = meanY - newSlope * meanX;

        const bool converged = (std::abs(newSlope - slope) < 1e-4 && std::abs(newInter - intercept) < 1e-3);
        slope = newSlope;
        intercept = newInter;
        if (converged) break;
    }

    // V2.6 纯平坦低纹理区防斜率爆炸护栏（如无芯片切割道的均匀光板硅片重叠区，相关系数极低时回退至中位数纯增益）
    if (minSlope >= 0.0 && medX > 10.0) {
        const double denomCorr = std::sqrt(std::max(0.0, lastSxx * lastSyy));
        const double corr = (denomCorr > 1e-5) ? (lastSxy / denomCorr) : 0.0;
        if (corr < 0.15) {
            slope = std::clamp(medY / medX, minSlope, maxSlope);
            intercept = 0.0;
        }
    }

    outSlope = slope;
    outIntercept = intercept;
    return true;
}

// 辅助函数：仅对有效像素应用线性变换 + 可选 1D 横向水距斜坡乘性补偿（支持单通道及真彩 3 通道）
cv::Mat applyLinearAndShadingActiveOnly(
    const cv::Mat& srcFloat,
    double gain,
    double bias,
    double shadingInter,
    double shadingSlope,
    double activeThresh)
{
    cv::Mat out = srcFloat.clone();
    const float g  = static_cast<float>(gain);
    const float b  = static_cast<float>(bias);
    const float th = static_cast<float>(activeThresh);
    const bool useShading = (std::abs(shadingInter) > 1e-4 || std::abs(shadingSlope) > 1e-4);

    const int W = out.cols;
    std::vector<float> mulRow;
    if (useShading) {
        mulRow.resize(W, 1.0f);
        const double halfW = std::max(1.0, 0.5 * W);
        for (int c = 0; c < W; ++c) {
            const double xn = (static_cast<double>(c) - halfW) / halfW;
            mulRow[c] = static_cast<float>(std::clamp(1.0 + shadingInter + shadingSlope * xn, 0.72, 1.38));
        }
    }

    if (out.channels() == 1) {
        for (int r = 0; r < out.rows; ++r) {
            float* ptr = out.ptr<float>(r);
            if (useShading) {
                for (int c = 0; c < W; ++c) {
                    if (ptr[c] > th) {
                        ptr[c] = std::clamp((ptr[c] * g + b) * mulRow[c], 0.0f, 255.0f);
                    }
                }
            } else {
                for (int c = 0; c < W; ++c) {
                    if (ptr[c] > th) {
                        ptr[c] = std::clamp(ptr[c] * g + b, 0.0f, 255.0f);
                    }
                }
            }
        }
    } else if (out.channels() == 3) {
        for (int r = 0; r < out.rows; ++r) {
            cv::Vec3f* ptr = out.ptr<cv::Vec3f>(r);
            for (int c = 0; c < W; ++c) {
                const float maxC = std::max({ptr[c][0], ptr[c][1], ptr[c][2]});
                if (maxC > th) {
                    const float m = useShading ? mulRow[c] : 1.0f;
                    for (int k = 0; k < 3; ++k) {
                        ptr[c][k] = std::clamp((ptr[c][k] * g + b) * m, 0.0f, 255.0f);
                    }
                }
            }
        }
    }
    return out;
}

// 辅助函数：估算单个重叠 ROI 的快速 Immerkaer 噪声标准差（用于精确方差比 Deming lambda = sigmaRef^2 / sigmaTgt^2）
double estimateFastPatchNoiseSigma(const cv::Mat& roiFloat, float minG, float maxG) {
    if (roiFloat.rows < 8 || roiFloat.cols < 8) return 1.0;
    const int stepR = std::max(1, roiFloat.rows / 64);
    const int stepC = std::max(1, roiFloat.cols / 128);
    std::vector<float> resps;
    resps.reserve(8192);
    for (int r = 1; r < roiFloat.rows - 1; r += stepR) {
        const float* p0 = roiFloat.ptr<float>(r - 1);
        const float* p1 = roiFloat.ptr<float>(r);
        const float* p2 = roiFloat.ptr<float>(r + 1);
        for (int c = 1; c < roiFloat.cols - 1; c += stepC) {
            const float v = p1[c];
            if (v >= minG && v <= maxG) {
                const float lap = (p0[c - 1] - 2.0f * p0[c] + p0[c + 1])
                                + (-2.0f * p1[c - 1] + 4.0f * v - 2.0f * p1[c + 1])
                                + (p2[c - 1] - 2.0f * p2[c] + p2[c + 1]);
                resps.push_back(std::abs(lap));
            }
        }
    }
    if (resps.size() < 64) return 1.0;
    const double mad = static_cast<double>(computePercentileFloat(resps, 50.0));
    return std::max(0.25, mad / (6.0 * 0.67448975));
}

// 辅助函数：仅拟合单对通道的鲁棒线性参数与水距斜坡（含 V2.6 亚像素对齐采样 + 精确方差比 Deming）
bool fitSinglePairRadiometricFloat(
    const cv::Mat& refFloat,
    const cv::Mat& targetFloat,
    const cv::Point2d& targetOffsetInRef,
    const WaferPreprocessConfig& cfg,
    double& outGain,
    double& outBias,
    double& outShadingInter,
    double& outShadingSlope,
    int* outValidCount = nullptr)
{
    outGain = 1.0;
    outBias = 0.0;
    outShadingInter = 0.0;
    outShadingSlope = 0.0;
    if (outValidCount) *outValidCount = 0;

    const int ox = static_cast<int>(std::round(targetOffsetInRef.x));
    const int oy = static_cast<int>(std::round(targetOffsetInRef.y));
    const double fx = targetOffsetInRef.x - ox;
    const double fy = targetOffsetInRef.y - oy;

    const cv::Rect refBounds(0, 0, refFloat.cols, refFloat.rows);
    const cv::Rect tgtBounds(ox, oy, targetFloat.cols, targetFloat.rows);
    const cv::Rect overlapInRef = refBounds & tgtBounds;

    if (overlapInRef.area() <= 0 || overlapInRef.width < 8 || overlapInRef.height < 8) {
        return false;
    }

    const cv::Rect overlapInTgt(overlapInRef.x - ox, overlapInRef.y - oy,
                                overlapInRef.width, overlapInRef.height);

    const cv::Mat roiRefRaw = refFloat(overlapInRef);
    const cv::Mat roiTgtOrig = targetFloat(overlapInTgt);
    cv::Mat roiTgtRaw;
    // [V2.6 升级] 使用高保真 INTER_CUBIC 亚像素重采样对齐重叠带（避免 INTER_LINEAR 盒滤波衰减高频方差）
    if (std::abs(fx) > 0.02 || std::abs(fy) > 0.02) {
        const int pad = 3;
        const int px0 = std::max(0, overlapInTgt.x - pad);
        const int py0 = std::max(0, overlapInTgt.y - pad);
        const int px1 = std::min(targetFloat.cols, overlapInTgt.x + overlapInTgt.width + pad);
        const int py1 = std::min(targetFloat.rows, overlapInTgt.y + overlapInTgt.height + pad);
        cv::Mat paddedPatch = targetFloat(cv::Rect(px0, py0, px1 - px0, py1 - py0));
        cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
        M.at<double>(0, 0) = 1.0;
        M.at<double>(0, 2) = fx - static_cast<double>(overlapInTgt.x - px0);
        M.at<double>(1, 1) = 1.0;
        M.at<double>(1, 2) = fy - static_cast<double>(overlapInTgt.y - py0);
        cv::warpAffine(paddedPatch, roiTgtRaw, M, overlapInTgt.size(),
                       cv::INTER_CUBIC, cv::BORDER_REPLICATE);
        clampFloatInPlace(roiTgtRaw, 0.0f, 255.0f);
    } else {
        roiTgtRaw = roiTgtOrig;
    }

    // 仅对拟合副本做轻度 3x3 高斯平滑，压低双边噪声方差 ~8 倍，再叠加真实方差比 Huber-Deming 去偏拟合
    cv::Mat roiRefSm, roiTgtSm;
    cv::GaussianBlur(roiRefRaw, roiRefSm, cv::Size(3, 3), 1.0);
    cv::GaussianBlur(roiTgtRaw, roiTgtSm, cv::Size(3, 3), 1.0);

    const int totalPixels = overlapInRef.area();
    const int step = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(totalPixels) / 40000.0)));

    std::vector<float> xs, ys;
    xs.reserve(std::min(totalPixels, 50000));
    ys.reserve(std::min(totalPixels, 50000));

    const float minG = static_cast<float>(cfg.minValidGray);
    const float maxG = static_cast<float>(cfg.maxValidGray);

    for (int r = 0; r < overlapInRef.height; r += step) {
        const float* pRefR = roiRefRaw.ptr<float>(r);
        const float* pTgtR = roiTgtRaw.ptr<float>(r);
        const float* pRefS = roiRefSm.ptr<float>(r);
        const float* pTgtS = roiTgtSm.ptr<float>(r);
        for (int c = 0; c < overlapInRef.width; c += step) {
            if (pRefR[c] >= minG && pRefR[c] <= maxG && pTgtR[c] >= minG && pTgtR[c] <= maxG &&
                pRefS[c] >= minG && pRefS[c] <= maxG && pTgtS[c] >= minG && pTgtS[c] <= maxG) {
                xs.push_back(pTgtS[c]);
                ys.push_back(pRefS[c]);
            }
        }
    }

    if (outValidCount) *outValidCount = static_cast<int>(xs.size());
    const int effectiveMinPts = std::max(32, cfg.minValidPixels / (step * step));
    if (static_cast<int>(xs.size()) < effectiveMinPts) {
        return false;
    }

    // [V2.6 升级] 在未插值原始重叠带 roiRefRaw / roiTgtOrig 上估算真实噪声方差比 lambda = sigmaRef^2 / sigmaTgt^2
    double demingLambda = 1.0;
    if (cfg.useDemingGainFit) {
        const double sigRef = estimateFastPatchNoiseSigma(roiRefRaw, minG, maxG);
        const double sigTgt = estimateFastPatchNoiseSigma(roiTgtOrig, minG, maxG);
        demingLambda = std::clamp((sigRef * sigRef) / std::max(0.0625, sigTgt * sigTgt), 0.1, 10.0);
    }

    if (!fitRobustLinearHuber(xs, ys, cfg.huberDelta, cfg.huberMaxIters,
                              cfg.minGain, cfg.maxGain, outGain, outBias, 1.0,
                              cfg.useDemingGainFit, demingLambda))
    {
        return false;
    }

    // Step 2: 1D 横向水距衰减斜坡鲁棒补偿
    if (cfg.enableShadingCompensation && targetFloat.cols >= 64) {
        const double halfW = std::max(1.0, 0.5 * targetFloat.cols);
        std::vector<float> shXs, shYs;
        shXs.reserve(xs.size());
        shYs.reserve(ys.size());

        float minXn = 1e9f, maxXn = -1e9f;
        const float gF = static_cast<float>(outGain);
        const float bF = static_cast<float>(outBias);
        const float minShadingFloor = isFullFovConfig(cfg) ? std::max(minG, 10.0f) : 25.0f;

        for (int r = 0; r < overlapInRef.height; r += step) {
            const float* pRefR = roiRefRaw.ptr<float>(r);
            const float* pTgtR = roiTgtRaw.ptr<float>(r);
            const float* pRefS = roiRefSm.ptr<float>(r);
            const float* pTgtS = roiTgtSm.ptr<float>(r);
            for (int c = 0; c < overlapInRef.width; c += step) {
                if (pRefR[c] >= minG && pRefR[c] <= maxG && pTgtR[c] >= minG && pTgtR[c] <= maxG &&
                    pRefS[c] >= minShadingFloor && pRefS[c] <= maxG && pTgtS[c] >= minG && pTgtS[c] <= maxG) {
                    const float pre = pTgtS[c] * gF + bF;
                    if (pre >= minShadingFloor) {
                        const float xn = static_cast<float>((static_cast<double>(overlapInTgt.x + c) - halfW) / halfW);
                        const float ratioMinusOne = (pRefS[c] / pre) - 1.0f;
                        shXs.push_back(xn);
                        shYs.push_back(ratioMinusOne);
                        minXn = std::min(minXn, xn);
                        maxXn = std::max(maxXn, xn);
                    }
                }
            }
        }

        const double spanNorm = static_cast<double>(maxXn - minXn);
        if (shXs.size() >= 120 && spanNorm >= 2.0 * cfg.shadingMinSpanRatio) {
            double fitSlope = 0.0, fitInter = 0.0;
            if (fitRobustLinearHuber(shXs, shYs, 0.08, cfg.huberMaxIters,
                                     -cfg.maxShadingSlope, cfg.maxShadingSlope,
                                     fitSlope, fitInter, 0.0))
            {
                fitInter = std::clamp(fitInter, -0.25, 0.25);
                if (std::abs(fitSlope) >= cfg.shadingMinEffect || std::abs(fitInter) >= cfg.shadingMinEffect) {
                    outShadingSlope = fitSlope;
                    outShadingInter = fitInter;
                }
            }
        }
    }

    return true;
}

// 辅助函数：基于对齐重叠区计算并应用单对通道的鲁棒线性变换 + 1D 横向水距斜坡补偿
cv::Mat normalizeSinglePairFloat(
    const cv::Mat& refFloat,
    const cv::Mat& targetFloat,
    const cv::Point2d& targetOffsetInRef,
    const WaferPreprocessConfig& cfg,
    const GainBiasParam& fallbackGB,
    double& outGain,
    double& outBias,
    double& outShadingInter,
    double& outShadingSlope,
    bool& outUsedFallback)
{
    outGain = fallbackGB.gain;
    outBias = fallbackGB.bias;
    outShadingInter = 0.0;
    outShadingSlope = 0.0;
    outUsedFallback = false;

    const float actTh = effectiveActiveThreshold(cfg);
    if (!fitSinglePairRadiometricFloat(refFloat, targetFloat, targetOffsetInRef, cfg,
                                       outGain, outBias, outShadingInter, outShadingSlope))
    {
        outGain = fallbackGB.gain;
        outBias = fallbackGB.bias;
        outShadingInter = 0.0;
        outShadingSlope = 0.0;
        outUsedFallback = true;
    }

    return applyLinearAndShadingActiveOnly(
        targetFloat, outGain, outBias, outShadingInter, outShadingSlope, actTh);
}

// Stage 2 内部单尺度多子块梯度匹配辅助结构与函数
struct SubBlockMatchList {
    std::vector<double> dxList;
    std::vector<double> dyList;
    std::vector<double> confList;
    std::vector<double> marginList;
    std::vector<double> centerXList;
    int numBlocks = 0;
};

SubBlockMatchList runSubBlockMatchAtScale(
    const cv::Mat& upperBand,
    const cv::Mat& lowerBand,
    int mX,
    int mY,
    int maxNumBlocks,
    int minBlockWidth,
    double minConf,
    double minMargin,
    int blurK,
    double blurSig,
    int suppressR,
    bool useGradient,
    float activeThresh,
    double minActiveRatio = 0.12,
    const cv::Mat* upperFeatOverride = nullptr,
    const cv::Mat* lowerFeatOverride = nullptr)
{
    SubBlockMatchList out;
    const int ovY = upperBand.rows;
    const int W   = upperBand.cols;
    if (ovY <= 2 * mY + 4 || W <= 2 * mX + 16) {
        return out;
    }

    cv::Mat upperFeat, lowerFeat;
    if (upperFeatOverride && !upperFeatOverride->empty() &&
        lowerFeatOverride && !lowerFeatOverride->empty())
    {
        upperFeat = *upperFeatOverride;
        lowerFeat = *lowerFeatOverride;
    } else if (useGradient) {
        auto computeGradMag = [&](const cv::Mat& src) -> cv::Mat {
            cv::Mat sm, gx, gy, mag;
            cv::GaussianBlur(src, sm, cv::Size(blurK, blurK), blurSig);
            cv::Sobel(sm, gx, CV_32F, 1, 0, 3);
            cv::Sobel(sm, gy, CV_32F, 0, 1, 3);
            cv::magnitude(gx, gy, mag);
            return mag;
        };
        upperFeat = computeGradMag(upperBand);
        lowerFeat = computeGradMag(lowerBand);
    } else {
        upperFeat = upperBand;
        lowerFeat = lowerBand;
    }

    // [V2.6 优化] 预计算逐列有效像素计数及前缀和，将子块有效占比检查与窄弦查找从 O(H*W) 降为 O(1)
    std::vector<int> upColCnt(W, 0), loMidColCnt(W, 0);
    for (int r = 0; r < ovY; ++r) {
        const float* pu = upperBand.ptr<float>(r);
        for (int c = 0; c < W; ++c) {
            if (pu[c] > activeThresh) upColCnt[c]++;
        }
        if (r >= mY && r < ovY - mY) {
            const float* pl = lowerBand.ptr<float>(r);
            for (int c = 0; c < W; ++c) {
                if (pl[c] > activeThresh) loMidColCnt[c]++;
            }
        }
    }
    std::vector<int> upPrefix(W + 1, 0), loMidPrefix(W + 1, 0);
    for (int c = 0; c < W; ++c) {
        upPrefix[c + 1]    = upPrefix[c] + upColCnt[c];
        loMidPrefix[c + 1] = loMidPrefix[c] + loMidColCnt[c];
    }

    const int tplH = ovY - 2 * mY;
    auto evalWindow = [&](int bx, int bw, SubBlockMatchList& dst) {
        if (bx < 0 || bw <= 2 * mX + 12 || bx + bw > W) return;

        const double upRatio = static_cast<double>(upPrefix[bx + bw] - upPrefix[bx]) /
                               std::max(1.0, static_cast<double>(bw * ovY));
        const int tx0 = bx + mX;
        const int tw  = bw - 2 * mX;
        const double loRatio = static_cast<double>(loMidPrefix[tx0 + tw] - loMidPrefix[tx0]) /
                               std::max(1.0, static_cast<double>(tw * tplH));
        if (upRatio < minActiveRatio || loRatio < minActiveRatio) return;

        cv::Mat searchROI = upperFeat(cv::Rect(bx, 0, bw, ovY));
        cv::Mat templ     = lowerFeat(cv::Rect(tx0, mY, tw, tplH));
        if (templ.rows < 6 || templ.cols < 8) return;

        cv::Scalar mT, sT;
        cv::meanStdDev(templ, mT, sT);
        if (sT[0] < 1e-3) return;

        cv::Mat res;
        cv::matchTemplate(searchROI, templ, res, cv::TM_CCOEFF_NORMED);

        double maxVal = 0.0;
        cv::Point maxLoc;
        cv::minMaxLoc(res, nullptr, &maxVal, nullptr, &maxLoc);
        if (maxVal < minConf) return;

        // 次峰差值检定（防止周期性 Die/Bump 阵列跳周期误匹配）
        cv::Mat resMasked = res.clone();
        const cv::Rect peakBox = cv::Rect(maxLoc.x - suppressR, maxLoc.y - suppressR,
                                          2 * suppressR + 1, 2 * suppressR + 1)
                               & cv::Rect(0, 0, res.cols, res.rows);
        resMasked(peakBox).setTo(-1.0f);
        double secondMaxVal = -1.0;
        cv::minMaxLoc(resMasked, nullptr, &secondMaxVal);
        const double peakMargin = maxVal - secondMaxVal;
        if (peakMargin < minMargin) return;

        // [V2.6 升级] 3x3 邻域 2D 二次曲面拟合亚像素峰值定位
        double subX = 0.0, subY = 0.0;
        parabolicSubpixel2D(res, maxLoc.x, maxLoc.y, subX, subY);

        dst.dxList.push_back((maxLoc.x + subX) - mX);
        dst.dyList.push_back((maxLoc.y + subY) - mY);
        dst.confList.push_back(maxVal);
        dst.marginList.push_back(peakMargin);
        dst.centerXList.push_back(bx + 0.5 * bw);
    };

    auto [xStart, xEnd] = findActiveHorizontalSpan(upperBand, activeThresh);
    xStart = std::max(0, xStart);
    xEnd   = std::min(W, xEnd);
    const int activeW = xEnd - xStart;

    const int minSliceW = std::max(minBlockWidth, 2 * mX + 16);
    const int numBlocks = std::max(1, std::min(maxNumBlocks, activeW / minSliceW));
    const int sliceW    = activeW / numBlocks;
    out.numBlocks = numBlocks;

    for (int b = 0; b < numBlocks; ++b) {
        const int bx = xStart + b * sliceW;
        const int bw = (b == numBlocks - 1) ? (xEnd - bx) : sliceW;
        evalWindow(bx, bw, out);
    }

    // 窄弦滑窗采样兜底：当大面积 Notch/缺口落入重叠带导致常规均匀切片有效子块偏少时，
    // 沿实际连续有效晶圆弦段自动以 50% 步长滑窗采样
    if (static_cast<int>(out.dxList.size()) < std::min(3, maxNumBlocks) && activeW >= minSliceW) {
        std::vector<std::pair<int, int>> spans;
        int curStart = -1;
        for (int c = xStart; c < xEnd; ++c) {
            const bool colOk = (static_cast<double>(upColCnt[c]) / std::max(1, ovY)) >= minActiveRatio;
            if (colOk) {
                if (curStart < 0) curStart = c;
            } else if (curStart >= 0) {
                if (c - curStart >= 2 * mX + 24) spans.emplace_back(curStart, c);
                curStart = -1;
            }
        }
        if (curStart >= 0 && xEnd - curStart >= 2 * mX + 24) {
            spans.emplace_back(curStart, xEnd);
        }

        SubBlockMatchList slideOut;
        slideOut.numBlocks = numBlocks;
        const int winBase = std::max(minBlockWidth, 2 * mX + 32);
        for (const auto& [s0, s1] : spans) {
            const int sw = s1 - s0;
            const int winW = std::min(sw, winBase);
            const int stride = std::max(24, winW / 2);
            for (int bx = s0; bx + winW <= s1; bx += stride) {
                evalWindow(bx, winW, slideOut);
                if (bx + winW == s1) break;
            }
            if ((s1 - s0) > winW && ((s1 - s0 - winW) % stride) != 0) {
                evalWindow(s1 - winW, winW, slideOut);
            }
        }
        if (slideOut.dxList.size() > out.dxList.size()) {
            out = std::move(slideOut);
        }
    }
    return out;
}

// V2.6: 重叠带 1D 动态规划最小代价硬缝查找器（支持灰度或 3 通道伪彩，自动绕开缺陷、切割道和单探头伪影）
std::vector<int> computeOptimalSeamY(
    const cv::Mat& upPatch,
    const cv::Mat& loPatch,
    double gradWeight,
    double midWeight)
{
    const int H = std::min(upPatch.rows, loPatch.rows);
    const int W = std::min(upPatch.cols, loPatch.cols);
    std::vector<int> seamY(W, H / 2);
    if (H <= 2 || W <= 0) return seamY;

    const int ch = upPatch.channels();
    std::vector<float> cost(static_cast<size_t>(H) * W, 0.0f);
    const float gw = static_cast<float>(std::max(0.0, gradWeight));
    const float mw = static_cast<float>(std::max(0.0, midWeight));
    const float midY = 0.5f * static_cast<float>(H - 1);
    const float invHalfH = 1.0f / std::max(1.0f, 0.5f * static_cast<float>(H));

    auto pixLuma = [&](const cv::Mat& m, int r, int c) -> float {
        const int rr = std::clamp(r, 0, H - 1);
        const int cc = std::clamp(c, 0, W - 1);
        if (ch == 1) return m.ptr<float>(rr)[cc];
        const cv::Vec3f& v = m.ptr<cv::Vec3f>(rr)[cc];
        return 0.114f * v[0] + 0.587f * v[1] + 0.299f * v[2];
    };

    for (int r = 0; r < H; ++r) {
        const float yn = (static_cast<float>(r) - midY) * invHalfH;
        const float midPen = mw * (yn * yn) * 625.0f;
        const float* pu = upPatch.ptr<float>(r);
        const float* pl = loPatch.ptr<float>(r);
        for (int c = 0; c < W; ++c) {
            float diffSq = 0.0f;
            if (ch == 1) {
                const float d = pu[c] - pl[c];
                diffSq = d * d;
            } else {
                const float d0 = pu[c * 3 + 0] - pl[c * 3 + 0];
                const float d1 = pu[c * 3 + 1] - pl[c * 3 + 1];
                const float d2 = pu[c * 3 + 2] - pl[c * 3 + 2];
                diffSq = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0f;
            }

            float gradPen = 0.0f;
            if (gw > 1e-6f) {
                const float gu = std::abs(pixLuma(upPatch, r, c + 1) - pixLuma(upPatch, r, c - 1))
                               + std::abs(pixLuma(upPatch, r + 1, c) - pixLuma(upPatch, r - 1, c));
                const float gl = std::abs(pixLuma(loPatch, r, c + 1) - pixLuma(loPatch, r, c - 1))
                               + std::abs(pixLuma(loPatch, r + 1, c) - pixLuma(loPatch, r - 1, c));
                const float gMax = std::max(gu, gl);
                gradPen = gw * gMax * gMax;
            }
            cost[static_cast<size_t>(r) * W + c] = diffSq + gradPen + midPen;
        }
    }

    // 从左向右动态规划，约束相邻列 |y(c) - y(c-1)| <= 1
    std::vector<double> prevDp(H, 0.0), curDp(H, 0.0);
    std::vector<int8_t> backPtr(static_cast<size_t>(H) * W, 0);
    for (int r = 0; r < H; ++r) prevDp[r] = cost[static_cast<size_t>(r) * W];

    const double stepPen = 4.0;
    for (int c = 1; c < W; ++c) {
        for (int r = 0; r < H; ++r) {
            double bestVal = prevDp[r];
            int8_t bestDir = 0;
            if (r > 0 && prevDp[r - 1] + stepPen < bestVal) {
                bestVal = prevDp[r - 1] + stepPen;
                bestDir = -1;
            }
            if (r + 1 < H && prevDp[r + 1] + stepPen < bestVal) {
                bestVal = prevDp[r + 1] + stepPen;
                bestDir = 1;
            }
            curDp[r] = bestVal + cost[static_cast<size_t>(r) * W + c];
            backPtr[static_cast<size_t>(r) * W + c] = bestDir;
        }
        std::swap(prevDp, curDp);
    }

    int bestR = H / 2;
    double bestEnd = prevDp[bestR];
    for (int r = 0; r < H; ++r) {
        if (prevDp[r] < bestEnd) {
            bestEnd = prevDp[r];
            bestR = r;
        }
    }
    seamY[W - 1] = bestR;
    for (int c = W - 1; c > 0; --c) {
        bestR = std::clamp(bestR + static_cast<int>(backPtr[static_cast<size_t>(bestR) * W + c]), 0, H - 1);
        seamY[c - 1] = bestR;
    }
    return seamY;
}

// 单尺度 Immerkaer 3x3 噪声核 + 低梯度有效区 MAD 估噪辅助函数
bool estimateImmerkaerAtScale(
    const cv::Mat& imgFloat,
    int erodeSize,
    double minValidGray,
    double maxValidGray,
    double flatGradPct,
    double& outSigma,
    double& outSignalMed)
{
    outSigma = 0.0;
    outSignalMed = 0.0;
    const int H = imgFloat.rows;
    const int W = imgFloat.cols;
    if (H < 12 || W < 12) return false;

    const float minG = static_cast<float>(minValidGray);
    const float maxG = static_cast<float>(maxValidGray);

    cv::Mat validMask(H, W, CV_8UC1, cv::Scalar(0));
    for (int r = 0; r < H; ++r) {
        const float* pSrc = imgFloat.ptr<float>(r);
        uchar* pM = validMask.ptr<uchar>(r);
        for (int c = 0; c < W; ++c) {
            if (pSrc[c] >= minG && pSrc[c] <= maxG) {
                pM[c] = 255;
            }
        }
    }
    cv::Mat erodeK = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(erodeSize, erodeSize));
    cv::Mat validInner;
    cv::erode(validMask, validInner, erodeK);

    cv::Mat sm, gx, gy, gradMag;
    cv::GaussianBlur(imgFloat, sm, cv::Size(5, 5), 1.2);
    cv::Sobel(sm, gx, CV_32FC1, 1, 0, 3);
    cv::Sobel(sm, gy, CV_32FC1, 0, 1, 3);
    cv::magnitude(gx, gy, gradMag);

    cv::Mat kNoise = cv::Mat::zeros(3, 3, CV_32FC1);
    kNoise.at<float>(0, 0) =  1.0f; kNoise.at<float>(0, 1) = -2.0f; kNoise.at<float>(0, 2) =  1.0f;
    kNoise.at<float>(1, 0) = -2.0f; kNoise.at<float>(1, 1) =  4.0f; kNoise.at<float>(1, 2) = -2.0f;
    kNoise.at<float>(2, 0) =  1.0f; kNoise.at<float>(2, 1) = -2.0f; kNoise.at<float>(2, 2) =  1.0f;

    cv::Mat lapResp;
    cv::filter2D(imgFloat, lapResp, CV_32FC1, kNoise, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);

    const int step = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(H) * W / 60000.0)));
    std::vector<float> sigVals, gradVals, respVals;
    sigVals.reserve(65000);
    gradVals.reserve(65000);
    respVals.reserve(65000);

    for (int r = 0; r < H; r += step) {
        const uchar* pM = validInner.ptr<uchar>(r);
        const float* pS = imgFloat.ptr<float>(r);
        const float* pG = gradMag.ptr<float>(r);
        const float* pR = lapResp.ptr<float>(r);
        for (int c = 0; c < W; c += step) {
            if (pM[c] != 0) {
                sigVals.push_back(pS[c]);
                gradVals.push_back(pG[c]);
                respVals.push_back(std::abs(pR[c]));
            }
        }
    }

    if (sigVals.size() < 120) return false;

    std::vector<float> gradCopy = gradVals;
    const float gradThresh = std::max(computePercentileFloat(gradCopy, flatGradPct), 1e-3f);

    std::vector<float> flatResp;
    flatResp.reserve(respVals.size());
    for (size_t k = 0; k < respVals.size(); ++k) {
        if (gradVals[k] <= gradThresh) {
            flatResp.push_back(respVals[k]);
        }
    }
    if (flatResp.size() < 60) {
        flatResp = respVals;
    }

    const double madResp = static_cast<double>(computePercentileFloat(flatResp, 50.0));
    outSigma     = madResp / (6.0 * 0.67448975);
    outSignalMed = static_cast<double>(computePercentileFloat(sigVals, 50.0));
    return true;
}

} // anonymous namespace

// ============================================================================
// 配置结构体参数物理范围安检门（V2.5 完整版）与 YAML 读写实现
// ============================================================================
bool WaferPreprocessConfig::validateConfig(std::string* outErr) const {
    auto fail = [&](const std::string& msg) {
        if (outErr) *outErr = "[V2.5 配置安检拦截] " + msg;
        return false;
    };
    if (!std::isfinite(stepX_um) || stepX_um <= 0.0 || stepX_um > 500.0 ||
        !std::isfinite(stepY_um) || stepY_um <= 0.0 || stepY_um > 500.0) {
        return fail("stepX_um / stepY_um 物理步距必须在 (0, 500] um/px 区间内");
    }
    if (!std::isfinite(activeGrayThreshold) || activeGrayThreshold < 0.0 || activeGrayThreshold >= 100.0) {
        return fail("activeGrayThreshold 必须在 [0, 100) 内");
    }
    if (backlashScanAxis != 0 && backlashScanAxis != 1) {
        return fail("backlashScanAxis 仅支持 0 (X向) 或 1 (Y向)");
    }
    if (!std::isfinite(input16BitMaxValue) || input16BitMaxValue < 255.0 || input16BitMaxValue > 65535.0) {
        return fail("input16BitMaxValue 必须在 [255, 65535] 内");
    }
    if (!std::isfinite(minOverlapRatio) || minOverlapRatio < 0.02 || minOverlapRatio >= 0.45 ||
        !std::isfinite(maxOverlapRatio) || maxOverlapRatio <= minOverlapRatio || maxOverlapRatio > 0.75 ||
        !std::isfinite(maxLateralShiftRatio) || maxLateralShiftRatio < 0.02 || maxLateralShiftRatio > 0.65) {
        return fail("Stage 1.5 盲搜比例参数越界");
    }
    if (!std::isfinite(maxBacklashPx) || maxBacklashPx <= 0.0 || maxBacklashPx > 100.0 ||
        !std::isfinite(backlashOverflowTolerancePx) || backlashOverflowTolerancePx < 0.0 || backlashOverflowTolerancePx > 10.0 ||
        stage1MaskErodePx < 0 || stage1MaskErodePx > 100 ||
        !std::isfinite(minPhaseResponse) || minPhaseResponse < 0.0 || minPhaseResponse > 1.0 ||
        !std::isfinite(minEffectiveShiftPx) || minEffectiveShiftPx < 0.0 ||
        stage1NumBlocks < 1 || stage1NumBlocks > 64) {
        return fail("Stage 1 奇偶行对齐参数非法或越界");
    }
    const bool blindOverlapAllowed = autoEstimateOverlap || (topology == ChannelTopology::AUTO_TOPOLOGY);
    const bool invalidNominalOv = blindOverlapAllowed
        ? (nominalOverlapY < 0 || (nominalOverlapY > 0 && nominalOverlapY < 8))
        : (nominalOverlapY < 8 || nominalOverlapY <= 2 * searchMarginY);
    if (invalidNominalOv || searchMarginX < 0 || searchMarginY < 0 ||
        stage2NumSubBlocks < 1 || stage2NumSubBlocks > 64 || stage2MinBlockWidth < 16 ||
        !std::isfinite(stage2MinActiveRatio) || stage2MinActiveRatio < 0.0 || stage2MinActiveRatio >= 0.95 ||
        minMatchConfidence <= 0.0 || minMatchConfidence > 1.0 || minPeakMargin < 0.0 ||
        minValidSubBlocks < 1 ||
        coarseMinMatchConfidence <= 0.0 || coarseMinMatchConfidence > 1.0 || coarseMinPeakMargin < 0.0) {
        return fail("Stage 2 配准参数越界 (非盲搜模式须满足 nominalOverlapY > 2 * searchMarginY)");
    }
    if (minTiltCorrectDeg < 0.0 || maxTiltCorrectDeg < minTiltCorrectDeg || maxTiltCorrectDeg > 10.0 ||
        maxTiltFitRmsPx <= 0.0 || minTiltSubBlocks < 2) {
        return fail("Stage 2.5 探头倾斜纠偏参数越界");
    }
    if (refChannelIdx < 0 || minValidGray < 0.0 || maxValidGray <= minValidGray || maxValidGray > 255.0 ||
        minValidPixels < 16 || minGain <= 0.0 || maxGain < minGain || maxGain > 10.0 ||
        huberDelta <= 0.0 || huberMaxIters < 1 ||
        maxShadingSlope < 0.0 || maxShadingSlope > 0.85 ||
        shadingMinSpanRatio <= 0.0 || shadingMinSpanRatio > 1.0 || shadingMinEffect < 0.0) {
        return fail("Stage 3 灰度归一化/水距斜坡参数越界 (检查 minGain<=maxGain, minValidGray<maxValidGray)");
    }
    for (size_t i = 0; i < fallbackGainBias.size(); ++i) {
        if (!std::isfinite(fallbackGainBias[i].gain) || fallbackGainBias[i].gain <= 0.1 || fallbackGainBias[i].gain > 5.0 ||
            !std::isfinite(fallbackGainBias[i].bias)) {
            return fail("fallbackGainBias[" + std::to_string(i) + "] 增益或偏置越界");
        }
    }
    if (snrToleranceRatio < 0.0 || snrMinExcessSigma < 0.0 || snrBilateralColorScale <= 0.0 ||
        snrMaxSigmaColor <= 0.0 || snrCoarseMaxSigmaColor <= 0.0 ||
        snrCoarsenessThreshold < 1.0 || snrMaxPasses < 1 || snrMaxPasses > 10 ||
        snrFlatGradPercentile <= 0.0 || snrFlatGradPercentile > 100.0) {
        return fail("Stage 3.5 SNR 噪声均衡参数越界");
    }
    if (featherBandWidth < 0 || seamGradWeight < 0.0 || seamMidWeight < 0.0) {
        return fail("Stage 4 featherBandWidth / 最优缝权重不可为负");
    }
    if (bilateralD < 0 || bilateralD > 31 || bilateralSigmaColor <= 0.0 || bilateralSigmaSpace <= 0.0 ||
        focalSpotRadiusPx <= 0.1 || focalSpotRadiusPx > 20.0 ||
        usmAmount < 0.0 || usmAmount > 5.0 || usmThreshold < 0.0 || usmOvershootMargin < 0.0 ||
        stage5TileRows < 64) {
        return fail("Stage 5 双边滤波/USM 锐化参数非法 (如 focalSpotRadiusPx<=0 或 bilateralD<0)");
    }
    if (blankMeanThreshold < 0.0 || blankMeanThreshold > 100.0 ||
        minChannelSnrFuseDb < 0.0 || minChannelSnrFuseDb > 60.0 ||
        bubbleAlertAreaPx < 1 || saturatedAlertAreaPx < 1 ||
        saturatedAlertGray < 100.0 || saturatedAlertGray > 255.0) {
        return fail("物理熔断或质量告警门禁参数越界");
    }
    return true;
}

bool WaferPreprocessConfig::loadFromYaml(const std::string& yamlPath, std::string* outErr) {
    try {
        cv::FileStorage fs(yamlPath, cv::FileStorage::READ);
        if (!fs.isOpened()) {
            if (outErr) *outErr = "无法打开 YAML 配置文件: " + yamlPath;
            return false;
        }

        auto readIfExist = [&](const char* key, auto& field) {
            cv::FileNode n = fs[key];
            if (!n.empty()) n >> field;
        };

        readIfExist("stepX_um", stepX_um);
        readIfExist("stepY_um", stepY_um);
        readIfExist("activeGrayThreshold", activeGrayThreshold);

        readIfExist("fullFovMode", fullFovMode);
        int topoInt = static_cast<int>(topology);
        readIfExist("topology", topoInt);
        if (topoInt < 0 || topoInt > 3) {
            if (outErr) *outErr = "[V2.6 配置安检拦截] topology 仅支持 0(1xN纵排)/1(Nx1横排)/2(2x2)/3(自动)";
            return false;
        }
        topology = static_cast<ChannelTopology>(topoInt);
        readIfExist("backlashScanAxis", backlashScanAxis);
        int colorInt = static_cast<int>(colorMode);
        readIfExist("colorMode", colorInt);
        if (colorInt < 0 || colorInt > 3) {
            if (outErr) *outErr = "[V2.6 配置安检拦截] colorMode 仅支持 0~3";
            return false;
        }
        colorMode = static_cast<ColorProcessMode>(colorInt);
        readIfExist("preserve16BitOutput", preserve16BitOutput);
        readIfExist("input16BitMaxValue", input16BitMaxValue);

        readIfExist("enableBacklashAlign", enableBacklashAlign);
        readIfExist("useWelch1DBacklash", useWelch1DBacklash);
        readIfExist("maxBacklashPx", maxBacklashPx);
        readIfExist("backlashOverflowTolerancePx", backlashOverflowTolerancePx);
        readIfExist("stage1ErodeWaferMask", stage1ErodeWaferMask);
        readIfExist("stage1MaskErodePx", stage1MaskErodePx);
        readIfExist("minPhaseResponse", minPhaseResponse);
        readIfExist("minEffectiveShiftPx", minEffectiveShiftPx);
        readIfExist("stage1NumBlocks", stage1NumBlocks);

        readIfExist("autoEstimateOverlap", autoEstimateOverlap);
        readIfExist("minOverlapRatio", minOverlapRatio);
        readIfExist("maxOverlapRatio", maxOverlapRatio);
        readIfExist("maxLateralShiftRatio", maxLateralShiftRatio);

        readIfExist("nominalOverlapY", nominalOverlapY);
        readIfExist("searchMarginX", searchMarginX);
        readIfExist("searchMarginY", searchMarginY);
        readIfExist("stage2NumSubBlocks", stage2NumSubBlocks);
        readIfExist("stage2MinBlockWidth", stage2MinBlockWidth);
        readIfExist("stage2MinActiveRatio", stage2MinActiveRatio);
        readIfExist("minMatchConfidence", minMatchConfidence);
        readIfExist("minPeakMargin", minPeakMargin);
        readIfExist("minValidSubBlocks", minValidSubBlocks);
        readIfExist("useGradientForMatch", useGradientForMatch);
        readIfExist("enableCoarseFallback", enableCoarseFallback);
        readIfExist("coarseMinMatchConfidence", coarseMinMatchConfidence);
        readIfExist("coarseMinPeakMargin", coarseMinPeakMargin);

        cv::FileNode foNode = fs["fallbackOffsets"];
        if (!foNode.empty() && foNode.isSeq()) {
            fallbackOffsets.clear();
            for (const auto& item : foNode) {
                double dx = 0.0, dy = 0.0;
                item["dx"] >> dx;
                item["dy"] >> dy;
                fallbackOffsets.emplace_back(dx, dy);
            }
        }

        readIfExist("enableTiltCorrection", enableTiltCorrection);
        readIfExist("minTiltCorrectDeg", minTiltCorrectDeg);
        readIfExist("maxTiltCorrectDeg", maxTiltCorrectDeg);
        readIfExist("maxTiltFitRmsPx", maxTiltFitRmsPx);
        readIfExist("minTiltSubBlocks", minTiltSubBlocks);

        readIfExist("refChannelIdx", refChannelIdx);
        readIfExist("minValidGray", minValidGray);
        readIfExist("maxValidGray", maxValidGray);
        readIfExist("minValidPixels", minValidPixels);
        readIfExist("minGain", minGain);
        readIfExist("maxGain", maxGain);
        readIfExist("useDemingGainFit", useDemingGainFit);
        readIfExist("huberDelta", huberDelta);
        readIfExist("huberMaxIters", huberMaxIters);
        readIfExist("enableShadingCompensation", enableShadingCompensation);
        readIfExist("maxShadingSlope", maxShadingSlope);
        readIfExist("shadingMinSpanRatio", shadingMinSpanRatio);
        readIfExist("shadingMinEffect", shadingMinEffect);

        cv::FileNode gbNode = fs["fallbackGainBias"];
        if (!gbNode.empty() && gbNode.isSeq()) {
            fallbackGainBias.clear();
            for (const auto& item : gbNode) {
                GainBiasParam p;
                item["gain"] >> p.gain;
                item["bias"] >> p.bias;
                fallbackGainBias.push_back(p);
            }
        }

        readIfExist("enableSnrEqualization", enableSnrEqualization);
        readIfExist("snrUseRefAsTarget", snrUseRefAsTarget);
        readIfExist("snrToleranceRatio", snrToleranceRatio);
        readIfExist("snrMinExcessSigma", snrMinExcessSigma);
        readIfExist("snrBilateralColorScale", snrBilateralColorScale);
        readIfExist("snrMaxSigmaColor", snrMaxSigmaColor);
        readIfExist("snrCoarseMaxSigmaColor", snrCoarseMaxSigmaColor);
        readIfExist("snrCoarsenessThreshold", snrCoarsenessThreshold);
        readIfExist("snrMaxPasses", snrMaxPasses);
        readIfExist("snrFlatGradPercentile", snrFlatGradPercentile);

        readIfExist("featherBandWidth", featherBandWidth);
        int modeInt = static_cast<int>(detectMode);
        readIfExist("detectMode", modeInt);
        if (modeInt < 0 || modeInt > 2) {
            if (outErr) *outErr = "[V2.6 配置安检拦截] detectMode 仅支持 0 (HARD_SEAM), 1 (PEAK_MAX) 或 2 (MIN_ERROR_SEAM)";
            return false;
        }
        detectMode = static_cast<DetectStitchMode>(modeInt);
        readIfExist("generateDisplayImg", generateDisplayImg);
        readIfExist("seamGradWeight", seamGradWeight);
        readIfExist("seamMidWeight", seamMidWeight);

        readIfExist("enableSharpen", enableSharpen);
        readIfExist("bilateralD", bilateralD);
        readIfExist("bilateralSigmaColor", bilateralSigmaColor);
        readIfExist("bilateralSigmaSpace", bilateralSigmaSpace);
        readIfExist("focalSpotRadiusPx", focalSpotRadiusPx);
        readIfExist("usmAmount", usmAmount);
        readIfExist("usmThreshold", usmThreshold);
        readIfExist("usmOvershootMargin", usmOvershootMargin);
        readIfExist("stage5TileRows", stage5TileRows);

        readIfExist("enablePhysicalFuses", enablePhysicalFuses);
        readIfExist("blankMeanThreshold", blankMeanThreshold);
        readIfExist("minChannelSnrFuseDb", minChannelSnrFuseDb);
        readIfExist("enableQualityWarning", enableQualityWarning);
        readIfExist("bubbleAlertAreaPx", bubbleAlertAreaPx);
        readIfExist("saturatedAlertGray", saturatedAlertGray);
        readIfExist("saturatedAlertAreaPx", saturatedAlertAreaPx);

        fs.release();
        return validateConfig(outErr);
    } catch (const cv::Exception& e) {
        if (outErr) *outErr = std::string("解析 YAML 异常: ") + e.what();
        return false;
    }
}

bool WaferPreprocessConfig::saveToYaml(const std::string& yamlPath, std::string* outErr) const {
    try {
        cv::FileStorage fs(yamlPath, cv::FileStorage::WRITE);
        if (!fs.isOpened()) {
            if (outErr) *outErr = "无法写入 YAML 配置文件: " + yamlPath;
            return false;
        }

        fs << "stepX_um" << stepX_um;
        fs << "stepY_um" << stepY_um;
        fs << "activeGrayThreshold" << activeGrayThreshold;

        fs << "fullFovMode" << fullFovMode;
        fs << "topology" << static_cast<int>(topology);
        fs << "backlashScanAxis" << backlashScanAxis;
        fs << "colorMode" << static_cast<int>(colorMode);
        fs << "preserve16BitOutput" << preserve16BitOutput;
        fs << "input16BitMaxValue" << input16BitMaxValue;

        fs << "enableBacklashAlign" << enableBacklashAlign;
        fs << "useWelch1DBacklash" << useWelch1DBacklash;
        fs << "maxBacklashPx" << maxBacklashPx;
        fs << "backlashOverflowTolerancePx" << backlashOverflowTolerancePx;
        fs << "stage1ErodeWaferMask" << stage1ErodeWaferMask;
        fs << "stage1MaskErodePx" << stage1MaskErodePx;
        fs << "minPhaseResponse" << minPhaseResponse;
        fs << "minEffectiveShiftPx" << minEffectiveShiftPx;
        fs << "stage1NumBlocks" << stage1NumBlocks;

        fs << "autoEstimateOverlap" << autoEstimateOverlap;
        fs << "minOverlapRatio" << minOverlapRatio;
        fs << "maxOverlapRatio" << maxOverlapRatio;
        fs << "maxLateralShiftRatio" << maxLateralShiftRatio;

        fs << "nominalOverlapY" << nominalOverlapY;
        fs << "searchMarginX" << searchMarginX;
        fs << "searchMarginY" << searchMarginY;
        fs << "stage2NumSubBlocks" << stage2NumSubBlocks;
        fs << "stage2MinBlockWidth" << stage2MinBlockWidth;
        fs << "stage2MinActiveRatio" << stage2MinActiveRatio;
        fs << "minMatchConfidence" << minMatchConfidence;
        fs << "minPeakMargin" << minPeakMargin;
        fs << "minValidSubBlocks" << minValidSubBlocks;
        fs << "useGradientForMatch" << useGradientForMatch;
        fs << "enableCoarseFallback" << enableCoarseFallback;
        fs << "coarseMinMatchConfidence" << coarseMinMatchConfidence;
        fs << "coarseMinPeakMargin" << coarseMinPeakMargin;

        fs << "fallbackOffsets" << "[";
        for (const auto& pt : fallbackOffsets) {
            fs << "{" << "dx" << pt.x << "dy" << pt.y << "}";
        }
        fs << "]";

        fs << "enableTiltCorrection" << enableTiltCorrection;
        fs << "minTiltCorrectDeg" << minTiltCorrectDeg;
        fs << "maxTiltCorrectDeg" << maxTiltCorrectDeg;
        fs << "maxTiltFitRmsPx" << maxTiltFitRmsPx;
        fs << "minTiltSubBlocks" << minTiltSubBlocks;

        fs << "refChannelIdx" << refChannelIdx;
        fs << "minValidGray" << minValidGray;
        fs << "maxValidGray" << maxValidGray;
        fs << "minValidPixels" << minValidPixels;
        fs << "minGain" << minGain;
        fs << "maxGain" << maxGain;
        fs << "useDemingGainFit" << useDemingGainFit;
        fs << "huberDelta" << huberDelta;
        fs << "huberMaxIters" << huberMaxIters;
        fs << "enableShadingCompensation" << enableShadingCompensation;
        fs << "maxShadingSlope" << maxShadingSlope;
        fs << "shadingMinSpanRatio" << shadingMinSpanRatio;
        fs << "shadingMinEffect" << shadingMinEffect;

        fs << "fallbackGainBias" << "[";
        for (const auto& gb : fallbackGainBias) {
            fs << "{" << "gain" << gb.gain << "bias" << gb.bias << "}";
        }
        fs << "]";

        fs << "enableSnrEqualization" << enableSnrEqualization;
        fs << "snrUseRefAsTarget" << snrUseRefAsTarget;
        fs << "snrToleranceRatio" << snrToleranceRatio;
        fs << "snrMinExcessSigma" << snrMinExcessSigma;
        fs << "snrBilateralColorScale" << snrBilateralColorScale;
        fs << "snrMaxSigmaColor" << snrMaxSigmaColor;
        fs << "snrCoarseMaxSigmaColor" << snrCoarseMaxSigmaColor;
        fs << "snrCoarsenessThreshold" << snrCoarsenessThreshold;
        fs << "snrMaxPasses" << snrMaxPasses;
        fs << "snrFlatGradPercentile" << snrFlatGradPercentile;

        fs << "featherBandWidth" << featherBandWidth;
        fs << "detectMode" << static_cast<int>(detectMode);
        fs << "generateDisplayImg" << generateDisplayImg;
        fs << "seamGradWeight" << seamGradWeight;
        fs << "seamMidWeight" << seamMidWeight;

        fs << "enableSharpen" << enableSharpen;
        fs << "bilateralD" << bilateralD;
        fs << "bilateralSigmaColor" << bilateralSigmaColor;
        fs << "bilateralSigmaSpace" << bilateralSigmaSpace;
        fs << "focalSpotRadiusPx" << focalSpotRadiusPx;
        fs << "usmAmount" << usmAmount;
        fs << "usmThreshold" << usmThreshold;
        fs << "usmOvershootMargin" << usmOvershootMargin;
        fs << "stage5TileRows" << stage5TileRows;

        fs << "enablePhysicalFuses" << enablePhysicalFuses;
        fs << "blankMeanThreshold" << blankMeanThreshold;
        fs << "minChannelSnrFuseDb" << minChannelSnrFuseDb;
        fs << "enableQualityWarning" << enableQualityWarning;
        fs << "bubbleAlertAreaPx" << bubbleAlertAreaPx;
        fs << "saturatedAlertGray" << saturatedAlertGray;
        fs << "saturatedAlertAreaPx" << saturatedAlertAreaPx;

        fs.release();
        return true;
    } catch (const cv::Exception& e) {
        if (outErr) *outErr = std::string("写入 YAML 异常: ") + e.what();
        return false;
    }
}

// ============================================================================
// 输入适配：安全转换为内部 [0, 255] CV_32FC1（兼容 8-bit / 16-bit / 32-bit 灰度及 3/4 通道图）
// ============================================================================
bool convertInputToFloatGray(
    const cv::Mat& src,
    cv::Mat& dstFloat,
    std::string* outErr,
    double input16BitMaxValue)
{
    if (src.empty()) {
        if (outErr) *outErr = "输入图像为空";
        return false;
    }

    cv::Mat gray;
    if (src.channels() == 1) {
        gray = src;
    } else if (src.channels() == 3) {
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    } else if (src.channels() == 4) {
        cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    } else {
        if (outErr) *outErr = "不支持的图像通道数: " + std::to_string(src.channels());
        return false;
    }

    if (gray.depth() == CV_8U) {
        gray.convertTo(dstFloat, CV_32FC1);
        return true;
    } else if (gray.depth() == CV_16U) {
        const double maxVal = std::max(255.0, input16BitMaxValue);
        gray.convertTo(dstFloat, CV_32FC1, 255.0 / maxVal);
        clampFloatInPlace(dstFloat, 0.0f, 255.0f);
        return true;
    } else if (gray.depth() == CV_32F) {
        dstFloat = gray.clone();
        return true;
    } else {
        if (outErr) *outErr = "当前仅支持 8-bit (CV_8U)、16-bit (CV_16U) 或浮点 (CV_32F) 输入图像";
        return false;
    }
}

// 内部辅助：支持灰度或 3 通道伪彩的 Stage 1 往复弓字形奇偶行估计与校正核心
static cv::Mat alignBidirectionalScanlinesCore(
    const cv::Mat& rawFloat,
    const cv::Mat* colorFloat3,
    cv::Mat* outAlignedColor3,
    const WaferPreprocessConfig& cfg,
    double* outShiftX,
    double* outResponse,
    bool* outSkipped,
    bool* outGuardrailTripped,
    int* outValidBlocks,
    bool* outOverflowDetected)
{
    if (outShiftX)           *outShiftX           = 0.0;
    if (outResponse)         *outResponse         = 0.0;
    if (outSkipped)          *outSkipped          = true;
    if (outGuardrailTripped) *outGuardrailTripped = false;
    if (outValidBlocks)      *outValidBlocks      = 0;
    if (outOverflowDetected) *outOverflowDetected = false;

    const bool hasColor = (colorFloat3 != nullptr && !colorFloat3->empty() &&
                           colorFloat3->type() == CV_32FC3 &&
                           colorFloat3->size() == rawFloat.size());
    if (outAlignedColor3 && hasColor) {
        *outAlignedColor3 = colorFloat3->clone();
    }

    if (!cfg.enableBacklashAlign || rawFloat.empty() || rawFloat.rows < 8 || rawFloat.cols < 32) {
        return rawFloat.clone();
    }

    // [V2.6] 支持 Y 向往复快扫轴（奇偶列垂直错位）：转置后复用 X 向精确算子再转置回原方向
    if (cfg.backlashScanAxis == 1) {
        cv::Mat rawT, colorT, alignedColorT;
        cv::transpose(rawFloat, rawT);
        if (hasColor) cv::transpose(*colorFloat3, colorT);
        WaferPreprocessConfig cfgX = cfg;
        cfgX.backlashScanAxis = 0;
        cv::Mat alignedT = alignBidirectionalScanlinesCore(
            rawT, hasColor ? &colorT : nullptr, hasColor ? &alignedColorT : nullptr,
            cfgX, outShiftX, outResponse, outSkipped, outGuardrailTripped, outValidBlocks, outOverflowDetected);
        cv::Mat alignedOut;
        cv::transpose(alignedT, alignedOut);
        if (outAlignedColor3 && hasColor) {
            cv::transpose(alignedColorT, *outAlignedColor3);
        }
        return alignedOut;
    }

    const int H = rawFloat.rows;
    const int W = rawFloat.cols;
    const int evenCount = (H + 1) / 2;
    const int oddCount  = H / 2;

    cv::Mat evenImg(evenCount, W, CV_32FC1);
    cv::Mat oddImg(oddCount, W, CV_32FC1);
    for (int r = 0; r < H; ++r) {
        if ((r & 1) == 0) {
            rawFloat.row(r).copyTo(evenImg.row(r / 2));
        } else {
            rawFloat.row(r).copyTo(oddImg.row(r / 2));
        }
    }

    const int pairRows = std::min(evenCount - 1, oddCount - 1);
    if (pairRows < 4) {
        return rawFloat.clone();
    }
    cv::Mat evenAlignedY = evenImg.rowRange(1, 1 + pairRows);
    cv::Mat oddInterpY   = 0.5f * (oddImg.rowRange(0, pairRows) + oddImg.rowRange(1, 1 + pairRows));

    auto prepareSymmetricSmoothed = [&](const cv::Mat& evFull, const cv::Mat& odFull,
                                        cv::Mat& outEvSm, cv::Mat& outOdSm) {
        cv::Mat evA = evFull.rowRange(1, 1 + pairRows);
        cv::Mat odA = 0.5f * (odFull.rowRange(0, pairRows) + odFull.rowRange(1, 1 + pairRows));
        cv::Mat evSym = evA.clone();
        if (pairRows >= 3) {
            for (int r = 1; r < pairRows - 1; ++r) {
                evSym.row(r) = 0.25f * evA.row(r - 1) + 0.50f * evA.row(r) + 0.25f * evA.row(r + 1);
            }
        }
        cv::GaussianBlur(evSym, outEvSm, cv::Size(3, 3), 0.7);
        cv::GaussianBlur(odA,   outOdSm, cv::Size(3, 3), 0.7);
    };

    // 1. 对称预平滑（灰度平面 + 可选伪彩 BGR 三平面）
    std::vector<cv::Mat> evenSmPlanes, oddSmPlanes;
    if (hasColor && cfg.useWelch1DBacklash) {
        std::vector<cv::Mat> cPlanes;
        cv::split(*colorFloat3, cPlanes);
        for (int ch = 0; ch < 3; ++ch) {
            cv::Mat evC(evenCount, W, CV_32FC1), odC(oddCount, W, CV_32FC1);
            for (int r = 0; r < H; ++r) {
                if ((r & 1) == 0) cPlanes[ch].row(r).copyTo(evC.row(r / 2));
                else              cPlanes[ch].row(r).copyTo(odC.row(r / 2));
            }
            cv::Mat evSmC, odSmC;
            prepareSymmetricSmoothed(evC, odC, evSmC, odSmC);
            evenSmPlanes.push_back(evSmC);
            oddSmPlanes.push_back(odSmC);
        }
    } else {
        cv::Mat evenSm, oddSm;
        prepareSymmetricSmoothed(evenImg, oddImg, evenSm, oddSm);
        evenSmPlanes.push_back(evenSm);
        oddSmPlanes.push_back(oddSm);
    }

    // 2. 内腐蚀 + 羽化软窗掩膜（仅在黑底水槽晶圆模式下剥离外圆/Notch；满视野矩形基板自动跳过内腐蚀）
    const float actTh = effectiveActiveThreshold(cfg);
    cv::Mat innerMask, softMask32, softMask64;
    if (!isFullFovConfig(cfg) && cfg.stage1ErodeWaferMask && cfg.stage1MaskErodePx > 0) {
        cv::Mat rawMask(pairRows, W, CV_8UC1, cv::Scalar(0));
        for (int r = 0; r < pairRows; ++r) {
            const float* pe = evenAlignedY.ptr<float>(r);
            const float* po = oddInterpY.ptr<float>(r);
            uchar* pm = rawMask.ptr<uchar>(r);
            for (int c = 0; c < W; ++c) {
                if (pe[c] > actTh && po[c] > actTh) pm[c] = 255;
            }
        }
        const int kx = 2 * cfg.stage1MaskErodePx + 1;
        const int ky = std::max(1, std::min(pairRows - 1, cfg.stage1MaskErodePx)) | 1;
        cv::Mat kErode = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(kx, ky));
        cv::erode(rawMask, innerMask, kErode, cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
        cv::Mat maskF;
        innerMask.convertTo(maskF, CV_32F, 1.0 / 255.0);
        cv::GaussianBlur(maskF, softMask32, cv::Size(15, 15), 4.0);
        if (!cfg.useWelch1DBacklash) {
            softMask32.convertTo(softMask64, CV_64F);
        }
    }

    // 预计算整幅水平 Sobel 梯度（避免 5 块 + 全宽重复做 2 次全图 Sobel！）
    std::vector<cv::Mat> evenGradFull(evenSmPlanes.size()), oddGradFull(oddSmPlanes.size());
    const int gradDepth = cfg.useWelch1DBacklash ? CV_32F : CV_64F;
    for (size_t p = 0; p < evenSmPlanes.size(); ++p) {
        cv::Sobel(evenSmPlanes[p], evenGradFull[p], gradDepth, 1, 0, 3);
        cv::Sobel(oddSmPlanes[p],  oddGradFull[p],  gradDepth, 1, 0, 3);
    }

    auto [xStart, xEnd] = findActiveHorizontalSpan(rawFloat, actTh);
    const int activeW = xEnd - xStart;
    const int numBlocks = std::max(1, std::min(cfg.stage1NumBlocks, activeW / 64));
    const int blockW = activeW / numBlocks;
    const double hardLimit = cfg.maxBacklashPx + cfg.backlashOverflowTolerancePx;

    std::vector<double> inRangeShifts, inRangeResps;
    std::vector<double> overflowShifts, overflowResps;
    inRangeShifts.reserve(numBlocks + 1);
    inRangeResps.reserve(numBlocks + 1);
    overflowShifts.reserve(numBlocks + 1);
    overflowResps.reserve(numBlocks + 1);
    int attemptedActiveBlocks = 0;

    auto evalStripe = [&](int bx, int bw, bool countAttempt) {
        if (bw < 32 || bx < 0 || bx + bw > W) return;
        cv::Rect blkRect(bx, 0, bw, pairRows);
        cv::Mat evenBlkRaw = evenAlignedY(blkRect);
        if (!isFullFovConfig(cfg)) {
            double maxV = 0.0;
            cv::minMaxLoc(evenBlkRaw, nullptr, &maxV);
            if (maxV <= actTh) return;
        }
        if (countAttempt) attemptedActiveBlocks++;

        // 过滤纯平坦/无纹理脱耦白噪块
        cv::Mat maskBlk;
        bool useMask = false;
        if (!innerMask.empty()) {
            maskBlk = innerMask(blkRect);
            const int nz = cv::countNonZero(maskBlk);
            if (nz >= std::max(64, static_cast<int>(0.08 * bw * pairRows))) {
                useMask = true;
            }
        }
        cv::Scalar mBlk, sBlk;
        if (useMask) cv::meanStdDev(evenBlkRaw, mBlk, sBlk, maskBlk);
        else         cv::meanStdDev(evenBlkRaw, mBlk, sBlk);
        if (!hasColor && sBlk[0] < 2.5) return;

        double shiftXEst = 0.0;
        double response = 0.0;

        if (cfg.useWelch1DBacklash) {
            std::vector<cv::Mat> oddBlks, evenBlks;
            oddBlks.reserve(evenGradFull.size());
            evenBlks.reserve(evenGradFull.size());
            cv::Mat wBlk = (useMask && !softMask32.empty()) ? softMask32(blkRect) : cv::Mat();
            for (size_t p = 0; p < evenGradFull.size(); ++p) {
                if (!wBlk.empty()) {
                    evenBlks.push_back(evenGradFull[p](blkRect).mul(wBlk));
                    oddBlks.push_back(oddGradFull[p](blkRect).mul(wBlk));
                } else {
                    evenBlks.push_back(evenGradFull[p](blkRect));
                    oddBlks.push_back(oddGradFull[p](blkRect));
                }
            }
            if (!welch1DHorizontalShift(oddBlks, evenBlks, shiftXEst, response)) return;
        } else {
            cv::Mat evenGradX = evenGradFull[0](blkRect).clone();
            cv::Mat oddGradX  = oddGradFull[0](blkRect).clone();
            if (useMask && !softMask64.empty()) {
                cv::Mat wBlk = softMask64(blkRect);
                evenGradX = evenGradX.mul(wBlk);
                oddGradX  = oddGradX.mul(wBlk);
            }
            cv::Mat hann;
            cv::createHanningWindow(hann, oddGradX.size(), CV_64F);
            cv::Point2d shift = cv::phaseCorrelate(oddGradX, evenGradX, hann, &response);
            shiftXEst = shift.x;
        }

        if (response < cfg.minPhaseResponse) return;

        if (std::abs(shiftXEst) <= hardLimit) {
            inRangeShifts.push_back(shiftXEst);
            inRangeResps.push_back(response);
        } else {
            overflowShifts.push_back(shiftXEst);
            overflowResps.push_back(response);
        }
    };

    for (int b = 0; b < numBlocks; ++b) {
        const int bx = xStart + b * blockW;
        const int bw = (b == numBlocks - 1) ? (xEnd - bx) : blockW;
        evalStripe(bx, bw, true);
    }
    // 全宽联合投票：对超大错位 (如 +60px) 消除窄块窗口截断与周期混叠
    if (numBlocks > 1 && activeW >= 128) {
        evalStripe(xStart, activeW, false);
    }

    if (outValidBlocks) *outValidBlocks = static_cast<int>(inRangeShifts.size());

    // [物理熔断 2002 判据]：明确测得奇偶行错位超出 maxBacklashPx + tol
    if (!overflowShifts.empty() && overflowShifts.size() >= inRangeShifts.size()) {
        if (outShiftX)           *outShiftX           = computeMedian(overflowShifts);
        if (outResponse)         *outResponse         = computeMedian(overflowResps);
        if (outSkipped)          *outSkipped          = false;
        if (outGuardrailTripped) *outGuardrailTripped = true;
        if (outOverflowDetected) *outOverflowDetected = true;
        return rawFloat.clone();
    }

    // 存在有效晶圆块，但全部响应不足或无纹理 -> 触发护栏告警 (3002)
    if (attemptedActiveBlocks > 0 && inRangeShifts.empty()) {
        if (outSkipped)          *outSkipped          = false;
        if (outGuardrailTripped) *outGuardrailTripped = true;
        return rawFloat.clone();
    }

    double shiftX = 0.0;
    double medResp = 0.0;
    if (!inRangeShifts.empty()) {
        shiftX  = computeMedian(inRangeShifts);
        medResp = computeMedian(inRangeResps);
    }

    if (outShiftX)   *outShiftX   = shiftX;
    if (outResponse) *outResponse = medResp;

    if (std::abs(shiftX) < cfg.minEffectiveShiftPx) {
        if (outSkipped) *outSkipped = true;
        return rawFloat.clone();
    }
    if (outSkipped) *outSkipped = false;

    cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
    M.at<double>(0, 0) = 1.0;
    M.at<double>(0, 2) = -shiftX;
    M.at<double>(1, 1) = 1.0;

    cv::Mat evenAligned;
    cv::warpAffine(evenImg, evenAligned, M, evenImg.size(),
                   cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    clampFloatInPlace(evenAligned, 0.0f, 255.0f);

    cv::Mat alignedFloat(H, W, CV_32FC1);
    for (int r = 0; r < H; ++r) {
        if ((r & 1) == 0) {
            evenAligned.row(r / 2).copyTo(alignedFloat.row(r));
        } else {
            oddImg.row(r / 2).copyTo(alignedFloat.row(r));
        }
    }

    // 同步对伪彩 RGB 偶数行施加完全相同的几何回程校正
    if (outAlignedColor3 && hasColor) {
        cv::Mat evenC(evenCount, W, CV_32FC3);
        cv::Mat oddC(oddCount, W, CV_32FC3);
        for (int r = 0; r < H; ++r) {
            if ((r & 1) == 0) colorFloat3->row(r).copyTo(evenC.row(r / 2));
            else              colorFloat3->row(r).copyTo(oddC.row(r / 2));
        }
        cv::Mat evenCAligned;
        const int interpFlag = (cfg.colorMode == ColorProcessMode::PRESERVE_PSEUDOCOLOR)
                             ? cv::INTER_LINEAR : cv::INTER_CUBIC;
        cv::warpAffine(evenC, evenCAligned, M, evenC.size(), interpFlag, cv::BORDER_REPLICATE);
        clampFloatInPlace(evenCAligned, 0.0f, 255.0f);

        cv::Mat outC(H, W, CV_32FC3);
        for (int r = 0; r < H; ++r) {
            if ((r & 1) == 0) evenCAligned.row(r / 2).copyTo(outC.row(r));
            else              oddC.row(r / 2).copyTo(outC.row(r));
        }
        *outAlignedColor3 = outC;
    }

    return alignedFloat;
}

// ============================================================================
// Stage 1：往复弓字形奇偶行锯齿对齐（V2.6: Welch 1D SCOT 加速 + Y向轴 + 全视野/伪彩支持）
// ============================================================================
cv::Mat alignBidirectionalScanlinesFloat(
    const cv::Mat& rawFloat,
    const WaferPreprocessConfig& cfg,
    double* outShiftX,
    double* outResponse,
    bool* outSkipped,
    bool* outGuardrailTripped,
    int* outValidBlocks,
    bool* outOverflowDetected)
{
    return alignBidirectionalScanlinesCore(
        rawFloat, nullptr, nullptr, cfg,
        outShiftX, outResponse, outSkipped, outGuardrailTripped, outValidBlocks, outOverflowDetected);
}

// ============================================================================
// Stage 1.5 (V2.6 新增)：Padfield 掩膜 FFT ZNCC 未知重叠量全局盲搜（5%~48% 任意重叠）
// ============================================================================
static CoarseOverlapEstimate estimateCoarseOverlapFFTCore(
    const cv::Mat& chUpperFloat,
    const cv::Mat& chLowerFloat,
    const cv::Mat* upperColor3,
    const cv::Mat* lowerColor3,
    const WaferPreprocessConfig& cfg)
{
    CoarseOverlapEstimate est;
    if (chUpperFloat.empty() || chLowerFloat.empty()) return est;
    const int H_u = chUpperFloat.rows, W_u = chUpperFloat.cols;
    const int H_l = chLowerFloat.rows, W_l = chLowerFloat.cols;
    const int minH = std::min(H_u, H_l);
    const int minW = std::min(W_u, W_l);
    if (minH < 24 || minW < 32) return est;

    const int minOvPx = std::max(16, static_cast<int>(std::floor(cfg.minOverlapRatio * minH)));
    const int maxOvPx = std::min(minH - 4, std::max(minOvPx + 4, static_cast<int>(std::ceil(cfg.maxOverlapRatio * minH))));
    const int S_u = std::min(H_u, maxOvPx);
    const int S_l = std::min(H_l, maxOvPx);

    // 选择整数降采样倍率，使上下条带严格等比例缩放（即使 W_u != W_l 也 0 尺度漂移）
    int ds = 1;
    if (minW >= 360 && std::min(S_u, S_l) >= 48) ds = 4;
    else if (minW >= 160 && std::min(S_u, S_l) >= 24) ds = 2;

    const int hu = S_u / ds, wu = W_u / ds;
    const int hl = S_l / ds, wl = W_l / ds;
    if (hu < 8 || hl < 8 || wu < 16 || wl < 16) return est;

    const int cropSu = hu * ds, cropWu = wu * ds;
    const int cropSl = hl * ds, cropWl = wl * ds;

    cv::Mat uStrip = chUpperFloat(cv::Rect(0, H_u - cropSu, cropWu, cropSu));
    cv::Mat lStrip = chLowerFloat(cv::Rect(0, 0,            cropWl, cropSl));

    cv::Mat uSmall, lSmall;
    if (ds > 1) {
        cv::resize(uStrip, uSmall, cv::Size(wu, hu), 0.0, 0.0, cv::INTER_AREA);
        cv::resize(lStrip, lSmall, cv::Size(wl, hl), 0.0, 0.0, cv::INTER_AREA);
    } else {
        uSmall = uStrip;
        lSmall = lStrip;
    }

    // 计算特征图（灰度 Sobel 梯度幅值，或伪彩 Di Zenzo 颜色张量梯度幅值）
    cv::Mat Fu, Fl;
    const bool useColorTensor = (upperColor3 && !upperColor3->empty() &&
                                 lowerColor3 && !lowerColor3->empty() &&
                                 upperColor3->size() == chUpperFloat.size() &&
                                 lowerColor3->size() == chLowerFloat.size());
    if (useColorTensor) {
        cv::Mat ucStrip = (*upperColor3)(cv::Rect(0, H_u - cropSu, cropWu, cropSu));
        cv::Mat lcStrip = (*lowerColor3)(cv::Rect(0, 0,            cropWl, cropSl));
        cv::Mat ucS, lcS;
        if (ds > 1) {
            cv::resize(ucStrip, ucS, cv::Size(wu, hu), 0.0, 0.0, cv::INTER_AREA);
            cv::resize(lcStrip, lcS, cv::Size(wl, hl), 0.0, 0.0, cv::INTER_AREA);
        } else {
            ucS = ucStrip;
            lcS = lcStrip;
        }
        Fu = computeColorTensorGradMag(ucS, 3, 0.8);
        Fl = computeColorTensorGradMag(lcS, 3, 0.8);
    } else if (cfg.useGradientForMatch) {
        auto gradMag = [](const cv::Mat& s) {
            cv::Mat sm, gx, gy, m;
            cv::GaussianBlur(s, sm, cv::Size(3, 3), 0.8);
            cv::Sobel(sm, gx, CV_32F, 1, 0, 3);
            cv::Sobel(sm, gy, CV_32F, 0, 1, 3);
            cv::magnitude(gx, gy, m);
            return m;
        };
        Fu = gradMag(uSmall);
        Fl = gradMag(lSmall);
    } else {
        Fu = uSmall.clone();
        Fl = lSmall.clone();
    }

    // 构造有效像素掩膜 Mu, Ml（剥离纯黑耦合水槽边界强阶跃梯度，满视野模式则全 1）
    const float actTh = effectiveActiveThreshold(cfg);
    cv::Mat Mu(hu, wu, CV_32FC1, cv::Scalar(1.0f));
    cv::Mat Ml(hl, wl, CV_32FC1, cv::Scalar(1.0f));
    if (!isFullFovConfig(cfg)) {
        cv::Mat mu8 = (uSmall > actTh);
        cv::Mat ml8 = (lSmall > actTh);
        cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::Mat muE, mlE;
        cv::erode(mu8, muE, k3);
        cv::erode(ml8, mlE, k3);
        if (cv::countNonZero(muE) >= 32) mu8 = muE;
        if (cv::countNonZero(mlE) >= 32) ml8 = mlE;
        mu8.convertTo(Mu, CV_32FC1, 1.0 / 255.0);
        ml8.convertTo(Ml, CV_32FC1, 1.0 / 255.0);
    }
    // 剔除 1px 图像边界 Sobel 伪边
    if (hu > 4 && wu > 4) {
        Mu.row(0).setTo(0.0f); Mu.row(hu - 1).setTo(0.0f);
        Mu.col(0).setTo(0.0f); Mu.col(wu - 1).setTo(0.0f);
    }
    if (hl > 4 && wl > 4) {
        Ml.row(0).setTo(0.0f); Ml.row(hl - 1).setTo(0.0f);
        Ml.col(0).setTo(0.0f); Ml.col(wl - 1).setTo(0.0f);
    }

    cv::Mat Au = Fu.mul(Mu), Al = Fl.mul(Ml);
    cv::Mat Au2 = Au.mul(Au), Al2 = Al.mul(Al);

    const int dftH = cv::getOptimalDFTSize(hu + hl - 1);
    const int dftW = cv::getOptimalDFTSize(wu + wl - 1);

    auto fwdDft = [&](const cv::Mat& src) -> cv::Mat {
        cv::Mat padded = cv::Mat::zeros(dftH, dftW, CV_32FC1);
        src.copyTo(padded(cv::Rect(0, 0, src.cols, src.rows)));
        cv::Mat F;
        cv::dft(padded, F, cv::DFT_COMPLEX_OUTPUT, src.rows);
        return F;
    };
    auto xcorr = [&](const cv::Mat& F1, const cv::Mat& F2) -> cv::Mat {
        cv::Mat prod, out;
        cv::mulSpectrums(F1, F2, prod, 0, true); // F1 * conj(F2)
        cv::idft(prod, out, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
        return out;
    };

    cv::Mat FMu = fwdDft(Mu), FAu = fwdDft(Au), FAu2 = fwdDft(Au2);
    cv::Mat FMl = fwdDft(Ml), FAl = fwdDft(Al), FAl2 = fwdDft(Al2);

    cv::Mat Nmap  = xcorr(FMu, FMl);
    cv::Mat S1map = xcorr(FAu, FMl);
    cv::Mat S2map = xcorr(FMu, FAl);
    cv::Mat Q1map = xcorr(FAu2, FMl);
    cv::Mat Q2map = xcorr(FMu, FAl2);
    cv::Mat Pmap  = xcorr(FAu, FAl);

    const int minOvS  = std::max(4, minOvPx / ds);
    const int maxOvS  = std::min({hu - 1, hl - 1, std::max(minOvS, maxOvPx / ds)});
    const int maxLatS = std::min(std::min(wu, wl) - 8,
                                 std::max(4, static_cast<int>(std::ceil(cfg.maxLateralShiftRatio * std::min(wu, wl)))));

    const int syMin = std::max(0, hu - maxOvS);
    const int syMax = std::min(hu - 1, hu - minOvS);
    if (syMin > syMax) return est;

    // 计算限定合法搜索窗口内的精确 Padfield 掩膜 ZNCC 响应面
    const int gridH = syMax - syMin + 1;
    const int gridW = 2 * maxLatS + 1;
    cv::Mat znccGrid(gridH, gridW, CV_32FC1, cv::Scalar(-1.0f));
    cv::Mat countGrid(gridH, gridW, CV_32SC1, cv::Scalar(0));

    for (int gy = 0; gy < gridH; ++gy) {
        const int sy = syMin + gy;
        const int ovS = hu - sy;
        const float* pN  = Nmap.ptr<float>(sy);
        const float* pS1 = S1map.ptr<float>(sy);
        const float* pS2 = S2map.ptr<float>(sy);
        const float* pQ1 = Q1map.ptr<float>(sy);
        const float* pQ2 = Q2map.ptr<float>(sy);
        const float* pP  = Pmap.ptr<float>(sy);
        float* pZ = znccGrid.ptr<float>(gy);
        int*   pC = countGrid.ptr<int>(gy);

        for (int gx = 0; gx < gridW; ++gx) {
            const int sx = gx - maxLatS;
            const int ix = (sx >= 0) ? sx : (dftW + sx);
            const double N = static_cast<double>(pN[ix]);
            const int ovWS = std::min(wu, sx + wl) - std::max(0, sx);
            const double minReqN = std::max(24.0, 0.08 * static_cast<double>(ovS) * std::max(1, ovWS));
            if (N < minReqN) continue;

            const double s1 = pS1[ix], s2 = pS2[ix];
            const double var1 = static_cast<double>(pQ1[ix]) - (s1 * s1) / N;
            const double var2 = static_cast<double>(pQ2[ix]) - (s2 * s2) / N;
            if (var1 <= 1e-2 || var2 <= 1e-2) continue;

            const double num = static_cast<double>(pP[ix]) - (s1 * s2) / N;
            const double z = num / std::sqrt(var1 * var2);
            if (std::isfinite(z)) {
                pZ[gx] = static_cast<float>(std::clamp(z, -1.0, 1.0));
                pC[gx] = static_cast<int>(std::round(N));
            }
        }
    }

    double bestVal = -1.0;
    cv::Point bestLoc(0, 0);
    cv::minMaxLoc(znccGrid, nullptr, &bestVal, nullptr, &bestLoc);
    if (bestVal < 0.25) return est;

    // 抑制主峰邻域，计算次峰差值以防周期性误锁
    const int suppR = std::max(2, 10 / ds);
    cv::Mat maskedGrid = znccGrid.clone();
    cv::Rect suppBox = cv::Rect(bestLoc.x - suppR, bestLoc.y - suppR, 2 * suppR + 1, 2 * suppR + 1)
                     & cv::Rect(0, 0, gridW, gridH);
    maskedGrid(suppBox).setTo(-1.0f);
    double secondVal = -1.0;
    cv::minMaxLoc(maskedGrid, nullptr, &secondVal);

    double subX = 0.0, subY = 0.0;
    parabolicSubpixel2D(znccGrid, bestLoc.x, bestLoc.y, subX, subY);

    const double syBest = static_cast<double>(syMin + bestLoc.y) + subY;
    const double sxBest = static_cast<double>(bestLoc.x - maxLatS) + subX;

    est.valid = true;
    est.overlapPx = std::clamp((static_cast<double>(hu) - syBest) * ds,
                               static_cast<double>(minOvPx), static_cast<double>(maxOvPx));
    est.lateralDx = sxBest * ds;
    est.znccScore = bestVal;
    est.peakMargin = bestVal - std::max(0.0, secondVal);
    est.validOverlapPixels = countGrid.at<int>(bestLoc.y, bestLoc.x) * ds * ds;
    return est;
}

CoarseOverlapEstimate estimateCoarseOverlapFFT(
    const cv::Mat& chUpperFloat,
    const cv::Mat& chLowerFloat,
    const WaferPreprocessConfig& cfg)
{
    return estimateCoarseOverlapFFTCore(chUpperFloat, chLowerFloat, nullptr, nullptr, cfg);
}

// ============================================================================
// V2.6 新增：2D 全局位姿图闭环加权最小二乘平差（消除 2x2 等闭环累积误差）
// ============================================================================
bool solveGlobalPoses2D(
    int numNodes,
    int anchorIdx,
    const std::vector<PoseEdge2D>& edges,
    std::vector<cv::Point2d>& outPoses,
    double* outMaxResidualPx)
{
    outPoses.assign(std::max(0, numNodes), cv::Point2d(0.0, 0.0));
    if (outMaxResidualPx) *outMaxResidualPx = 0.0;
    if (numNodes <= 0) return false;
    if (numNodes == 1) return true;
    if (edges.empty()) return false;

    const int anchor = std::clamp(anchorIdx, 0, numNodes - 1);
    const int M = numNodes - 1;
    std::vector<int> nodeToVar(numNodes, -1);
    int vIdx = 0;
    for (int i = 0; i < numNodes; ++i) {
        if (i != anchor) nodeToVar[i] = vIdx++;
    }

    // 构造拉普拉斯加权正规方程 A * x = bx, A * y = by
    cv::Mat A  = cv::Mat::zeros(M, M, CV_64FC1);
    cv::Mat bx = cv::Mat::zeros(M, 1, CV_64FC1);
    cv::Mat by = cv::Mat::zeros(M, 1, CV_64FC1);

    for (const auto& e : edges) {
        if (e.fromIdx < 0 || e.fromIdx >= numNodes || e.toIdx < 0 || e.toIdx >= numNodes || e.fromIdx == e.toIdx) {
            continue;
        }
        const double w = std::max(1e-4, e.weight);
        const int u = nodeToVar[e.fromIdx];
        const int v = nodeToVar[e.toIdx];
        // 误差项: (p_to - p_from - d)
        if (u >= 0) {
            A.at<double>(u, u) += w;
            bx.at<double>(u, 0) -= w * e.dx;
            by.at<double>(u, 0) -= w * e.dy;
        }
        if (v >= 0) {
            A.at<double>(v, v) += w;
            bx.at<double>(v, 0) += w * e.dx;
            by.at<double>(v, 0) += w * e.dy;
        }
        if (u >= 0 && v >= 0) {
            A.at<double>(u, v) -= w;
            A.at<double>(v, u) -= w;
        }
    }

    cv::Mat solX, solY;
    if (!cv::solve(A, bx, solX, cv::DECOMP_CHOLESKY) || !cv::solve(A, by, solY, cv::DECOMP_CHOLESKY)) {
        if (!cv::solve(A, bx, solX, cv::DECOMP_SVD) || !cv::solve(A, by, solY, cv::DECOMP_SVD)) {
            return false;
        }
    }

    for (int i = 0; i < numNodes; ++i) {
        if (i == anchor) {
            outPoses[i] = cv::Point2d(0.0, 0.0);
        } else {
            const int vi = nodeToVar[i];
            outPoses[i] = cv::Point2d(solX.at<double>(vi, 0), solY.at<double>(vi, 0));
        }
    }

    double maxRes = 0.0;
    for (const auto& e : edges) {
        if (e.fromIdx < 0 || e.fromIdx >= numNodes || e.toIdx < 0 || e.toIdx >= numNodes) continue;
        const double rx = (outPoses[e.toIdx].x - outPoses[e.fromIdx].x) - e.dx;
        const double ry = (outPoses[e.toIdx].y - outPoses[e.fromIdx].y) - e.dy;
        maxRes = std::max(maxRes, std::hypot(rx, ry));
    }
    if (outMaxResidualPx) *outMaxResidualPx = maxRes;
    return true;
}

// ============================================================================
// Stage 2：相邻通道重叠区多尺度多子块亚像素配准（2D二次峰值 + MAD置信加权 + 任意初值/不等尺寸/伪彩张量梯度）
// ============================================================================
static cv::Point2d calcChannelOverlapOffsetCore(
    const cv::Mat& chUpperFloat,
    const cv::Mat& chLowerFloat,
    const cv::Mat* upperColor3,
    const cv::Mat* lowerColor3,
    const WaferPreprocessConfig& cfg,
    const cv::Point2d& fallbackOffset,
    ChannelDiagInfo* outDiag,
    int overrideNominalOverlapY,
    const cv::Point2d& initLateralGuess)
{
    const int H_up = chUpperFloat.rows;
    const int H_lo = chLowerFloat.rows;
    const int ovY  = std::min({(overrideNominalOverlapY > 0) ? overrideNominalOverlapY : cfg.nominalOverlapY,
                               H_up, H_lo});
    const int initDxInt = static_cast<int>(std::round(initLateralGuess.x));
    const int uX0 = std::max(0, initDxInt);
    const int lX0 = std::max(0, -initDxInt);
    const int W   = std::min(chUpperFloat.cols - uX0, chLowerFloat.cols - lX0);

    const int mX   = std::min(cfg.searchMarginX, std::max(0, (W - 24) / 2));
    const int mY   = std::min(cfg.searchMarginY, std::max(0, (ovY - 8) / 2));

    auto fillFallback = [&](bool usedCoarse) {
        if (outDiag) {
            outDiag->overlapOffset      = fallbackOffset;
            outDiag->matchConfidence    = 0.0;
            outDiag->matchPeakMargin    = 0.0;
            outDiag->validSubBlocks     = 0;
            outDiag->estimatedTiltDeg   = 0.0;
            outDiag->tiltFitRmsPx       = 99.0;
            outDiag->usedCoarseMatch    = usedCoarse;
            outDiag->usedFallbackOffset = true;
        }
        return fallbackOffset;
    };

    if (ovY <= 2 * mY + 4 || W <= 2 * mX + 16 || H_up < ovY || H_lo < ovY) {
        return fillFallback(false);
    }

    const cv::Rect upRect(uX0, H_up - ovY, W, ovY);
    const cv::Rect loRect(lX0, 0,          W, ovY);
    cv::Mat upperBand = chUpperFloat(upRect);
    cv::Mat lowerBand = chLowerFloat(loRect);
    const float actTh = effectiveActiveThreshold(cfg);

    const bool useColorTensor = (upperColor3 && !upperColor3->empty() &&
                                 lowerColor3 && !lowerColor3->empty() &&
                                 upperColor3->size() == chUpperFloat.size() &&
                                 lowerColor3->size() == chLowerFloat.size());
    cv::Mat upColorFeat, loColorFeat;
    if (useColorTensor) {
        upColorFeat = computeColorTensorGradMag((*upperColor3)(upRect), 5, 1.2);
        loColorFeat = computeColorTensorGradMag((*lowerColor3)(loRect), 5, 1.2);
    }

    // 1. 全分辨率多子块梯度匹配
    SubBlockMatchList matched = runSubBlockMatchAtScale(
        upperBand, lowerBand, mX, mY,
        cfg.stage2NumSubBlocks, cfg.stage2MinBlockWidth,
        cfg.minMatchConfidence, cfg.minPeakMargin,
        5, 1.2, 3, cfg.useGradientForMatch, actTh, cfg.stage2MinActiveRatio,
        useColorTensor ? &upColorFeat : nullptr,
        useColorTensor ? &loColorFeat : nullptr);

    bool usedCoarse = false;
    const int reqBlocks = std::min(cfg.minValidSubBlocks, std::max(1, matched.numBlocks));

    // 2. 若空间相关粗散斑导致全分辨率有效子块不足，自动启用 2x 降采样粗尺度梯度匹配
    if (static_cast<int>(matched.dxList.size()) < reqBlocks &&
        cfg.enableCoarseFallback && ovY >= 32 && W >= 128)
    {
        cv::Mat ub2, lb2;
        cv::resize(upperBand, ub2, cv::Size(W / 2, ovY / 2), 0.0, 0.0, cv::INTER_AREA);
        cv::resize(lowerBand, lb2, cv::Size(W / 2, ovY / 2), 0.0, 0.0, cv::INTER_AREA);

        cv::Mat upC2Feat, loC2Feat;
        if (useColorTensor) {
            cv::Mat uc2, lc2;
            cv::resize((*upperColor3)(upRect), uc2, cv::Size(W / 2, ovY / 2), 0.0, 0.0, cv::INTER_AREA);
            cv::resize((*lowerColor3)(loRect), lc2, cv::Size(W / 2, ovY / 2), 0.0, 0.0, cv::INTER_AREA);
            upC2Feat = computeColorTensorGradMag(uc2, 5, 1.0);
            loC2Feat = computeColorTensorGradMag(lc2, 5, 1.0);
        }

        const int mX2 = std::max(4, (mX + 1) / 2);
        const int mY2 = std::max(3, (mY + 1) / 2);
        const int minW2 = std::max(48, cfg.stage2MinBlockWidth / 2);

        SubBlockMatchList coarseMatched = runSubBlockMatchAtScale(
            ub2, lb2, mX2, mY2,
            cfg.stage2NumSubBlocks, minW2,
            cfg.coarseMinMatchConfidence, cfg.coarseMinPeakMargin,
            5, 1.0, 2, cfg.useGradientForMatch, actTh, cfg.stage2MinActiveRatio,
            useColorTensor ? &upC2Feat : nullptr,
            useColorTensor ? &loC2Feat : nullptr);

        const int reqCoarse = std::min(cfg.minValidSubBlocks, std::max(1, coarseMatched.numBlocks));
        if (static_cast<int>(coarseMatched.dxList.size()) >= reqCoarse) {
            for (double& v : coarseMatched.dxList)      v *= 2.0;
            for (double& v : coarseMatched.dyList)      v *= 2.0;
            for (double& v : coarseMatched.centerXList) v *= 2.0;
            matched = std::move(coarseMatched);
            usedCoarse = true;
        }
    }

    if (static_cast<int>(matched.dxList.size()) < reqBlocks) {
        return fillFallback(usedCoarse);
    }

    // 3. [V2.6 升级] MAD 剔除离群子块后的置信度加权融合（降低方差同时保持中位数级抗差性）
    const size_t K = matched.dxList.size();
    std::vector<double> dxMedVec = matched.dxList;
    std::vector<double> dyMedVec = matched.dyList;
    const double medDx = computeMedian(dxMedVec);
    const double medDy = computeMedian(dyMedVec);
    const double medConf = computeMedian(matched.confList);
    const double medMarg = computeMedian(matched.marginList);

    std::vector<double> absDx(K), absDy(K);
    for (size_t k = 0; k < K; ++k) {
        absDx[k] = std::abs(matched.dxList[k] - medDx);
        absDy[k] = std::abs(matched.dyList[k] - medDy);
    }
    const double thrDx = std::max(0.5, 2.5 * 1.4826 * computeMedian(absDx));
    const double thrDy = std::max(0.5, 2.5 * 1.4826 * computeMedian(absDy));

    double sumWx = 0.0, sumDx = 0.0, sumWy = 0.0, sumDy = 0.0;
    for (size_t k = 0; k < K; ++k) {
        const double w = std::max(0.05, matched.confList[k] * (0.1 + matched.marginList[k]));
        if (std::abs(matched.dxList[k] - medDx) <= thrDx) {
            sumWx += w;
            sumDx += w * matched.dxList[k];
        }
        if (std::abs(matched.dyList[k] - medDy) <= thrDy) {
            sumWy += w;
            sumDy += w * matched.dyList[k];
        }
    }
    double finalDx = (sumWx > 1e-6) ? (sumDx / sumWx) : medDx;
    double finalDy = (sumWy > 1e-6) ? (sumDy / sumWy) : medDy;

    // 4. Huber 鲁棒直线拟合 (centerX_k + uX0, dy_k) 计算探头微倾斜角与拟合残差 RMS
    double tiltDeg = 0.0;
    double tiltRms = 99.0;
    if (K >= static_cast<size_t>(std::max(2, cfg.minTiltSubBlocks))) {
        std::vector<double> cxAbs(K);
        for (size_t k = 0; k < K; ++k) cxAbs[k] = matched.centerXList[k] + uX0;

        double meanX = std::accumulate(cxAbs.begin(), cxAbs.end(), 0.0) / K;
        double meanY = std::accumulate(matched.dyList.begin(), matched.dyList.end(), 0.0) / K;
        double num = 0.0, den = 0.0;
        for (size_t k = 0; k < K; ++k) {
            const double dx = cxAbs[k] - meanX;
            num += dx * (matched.dyList[k] - meanY);
            den += dx * dx;
        }
        if (den > 1e3) {
            double slope = num / den;
            double inter = meanY - slope * meanX;
            for (int it = 0; it < 5; ++it) {
                double sw = 0.0, swx = 0.0, swy = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    const double r = std::abs(matched.dyList[k] - (slope * cxAbs[k] + inter));
                    const double w = (r <= 0.6) ? 1.0 : (0.6 / r);
                    sw  += w;
                    swx += w * cxAbs[k];
                    swy += w * matched.dyList[k];
                }
                if (sw < 1e-6) break;
                const double wx = swx / sw;
                const double wy = swy / sw;
                double n2 = 0.0, d2 = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    const double r = std::abs(matched.dyList[k] - (slope * cxAbs[k] + inter));
                    const double w = (r <= 0.6) ? 1.0 : (0.6 / r);
                    const double dx = cxAbs[k] - wx;
                    n2 += w * dx * (matched.dyList[k] - wy);
                    d2 += w * dx * dx;
                }
                if (d2 < 1e3) break;
                slope = n2 / d2;
                inter = wy - slope * wx;
            }
            tiltDeg = std::atan(slope) * 180.0 / CV_PI;
            double sqSum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                const double res = matched.dyList[k] - (slope * cxAbs[k] + inter);
                sqSum += res * res;
            }
            tiltRms = std::sqrt(sqSum / static_cast<double>(K));
            if (tiltRms <= cfg.maxTiltFitRmsPx) {
                finalDy = slope * (0.5 * chUpperFloat.cols) + inter;
            }
        }
    }

    // 还原初值横向偏移量
    finalDx += static_cast<double>(initDxInt);

    if (outDiag) {
        outDiag->overlapOffset      = cv::Point2d(finalDx, finalDy);
        outDiag->matchConfidence    = medConf;
        outDiag->matchPeakMargin    = medMarg;
        outDiag->validSubBlocks     = static_cast<int>(K);
        outDiag->estimatedTiltDeg   = tiltDeg;
        outDiag->tiltFitRmsPx       = tiltRms;
        outDiag->usedCoarseMatch    = usedCoarse;
        outDiag->usedFallbackOffset = false;
    }
    return cv::Point2d(finalDx, finalDy);
}

cv::Point2d calcChannelOverlapOffsetFloat(
    const cv::Mat& chUpperFloat,
    const cv::Mat& chLowerFloat,
    const WaferPreprocessConfig& cfg,
    const cv::Point2d& fallbackOffset,
    ChannelDiagInfo* outDiag,
    int overrideNominalOverlapY,
    const cv::Point2d& initLateralGuess)
{
    return calcChannelOverlapOffsetCore(
        chUpperFloat, chLowerFloat, nullptr, nullptr, cfg, fallbackOffset, outDiag,
        overrideNominalOverlapY, initLateralGuess);
}

// ============================================================================
// Stage 2.5：探头阵列微倾斜刚体旋转纠偏（支持满视野 BORDER_REPLICATE 防黑角伪边）
// ============================================================================
std::vector<cv::Mat> deTiltChannelsFloat(
    const std::vector<cv::Mat>& alignedChannelsFloat,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags,
    bool* outAnyRotated)
{
    const int N = static_cast<int>(alignedChannelsFloat.size());
    std::vector<cv::Mat> outChannels(N);
    if (outAnyRotated) *outAnyRotated = false;
    if (N == 0) return outChannels;

    if (!cfg.enableTiltCorrection || N < 2 || !inOutDiags || static_cast<int>(inOutDiags->size()) != N) {
        for (int i = 0; i < N; ++i) outChannels[i] = alignedChannelsFloat[i].clone();
        return outChannels;
    }

    std::vector<double> relTilts(N - 1, 0.0);
    for (int i = 0; i < N - 1; ++i) {
        const auto& d = (*inOutDiags)[i + 1];
        const double minTrigger = d.usedCoarseMatch ? std::max(cfg.minTiltCorrectDeg, 0.12) : cfg.minTiltCorrectDeg;
        if (!d.usedFallbackOffset &&
            d.validSubBlocks >= cfg.minTiltSubBlocks &&
            d.tiltFitRmsPx <= cfg.maxTiltFitRmsPx &&
            std::abs(d.estimatedTiltDeg) >= minTrigger &&
            std::abs(d.estimatedTiltDeg) <= cfg.maxTiltCorrectDeg)
        {
            relTilts[i] = d.estimatedTiltDeg;
        }
    }

    const int refIdx = std::clamp(cfg.refChannelIdx, 0, N - 1);
    std::vector<double> globalTilts(N, 0.0);
    for (int i = refIdx + 1; i < N; ++i) {
        globalTilts[i] = globalTilts[i - 1] + relTilts[i - 1];
    }
    for (int i = refIdx - 1; i >= 0; --i) {
        globalTilts[i] = globalTilts[i + 1] - relTilts[i];
    }

    const int borderMode = isFullFovConfig(cfg) ? cv::BORDER_REPLICATE : cv::BORDER_CONSTANT;
    bool anyRotated = false;
    for (int i = 0; i < N; ++i) {
        const double ang = globalTilts[i];
        if (std::abs(ang) >= cfg.minTiltCorrectDeg && std::abs(ang) <= cfg.maxTiltCorrectDeg) {
            const int H = alignedChannelsFloat[i].rows;
            const int W = alignedChannelsFloat[i].cols;
            cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(0.5f * W, 0.5f * H), -ang, 1.0);
            cv::Mat rotated;
            cv::warpAffine(alignedChannelsFloat[i], rotated, M, cv::Size(W, H),
                           cv::INTER_CUBIC, borderMode, cv::Scalar::all(0.0));
            clampFloatInPlace(rotated, 0.0f, 255.0f);
            outChannels[i] = rotated;
            (*inOutDiags)[i].appliedDeTiltDeg = ang;
            anyRotated = true;
        } else {
            outChannels[i] = alignedChannelsFloat[i].clone();
            (*inOutDiags)[i].appliedDeTiltDeg = 0.0;
        }
    }

    if (outAnyRotated) *outAnyRotated = anyRotated;
    return outChannels;
}

// ============================================================================
// Stage 3：多通道鲁棒线性灰度归一化 + 1D 水距斜坡补偿（中间通道双向传递）
// ============================================================================
std::vector<cv::Mat> normalizeChannelGrayscaleFloat(
    const std::vector<cv::Mat>& alignedChannelsFloat,
    const std::vector<cv::Point2d>& relativeOffsets,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags)
{
    const int N = static_cast<int>(alignedChannelsFloat.size());
    std::vector<cv::Mat> normChannels(N);
    if (N == 0) return normChannels;

    const int refIdx = std::clamp(cfg.refChannelIdx, 0, N - 1);
    normChannels[refIdx] = alignedChannelsFloat[refIdx].clone();
    if (inOutDiags && static_cast<int>(inOutDiags->size()) == N) {
        (*inOutDiags)[refIdx].normGain = 1.0;
        (*inOutDiags)[refIdx].normBias = 0.0;
        (*inOutDiags)[refIdx].shadingIntercept = 0.0;
        (*inOutDiags)[refIdx].shadingSlope = 0.0;
        (*inOutDiags)[refIdx].usedFallbackNorm = false;
    }

    auto getFallbackGB = [&](int idx) -> GainBiasParam {
        if (idx >= 0 && idx < static_cast<int>(cfg.fallbackGainBias.size())) {
            return cfg.fallbackGainBias[idx];
        }
        return GainBiasParam{1.0, 0.0};
    };

    // 1. 从基准通道向下传递 (refIdx -> N-1)
    for (int i = refIdx + 1; i < N; ++i) {
        cv::Point2d offset(
            relativeOffsets[i - 1].x,
            alignedChannelsFloat[i - 1].rows - cfg.nominalOverlapY + relativeOffsets[i - 1].y
        );
        double g = 1.0, b = 0.0, s0 = 0.0, s1 = 0.0;
        bool fb = false;
        normChannels[i] = normalizeSinglePairFloat(
            normChannels[i - 1], alignedChannelsFloat[i], offset, cfg, getFallbackGB(i), g, b, s0, s1, fb);
        if (inOutDiags && static_cast<int>(inOutDiags->size()) == N) {
            (*inOutDiags)[i].normGain = g;
            (*inOutDiags)[i].normBias = b;
            (*inOutDiags)[i].shadingIntercept = s0;
            (*inOutDiags)[i].shadingSlope = s1;
            (*inOutDiags)[i].usedFallbackNorm = fb;
        }
    }

    // 2. 从基准通道向上传递 (refIdx -> 0)
    for (int i = refIdx - 1; i >= 0; --i) {
        cv::Point2d offset(
            -relativeOffsets[i].x,
            -(alignedChannelsFloat[i].rows - cfg.nominalOverlapY + relativeOffsets[i].y)
        );
        double g = 1.0, b = 0.0, s0 = 0.0, s1 = 0.0;
        bool fb = false;
        normChannels[i] = normalizeSinglePairFloat(
            normChannels[i + 1], alignedChannelsFloat[i], offset, cfg, getFallbackGB(i), g, b, s0, s1, fb);
        if (inOutDiags && static_cast<int>(inOutDiags->size()) == N) {
            (*inOutDiags)[i].normGain = g;
            (*inOutDiags)[i].normBias = b;
            (*inOutDiags)[i].shadingIntercept = s0;
            (*inOutDiags)[i].shadingSlope = s1;
            (*inOutDiags)[i].usedFallbackNorm = fb;
        }
    }

    return normChannels;
}

// ============================================================================
// Stage 3.5 (V2.3 升级)：双尺度分通道 SNR 估计与粗细散斑自适应保边噪声均衡
// ============================================================================
ChannelNoiseEstimate estimateChannelNoiseAndSnrFloat(
    const cv::Mat& chFloat,
    const WaferPreprocessConfig& cfg)
{
    ChannelNoiseEstimate est;
    if (chFloat.empty() || chFloat.type() != CV_32FC1 || chFloat.rows < 16 || chFloat.cols < 16) {
        return est;
    }

    // 1. 全分辨率细尺度 Immerkaer 估噪（精准测像素级电子白噪声）
    double sigFine = 0.0, sigMed = 0.0;
    if (!estimateImmerkaerAtScale(chFloat, 5, cfg.minValidGray, cfg.maxValidGray,
                                  cfg.snrFlatGradPercentile, sigFine, sigMed))
    {
        return est;
    }

    // 2. [V2.3 新增] 2x 降采样（INTER_AREA 盒平均）粗尺度 Immerkaer 估噪：
    //    - 对白噪声：2x2 平均后 std 变为 0.5*sigma，乘以 2.0 与 sigFine 严格 1:1 吻合；
    //    - 对焦斑尺度空间相关散斑：下采样把相关长度压缩一半，有效还原被 3x3 核低估的粗散斑能量！
    double sigCoarse = sigFine;
    if (chFloat.rows >= 32 && chFloat.cols >= 32) {
        cv::Mat chDown2;
        cv::resize(chFloat, chDown2, cv::Size(chFloat.cols / 2, chFloat.rows / 2), 0.0, 0.0, cv::INTER_AREA);
        double sigD2 = 0.0, medD2 = 0.0;
        if (estimateImmerkaerAtScale(chDown2, 3, cfg.minValidGray, cfg.maxValidGray,
                                     cfg.snrFlatGradPercentile, sigD2, medD2))
        {
            sigCoarse = 2.0 * sigD2;
        }
    }

    const double sigEff     = std::max(sigFine, sigCoarse);
    const double coarseness = sigCoarse / std::max(sigFine, 0.25);
    const double snrDb      = 20.0 * std::log10(std::max(sigMed, 1e-3) / std::max(sigEff, 1e-3));

    est.noiseSigmaFine   = sigFine;
    est.noiseSigmaCoarse = sigCoarse;
    est.noiseSigma       = sigEff;
    est.coarsenessRatio  = coarseness;
    est.signalMedian     = sigMed;
    est.snrDb            = snrDb;
    est.valid            = true;
    return est;
}

std::vector<cv::Mat> equalizeChannelNoiseFloat(
    const std::vector<cv::Mat>& normChannelsFloat,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags,
    double* outTargetSigma)
{
    const int N = static_cast<int>(normChannelsFloat.size());
    std::vector<cv::Mat> eqChannels(N);
    if (outTargetSigma) *outTargetSigma = 0.0;
    if (N == 0) return eqChannels;

    // 1. 并发估计每个通道在 Stage 3 归一化之后的双尺度噪声与 SNR
    std::vector<ChannelNoiseEstimate> initEsts(N);
    cv::parallel_for_(cv::Range(0, N), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) {
            initEsts[i] = estimateChannelNoiseAndSnrFloat(normChannelsFloat[i], cfg);
        }
    });

    if (inOutDiags && static_cast<int>(inOutDiags->size()) == N) {
        for (int i = 0; i < N; ++i) {
            (*inOutDiags)[i].signalMedianGray       = initEsts[i].signalMedian;
            (*inOutDiags)[i].noiseSigmaFineBefore   = initEsts[i].noiseSigmaFine;
            (*inOutDiags)[i].noiseSigmaCoarseBefore = initEsts[i].noiseSigmaCoarse;
            (*inOutDiags)[i].coarsenessBefore       = initEsts[i].coarsenessRatio;
            (*inOutDiags)[i].noiseSigmaBefore       = initEsts[i].noiseSigma;
            (*inOutDiags)[i].noiseSigmaAfter        = initEsts[i].noiseSigma;
            (*inOutDiags)[i].snrDbBefore            = initEsts[i].snrDb;
            (*inOutDiags)[i].snrDbAfter             = initEsts[i].snrDb;
            (*inOutDiags)[i].noiseEqPasses          = 0;
            (*inOutDiags)[i].noiseEqBlendAlpha      = 0.0;
            (*inOutDiags)[i].noiseEqApplied         = false;
        }
    }

    if (!cfg.enableSnrEqualization || N == 1) {
        for (int i = 0; i < N; ++i) eqChannels[i] = normChannelsFloat[i].clone();
        if (outTargetSigma && initEsts[0].valid) *outTargetSigma = initEsts[0].noiseSigma;
        return eqChannels;
    }

    // 2. 确定全局目标噪声底 sigmaTarget
    double sigmaTarget = 0.0;
    const int refIdx = std::clamp(cfg.refChannelIdx, 0, N - 1);
    if (cfg.snrUseRefAsTarget && initEsts[refIdx].valid && initEsts[refIdx].noiseSigma > 0.1) {
        sigmaTarget = initEsts[refIdx].noiseSigma;
    } else {
        double minValidSigma = 1e9;
        for (int i = 0; i < N; ++i) {
            if (initEsts[i].valid && initEsts[i].noiseSigma > 0.1) {
                minValidSigma = std::min(minValidSigma, initEsts[i].noiseSigma);
            }
        }
        if (minValidSigma < 1e8) sigmaTarget = minValidSigma;
    }

    if (outTargetSigma) *outTargetSigma = sigmaTarget;
    if (sigmaTarget <= 0.1) {
        for (int i = 0; i < N; ++i) eqChannels[i] = normChannelsFloat[i].clone();
        return eqChannels;
    }

    // 3. 通道级并发执行粗细散斑自适应保边均衡
    const float actTh = effectiveActiveThreshold(cfg);
    const int maxPasses = std::max(1, cfg.snrMaxPasses);

    cv::parallel_for_(cv::Range(0, N), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) {
            const auto& est0 = initEsts[i];
            if (!est0.valid ||
                est0.noiseSigma <= sigmaTarget * (1.0 + cfg.snrToleranceRatio) ||
                (est0.noiseSigma - sigmaTarget) < cfg.snrMinExcessSigma)
            {
                eqChannels[i] = normChannelsFloat[i].clone();
                continue;
            }

            cv::Mat cur = normChannelsFloat[i].clone();
            ChannelNoiseEstimate curEst = est0;
            double curSigma      = est0.noiseSigma;
            double curCoarseness = est0.coarsenessRatio;
            int passesUsed = 0;
            double finalAlpha = 0.0;

            for (int p = 0; p < maxPasses; ++p) {
                if (curSigma <= sigmaTarget * (1.0 + cfg.snrToleranceRatio) ||
                    (curSigma - sigmaTarget) < cfg.snrMinExcessSigma)
                {
                    break;
                }

                const double sigmaExcess = std::sqrt(std::max(0.0, curSigma * curSigma - sigmaTarget * sigmaTarget));
                const bool isCoarseSpeckle = (curCoarseness > cfg.snrCoarsenessThreshold);

                // 空间相关粗散斑自动切换大空间核 (d=9)，同时压紧灰度域上限保护弱对比度微空洞
                int d = 5;
                double sigmaColor = 20.0;
                double sigmaSpace = 2.0;
                if (isCoarseSpeckle) {
                    d = 9;
                    sigmaColor = std::clamp(cfg.snrBilateralColorScale * sigmaExcess,
                                            12.0, std::min(cfg.snrMaxSigmaColor, cfg.snrCoarseMaxSigmaColor));
                    sigmaSpace = std::clamp(2.8 + 0.45 * sigmaExcess, 3.0, 7.0);
                } else {
                    d = (sigmaExcess > 6.5) ? 7 : 5;
                    sigmaColor = std::clamp(cfg.snrBilateralColorScale * sigmaExcess, 10.0, cfg.snrMaxSigmaColor);
                    sigmaSpace = std::clamp(1.2 + 0.30 * sigmaExcess, 1.5, 4.5);
                }

                cv::Mat den;
                cv::bilateralFilter(cur, den, d, sigmaColor, sigmaSpace);
                cv::Mat cand = blendActiveFloat(cur, den, 1.0f, actTh);

                ChannelNoiseEstimate denEst = estimateChannelNoiseAndSnrFloat(cand, cfg);
                ++passesUsed;
                if (!denEst.valid || denEst.noiseSigma >= curSigma * 0.98) {
                    break;
                }

                if (denEst.noiseSigma < sigmaTarget) {
                    double alpha = std::clamp(
                        (curSigma - sigmaTarget) / std::max(curSigma - denEst.noiseSigma, 1e-3),
                        0.0, 1.0);
                    cv::Mat blended = blendActiveFloat(cur, cand, static_cast<float>(alpha), actTh);
                    ChannelNoiseEstimate bEst = estimateChannelNoiseAndSnrFloat(blended, cfg);

                    if (bEst.valid && std::abs(bEst.noiseSigma - sigmaTarget) > 0.25 &&
                        std::abs(bEst.noiseSigma - denEst.noiseSigma) > 1e-3)
                    {
                        double alpha2 = alpha;
                        if (bEst.noiseSigma > sigmaTarget) {
                            alpha2 = alpha + (1.0 - alpha) * (bEst.noiseSigma - sigmaTarget)
                                           / std::max(bEst.noiseSigma - denEst.noiseSigma, 1e-3);
                        } else {
                            alpha2 = alpha * (curSigma - sigmaTarget)
                                           / std::max(curSigma - bEst.noiseSigma, 1e-3);
                        }
                        alpha = std::clamp(alpha2, 0.0, 1.0);
                        blended = blendActiveFloat(cur, cand, static_cast<float>(alpha), actTh);
                        bEst = estimateChannelNoiseAndSnrFloat(blended, cfg);
                    }

                    cur = blended;
                    curEst = bEst.valid ? bEst : curEst;
                    curSigma = curEst.noiseSigma;
                    finalAlpha = alpha;
                    break;
                } else {
                    cur = cand;
                    curEst = denEst;
                    curSigma = denEst.noiseSigma;
                    curCoarseness = denEst.coarsenessRatio;
                    finalAlpha = 1.0;
                }
            }

            eqChannels[i] = cur;
            // [V2.6 性能优化] 直接复用闭环最终轮已测得的 curEst，消除冗余全图双尺度估噪
            if (inOutDiags && static_cast<int>(inOutDiags->size()) == N) {
                (*inOutDiags)[i].noiseSigmaAfter   = curEst.valid ? curEst.noiseSigma : curSigma;
                (*inOutDiags)[i].snrDbAfter        = curEst.valid ? curEst.snrDb : est0.snrDb;
                (*inOutDiags)[i].noiseEqPasses     = passesUsed;
                (*inOutDiags)[i].noiseEqBlendAlpha = finalAlpha;
                (*inOutDiags)[i].noiseEqApplied    = (passesUsed > 0);
            }
        }
    });

    return eqChannels;
}

// ============================================================================
// Stage 4：局部 ROI 亚像素拼接（V2.6: 无偏小数缝对齐 + DP 最优硬缝 + 伪彩 RGB + 2D 全局拼接）
// ============================================================================
static bool stitchChannelsLocalROIGeneric(
    const std::vector<cv::Mat>& normChannelsFloat,
    const std::vector<cv::Point2d>& relativeOffsets,
    const WaferPreprocessConfig& cfg,
    cv::Mat& outDetectFloat,
    cv::Mat& outDisplayFloat,
    cv::Mat& outCoverageMap,
    std::vector<cv::Point2d>* outGlobalPoses,
    std::string* outErr)
{
    const int N = static_cast<int>(normChannelsFloat.size());
    if (N < 1 || static_cast<int>(relativeOffsets.size()) != N - 1) {
        if (outErr) *outErr = "Stage 4 输入通道数与偏移量数量不匹配";
        return false;
    }
    const int chCnt = normChannelsFloat[0].channels();
    if (chCnt != 1 && chCnt != 3) {
        if (outErr) *outErr = "Stage 4 仅支持 1 通道或 3 通道浮点图像";
        return false;
    }

    std::vector<cv::Point2d> globalPos(N, cv::Point2d(0.0, 0.0));
    for (int i = 1; i < N; ++i) {
        globalPos[i].x = globalPos[i - 1].x + relativeOffsets[i - 1].x;
        globalPos[i].y = globalPos[i - 1].y + normChannelsFloat[i - 1].rows
                       - cfg.nominalOverlapY + relativeOffsets[i - 1].y;
    }

    double minX = 0.0, minY = 0.0, maxX = 0.0, maxY = 0.0;
    for (int i = 0; i < N; ++i) {
        minX = std::min(minX, globalPos[i].x);
        minY = std::min(minY, globalPos[i].y);
    }
    for (int i = 0; i < N; ++i) {
        globalPos[i].x -= minX;
        globalPos[i].y -= minY;
        maxX = std::max(maxX, globalPos[i].x + normChannelsFloat[i].cols);
        maxY = std::max(maxY, globalPos[i].y + normChannelsFloat[i].rows);
    }
    if (outGlobalPoses) *outGlobalPoses = globalPos;

    const int canvasW = static_cast<int>(std::ceil(maxX));
    const int canvasH = static_cast<int>(std::ceil(maxY));
    if (canvasW <= 0 || canvasH <= 0) {
        if (outErr) *outErr = "Stage 4 计算出的画布尺寸非法";
        return false;
    }

    const int matType = (chCnt == 1) ? CV_32FC1 : CV_32FC3;
    const int interpFlag = (chCnt == 3 && cfg.colorMode == ColorProcessMode::PRESERVE_PSEUDOCOLOR)
                         ? cv::INTER_LINEAR : cv::INTER_CUBIC;

    // 1. 并发预变形所有通道（使用 lround 最近整点 + sub in [-0.5, +0.5]，消除 +1px 边缘伪延展）
    std::vector<cv::Mat> warpedLocals(N);
    std::vector<int> intXs(N, 0), intYs(N, 0), localWs(N, 0), localHs(N, 0);
    cv::parallel_for_(cv::Range(0, N), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) {
            const int H = normChannelsFloat[i].rows;
            const int W = normChannelsFloat[i].cols;
            const int ix = std::clamp(static_cast<int>(std::lround(globalPos[i].x)), 0, std::max(0, canvasW - W));
            const int iy = std::clamp(static_cast<int>(std::lround(globalPos[i].y)), 0, std::max(0, canvasH - H));
            const double subX = globalPos[i].x - ix;
            const double subY = globalPos[i].y - iy;
            const int lw = std::min(W, canvasW - ix);
            const int lh = std::min(H, canvasH - iy);
            intXs[i] = ix; intYs[i] = iy; localWs[i] = lw; localHs[i] = lh;
            if (lw <= 0 || lh <= 0) continue;

            if (std::abs(subX) > 1e-4 || std::abs(subY) > 1e-4) {
                cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
                M.at<double>(0, 0) = 1.0;
                M.at<double>(0, 2) = subX;
                M.at<double>(1, 1) = 1.0;
                M.at<double>(1, 2) = subY;
                cv::warpAffine(normChannelsFloat[i], warpedLocals[i], M, cv::Size(lw, lh),
                               interpFlag, cv::BORDER_REPLICATE);
                clampFloatInPlace(warpedLocals[i], 0.0f, 255.0f);
            } else {
                warpedLocals[i] = normChannelsFloat[i](cv::Rect(0, 0, lw, lh));
            }
        }
    });

    // 2. 如启用 MIN_ERROR_SEAM，预先在每条重叠带求解 1D 动态规划最小代价硬缝（<0.5ms/条）
    std::vector<std::vector<int>> dpSeamGlobalY(N);
    std::vector<int> dpSeamX0(N, 0);
    if (cfg.detectMode == DetectStitchMode::MIN_ERROR_SEAM) {
        for (int i = 1; i < N; ++i) {
            const cv::Rect rPrev(intXs[i - 1], intYs[i - 1], localWs[i - 1], localHs[i - 1]);
            const cv::Rect rCurr(intXs[i],     intYs[i],     localWs[i],     localHs[i]);
            const cv::Rect ov = rPrev & rCurr;
            if (ov.width >= 4 && ov.height >= 4) {
                cv::Mat upOv = warpedLocals[i - 1](cv::Rect(ov.x - rPrev.x, ov.y - rPrev.y, ov.width, ov.height));
                cv::Mat loOv = warpedLocals[i](cv::Rect(ov.x - rCurr.x, ov.y - rCurr.y, ov.width, ov.height));
                std::vector<int> localSeam = computeOptimalSeamY(upOv, loOv, cfg.seamGradWeight, cfg.seamMidWeight);
                dpSeamGlobalY[i].resize(ov.width);
                dpSeamX0[i] = ov.x;
                for (int x = 0; x < ov.width; ++x) {
                    dpSeamGlobalY[i][x] = ov.y + localSeam[x];
                }
            }
        }
    }

    outDetectFloat = cv::Mat::zeros(canvasH, canvasW, matType);
    outCoverageMap = cv::Mat::zeros(canvasH, canvasW, CV_8UC1);

    cv::Mat accumDisplay, accumWeight;
    if (cfg.generateDisplayImg) {
        accumDisplay = cv::Mat::zeros(canvasH, canvasW, matType);
        accumWeight  = cv::Mat::zeros(canvasH, canvasW, CV_32FC1);
    }

    for (int i = 0; i < N; ++i) {
        const int H = normChannelsFloat[i].rows;
        const int W = normChannelsFloat[i].cols;
        const int intX = intXs[i], intY = intYs[i], localW = localWs[i], localH = localHs[i];
        if (localW <= 0 || localH <= 0) continue;

        double ovTopY = 0.0, seamTopMidG = 0.0, topHalfB = 0.0;
        int topXStart = 0, topXEnd = 0;
        if (i > 0) {
            const double prevBotG = globalPos[i - 1].y + normChannelsFloat[i - 1].rows;
            ovTopY = prevBotG - globalPos[i].y;
            seamTopMidG = 0.5 * (prevBotG + globalPos[i].y);
            topHalfB = 0.5 * std::min(static_cast<double>(cfg.featherBandWidth), std::max(0.0, ovTopY));
            const double gxStart = std::max(globalPos[i].x, globalPos[i - 1].x);
            const double gxEnd   = std::min(globalPos[i].x + W, globalPos[i - 1].x + normChannelsFloat[i - 1].cols);
            topXStart = std::clamp(static_cast<int>(std::floor(gxStart - intX)), 0, localW);
            topXEnd   = std::clamp(static_cast<int>(std::ceil(gxEnd - intX)),    0, localW);
        }

        double ovBotY = 0.0, seamBotMidG = 0.0, botHalfB = 0.0;
        int botXStart = 0, botXEnd = 0;
        if (i < N - 1) {
            const double currBotG = globalPos[i].y + H;
            ovBotY = currBotG - globalPos[i + 1].y;
            seamBotMidG = 0.5 * (currBotG + globalPos[i + 1].y);
            botHalfB = 0.5 * std::min(static_cast<double>(cfg.featherBandWidth), std::max(0.0, ovBotY));
            const double gxStart = std::max(globalPos[i].x, globalPos[i + 1].x);
            const double gxEnd   = std::min(globalPos[i].x + W, globalPos[i + 1].x + normChannelsFloat[i + 1].cols);
            botXStart = std::clamp(static_cast<int>(std::floor(gxStart - intX)), 0, localW);
            botXEnd   = std::clamp(static_cast<int>(std::ceil(gxEnd - intX)),    0, localW);
        }

        const bool hasDpSeam = (cfg.detectMode == DetectStitchMode::MIN_ERROR_SEAM && !dpSeamGlobalY[i].empty());
        const int dpX0 = dpSeamX0[i];
        const int dpW  = static_cast<int>(dpSeamGlobalY[i].size());

        for (int r = 0; r < localH; ++r) {
            const int gy = intY + r;
            const double gyD = static_cast<double>(gy);
            uchar* covRow = outCoverageMap.ptr<uchar>(gy) + intX;
            float* wRow   = cfg.generateDisplayImg ? (accumWeight.ptr<float>(gy) + intX) : nullptr;

            // 使用严格一致的全局坐标 gyD 计算 wTop / wBot，保证接缝处 wBot(i-1) + wTop(i) == 1.000
            float wTop = 1.0f;
            if (i > 0 && ovTopY > 0.0) {
                const double y0 = seamTopMidG - topHalfB;
                const double y1 = seamTopMidG + topHalfB;
                if (gyD < y0) wTop = 0.0f;
                else if (gyD <= y1 && (y1 - y0) > 1e-5) wTop = static_cast<float>((gyD - y0) / (y1 - y0));
            }
            float wBot = 1.0f;
            if (i < N - 1 && ovBotY > 0.0) {
                const double y0 = seamBotMidG - botHalfB;
                const double y1 = seamBotMidG + botHalfB;
                if (gyD > y1) wBot = 0.0f;
                else if (gyD >= y0 && (y1 - y0) > 1e-5) wBot = static_cast<float>((y1 - gyD) / (y1 - y0));
            }

            const bool inTopHardSkipMid = (i > 0 && ovTopY > 0.0 && gyD < seamTopMidG);

            if (chCnt == 1) {
                const float* srcRow = warpedLocals[i].ptr<float>(r);
                float* detRow = outDetectFloat.ptr<float>(gy) + intX;
                float* dispRow = cfg.generateDisplayImg ? (accumDisplay.ptr<float>(gy) + intX) : nullptr;

                for (int c = 0; c < localW; ++c) {
                    const float val = srcRow[c];
                    const uchar prevCov = covRow[c];
                    if (prevCov < 255) covRow[c] = static_cast<uchar>(prevCov + 1);

                    if (prevCov == 0) {
                        detRow[c] = val;
                    } else if (cfg.detectMode == DetectStitchMode::PEAK_MAX) {
                        detRow[c] = std::max(detRow[c], val);
                    } else if (hasDpSeam) {
                        const int gx = intX + c;
                        const int dx = gx - dpX0;
                        if (dx >= 0 && dx < dpW) {
                            if (gy >= dpSeamGlobalY[i][dx]) detRow[c] = val;
                        } else if (!inTopHardSkipMid) {
                            detRow[c] = val;
                        }
                    } else {
                        const bool inTopOverlapX = (c >= topXStart && c < topXEnd);
                        if (!(inTopHardSkipMid && inTopOverlapX)) {
                            detRow[c] = val;
                        }
                    }

                    if (cfg.generateDisplayImg) {
                        float w = 1.0f;
                        if (i > 0 && ovTopY > 0.0 && c >= topXStart && c < topXEnd) w = std::min(w, wTop);
                        if (i < N - 1 && ovBotY > 0.0 && c >= botXStart && c < botXEnd) w = std::min(w, wBot);
                        if (w > 0.0f) {
                            dispRow[c] += val * w;
                            wRow[c]    += w;
                        }
                    }
                }
            } else {
                const cv::Vec3f* srcRow = warpedLocals[i].ptr<cv::Vec3f>(r);
                cv::Vec3f* detRow = outDetectFloat.ptr<cv::Vec3f>(gy) + intX;
                cv::Vec3f* dispRow = cfg.generateDisplayImg ? (accumDisplay.ptr<cv::Vec3f>(gy) + intX) : nullptr;

                for (int c = 0; c < localW; ++c) {
                    const cv::Vec3f& val = srcRow[c];
                    const uchar prevCov = covRow[c];
                    if (prevCov < 255) covRow[c] = static_cast<uchar>(prevCov + 1);

                    if (prevCov == 0) {
                        detRow[c] = val;
                    } else if (cfg.detectMode == DetectStitchMode::PEAK_MAX) {
                        const float lNew = 0.114f * val[0] + 0.587f * val[1] + 0.299f * val[2];
                        const float lOld = 0.114f * detRow[c][0] + 0.587f * detRow[c][1] + 0.299f * detRow[c][2];
                        if (lNew > lOld) detRow[c] = val;
                    } else if (hasDpSeam) {
                        const int gx = intX + c;
                        const int dx = gx - dpX0;
                        if (dx >= 0 && dx < dpW) {
                            if (gy >= dpSeamGlobalY[i][dx]) detRow[c] = val;
                        } else if (!inTopHardSkipMid) {
                            detRow[c] = val;
                        }
                    } else {
                        const bool inTopOverlapX = (c >= topXStart && c < topXEnd);
                        if (!(inTopHardSkipMid && inTopOverlapX)) {
                            detRow[c] = val;
                        }
                    }

                    if (cfg.generateDisplayImg) {
                        float w = 1.0f;
                        if (i > 0 && ovTopY > 0.0 && c >= topXStart && c < topXEnd) w = std::min(w, wTop);
                        if (i < N - 1 && ovBotY > 0.0 && c >= botXStart && c < botXEnd) w = std::min(w, wBot);
                        if (w > 0.0f) {
                            dispRow[c] += val * w;
                            wRow[c]    += w;
                        }
                    }
                }
            }
        }
    }

    if (cfg.generateDisplayImg) {
        outDisplayFloat = cv::Mat::zeros(canvasH, canvasW, matType);
        for (int r = 0; r < canvasH; ++r) {
            const float* pW = accumWeight.ptr<float>(r);
            if (chCnt == 1) {
                const float* pAcc = accumDisplay.ptr<float>(r);
                const float* pDet = outDetectFloat.ptr<float>(r);
                float* pOut       = outDisplayFloat.ptr<float>(r);
                for (int c = 0; c < canvasW; ++c) {
                    pOut[c] = (pW[c] > 1e-5f) ? std::clamp(pAcc[c] / pW[c], 0.0f, 255.0f) : pDet[c];
                }
            } else {
                const cv::Vec3f* pAcc = accumDisplay.ptr<cv::Vec3f>(r);
                const cv::Vec3f* pDet = outDetectFloat.ptr<cv::Vec3f>(r);
                cv::Vec3f* pOut       = outDisplayFloat.ptr<cv::Vec3f>(r);
                for (int c = 0; c < canvasW; ++c) {
                    if (pW[c] > 1e-5f) {
                        const float invW = 1.0f / pW[c];
                        pOut[c] = cv::Vec3f(std::clamp(pAcc[c][0] * invW, 0.0f, 255.0f),
                                            std::clamp(pAcc[c][1] * invW, 0.0f, 255.0f),
                                            std::clamp(pAcc[c][2] * invW, 0.0f, 255.0f));
                    } else {
                        pOut[c] = pDet[c];
                    }
                }
            }
        }
    } else {
        outDisplayFloat = outDetectFloat.clone();
    }

    return true;
}

bool stitchChannelsLocalROIFloat(
    const std::vector<cv::Mat>& normChannelsFloat,
    const std::vector<cv::Point2d>& relativeOffsets,
    const WaferPreprocessConfig& cfg,
    cv::Mat& outDetectFloat,
    cv::Mat& outDisplayFloat,
    cv::Mat& outCoverageMap,
    std::string* outErr)
{
    return stitchChannelsLocalROIGeneric(
        normChannelsFloat, relativeOffsets, cfg,
        outDetectFloat, outDisplayFloat, outCoverageMap, nullptr, outErr);
}

// V2.6 新增：通用 2D 位姿图拼接器（面向 2x2 田字格与任意乱序多通道；Voronoi 硬缝 + C1 2D 距离羽化）
static bool stitchChannels2DGeneric(
    const std::vector<cv::Mat>& normChannels,
    std::vector<cv::Point2d>& inOutPoses,
    const WaferPreprocessConfig& cfg,
    cv::Mat& outDetectFloat,
    cv::Mat& outDisplayFloat,
    cv::Mat& outCoverageMap,
    std::string* outErr)
{
    const int N = static_cast<int>(normChannels.size());
    if (N < 1 || static_cast<int>(inOutPoses.size()) != N) {
        if (outErr) *outErr = "Stage 4 (2D) 输入通道数与位姿数不匹配";
        return false;
    }
    const int chCnt = normChannels[0].channels();
    const int matType = (chCnt == 1) ? CV_32FC1 : CV_32FC3;
    const int interpFlag = (chCnt == 3 && cfg.colorMode == ColorProcessMode::PRESERVE_PSEUDOCOLOR)
                         ? cv::INTER_LINEAR : cv::INTER_CUBIC;

    double minX = 1e18, minY = 1e18;
    for (int i = 0; i < N; ++i) {
        minX = std::min(minX, inOutPoses[i].x);
        minY = std::min(minY, inOutPoses[i].y);
    }
    double maxX = 0.0, maxY = 0.0;
    for (int i = 0; i < N; ++i) {
        inOutPoses[i].x -= minX;
        inOutPoses[i].y -= minY;
        maxX = std::max(maxX, inOutPoses[i].x + normChannels[i].cols);
        maxY = std::max(maxY, inOutPoses[i].y + normChannels[i].rows);
    }

    const int canvasW = static_cast<int>(std::ceil(maxX));
    const int canvasH = static_cast<int>(std::ceil(maxY));
    if (canvasW <= 0 || canvasH <= 0 || canvasW > 32768 || canvasH > 32768) {
        if (outErr) *outErr = "Stage 4 (2D) 计算出的画布尺寸异常";
        return false;
    }

    std::vector<cv::Mat> warped(N);
    std::vector<int> intXs(N, 0), intYs(N, 0), localWs(N, 0), localHs(N, 0);
    cv::parallel_for_(cv::Range(0, N), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) {
            const int H = normChannels[i].rows;
            const int W = normChannels[i].cols;
            const int ix = std::clamp(static_cast<int>(std::lround(inOutPoses[i].x)), 0, std::max(0, canvasW - W));
            const int iy = std::clamp(static_cast<int>(std::lround(inOutPoses[i].y)), 0, std::max(0, canvasH - H));
            const double subX = inOutPoses[i].x - ix;
            const double subY = inOutPoses[i].y - iy;
            const int lw = std::min(W, canvasW - ix);
            const int lh = std::min(H, canvasH - iy);
            intXs[i] = ix; intYs[i] = iy; localWs[i] = lw; localHs[i] = lh;
            if (lw <= 0 || lh <= 0) continue;

            if (std::abs(subX) > 1e-4 || std::abs(subY) > 1e-4) {
                cv::Mat M = cv::Mat::zeros(2, 3, CV_64F);
                M.at<double>(0, 0) = 1.0; M.at<double>(0, 2) = subX;
                M.at<double>(1, 1) = 1.0; M.at<double>(1, 2) = subY;
                cv::warpAffine(normChannels[i], warped[i], M, cv::Size(lw, lh),
                               interpFlag, cv::BORDER_REPLICATE);
                clampFloatInPlace(warped[i], 0.0f, 255.0f);
            } else {
                warped[i] = normChannels[i](cv::Rect(0, 0, lw, lh));
            }
        }
    });

    outDetectFloat = cv::Mat::zeros(canvasH, canvasW, matType);
    outCoverageMap = cv::Mat::zeros(canvasH, canvasW, CV_8UC1);
    cv::Mat bestDist(canvasH, canvasW, CV_32FC1, cv::Scalar(-1.0f));
    cv::Mat accumDisplay, accumWeight;
    if (cfg.generateDisplayImg) {
        accumDisplay = cv::Mat::zeros(canvasH, canvasW, matType);
        accumWeight  = cv::Mat::zeros(canvasH, canvasW, CV_32FC1);
    }

    const float featherW = std::max(1.0f, static_cast<float>(cfg.featherBandWidth));

    for (int i = 0; i < N; ++i) {
        const int ix = intXs[i], iy = intYs[i], lw = localWs[i], lh = localHs[i];
        if (lw <= 0 || lh <= 0) continue;

        for (int r = 0; r < lh; ++r) {
            const int gy = iy + r;
            const int dyEdge = std::min(r, lh - 1 - r);
            uchar* covRow = outCoverageMap.ptr<uchar>(gy) + ix;
            float* distRow = bestDist.ptr<float>(gy) + ix;
            float* wRow = cfg.generateDisplayImg ? (accumWeight.ptr<float>(gy) + ix) : nullptr;

            if (chCnt == 1) {
                const float* srcRow = warped[i].ptr<float>(r);
                float* detRow = outDetectFloat.ptr<float>(gy) + ix;
                float* dispRow = cfg.generateDisplayImg ? (accumDisplay.ptr<float>(gy) + ix) : nullptr;
                for (int c = 0; c < lw; ++c) {
                    const float val = srcRow[c];
                    const uchar prevCov = covRow[c];
                    if (prevCov < 255) covRow[c] = static_cast<uchar>(prevCov + 1);
                    const float d = static_cast<float>(std::min(dyEdge, std::min(c, lw - 1 - c))) + 0.5f;

                    if (prevCov == 0) {
                        detRow[c] = val;
                        distRow[c] = d;
                    } else if (cfg.detectMode == DetectStitchMode::PEAK_MAX) {
                        detRow[c] = std::max(detRow[c], val);
                    } else if (d > distRow[c]) {
                        detRow[c] = val;
                        distRow[c] = d;
                    }

                    if (cfg.generateDisplayImg) {
                        const float t = std::clamp(d / featherW, 0.0f, 1.0f);
                        const float w = t * t * (3.0f - 2.0f * t) + 1e-4f;
                        dispRow[c] += val * w;
                        wRow[c]    += w;
                    }
                }
            } else {
                const cv::Vec3f* srcRow = warped[i].ptr<cv::Vec3f>(r);
                cv::Vec3f* detRow = outDetectFloat.ptr<cv::Vec3f>(gy) + ix;
                cv::Vec3f* dispRow = cfg.generateDisplayImg ? (accumDisplay.ptr<cv::Vec3f>(gy) + ix) : nullptr;
                for (int c = 0; c < lw; ++c) {
                    const cv::Vec3f& val = srcRow[c];
                    const uchar prevCov = covRow[c];
                    if (prevCov < 255) covRow[c] = static_cast<uchar>(prevCov + 1);
                    const float d = static_cast<float>(std::min(dyEdge, std::min(c, lw - 1 - c))) + 0.5f;

                    if (prevCov == 0) {
                        detRow[c] = val;
                        distRow[c] = d;
                    } else if (cfg.detectMode == DetectStitchMode::PEAK_MAX) {
                        const float lNew = 0.114f * val[0] + 0.587f * val[1] + 0.299f * val[2];
                        const float lOld = 0.114f * detRow[c][0] + 0.587f * detRow[c][1] + 0.299f * detRow[c][2];
                        if (lNew > lOld) detRow[c] = val;
                    } else if (d > distRow[c]) {
                        detRow[c] = val;
                        distRow[c] = d;
                    }

                    if (cfg.generateDisplayImg) {
                        const float t = std::clamp(d / featherW, 0.0f, 1.0f);
                        const float w = t * t * (3.0f - 2.0f * t) + 1e-4f;
                        dispRow[c] += val * w;
                        wRow[c]    += w;
                    }
                }
            }
        }
    }

    if (cfg.generateDisplayImg) {
        outDisplayFloat = cv::Mat::zeros(canvasH, canvasW, matType);
        for (int r = 0; r < canvasH; ++r) {
            const float* pW = accumWeight.ptr<float>(r);
            if (chCnt == 1) {
                const float* pAcc = accumDisplay.ptr<float>(r);
                const float* pDet = outDetectFloat.ptr<float>(r);
                float* pOut = outDisplayFloat.ptr<float>(r);
                for (int c = 0; c < canvasW; ++c) {
                    pOut[c] = (pW[c] > 1e-5f) ? std::clamp(pAcc[c] / pW[c], 0.0f, 255.0f) : pDet[c];
                }
            } else {
                const cv::Vec3f* pAcc = accumDisplay.ptr<cv::Vec3f>(r);
                const cv::Vec3f* pDet = outDetectFloat.ptr<cv::Vec3f>(r);
                cv::Vec3f* pOut = outDisplayFloat.ptr<cv::Vec3f>(r);
                for (int c = 0; c < canvasW; ++c) {
                    if (pW[c] > 1e-5f) {
                        const float invW = 1.0f / pW[c];
                        pOut[c] = cv::Vec3f(std::clamp(pAcc[c][0] * invW, 0.0f, 255.0f),
                                            std::clamp(pAcc[c][1] * invW, 0.0f, 255.0f),
                                            std::clamp(pAcc[c][2] * invW, 0.0f, 255.0f));
                    } else {
                        pOut[c] = pDet[c];
                    }
                }
            }
        }
    } else {
        outDisplayFloat = outDetectFloat.clone();
    }
    return true;
}

// ============================================================================
// Stage 5：多线程自适应分块保边去噪 + 单遍融合零分配软阈值防过冲 USM 边缘锐化
// ============================================================================
cv::Mat sharpenUltrasonicImageFloat(
    const cv::Mat& stitchedFloat,
    const WaferPreprocessConfig& cfg)
{
    if (!cfg.enableSharpen || stitchedFloat.empty()) {
        return stitchedFloat.clone();
    }
    if (stitchedFloat.channels() == 3) {
        // 真彩模式仅在 Y 亮度域做保边锐化，彻底保护色度与相角信息
        cv::Mat ycrcb;
        cv::cvtColor(stitchedFloat, ycrcb, cv::COLOR_BGR2YCrCb);
        std::vector<cv::Mat> chs;
        cv::split(ycrcb, chs);
        chs[0] = sharpenUltrasonicImageFloat(chs[0], cfg);
        cv::merge(chs, ycrcb);
        cv::Mat outBgr;
        cv::cvtColor(ycrcb, outBgr, cv::COLOR_YCrCb2BGR);
        clampFloatInPlace(outBgr, 0.0f, 255.0f);
        return outBgr;
    }

    const int H = stitchedFloat.rows;
    const int W = stitchedFloat.cols;
    cv::Mat outFloat(H, W, CV_32FC1, cv::Scalar(0.0f));

    const int gaussPad = static_cast<int>(std::ceil(3.0 * std::max(0.5, cfg.focalSpotRadiusPx)));
    const int bilatPad = std::max(1, cfg.bilateralD / 2);
    const int pad      = std::max(gaussPad, bilatPad) + 2;

    // [V2.6 性能优化] 自适应多核条带高度，让多核 CPU 满载并行（避免 1200px 图只拆 3 块浪费核心）
    const int nThreads  = std::max(1, cv::getNumThreads());
    const int tileH     = std::clamp(H / std::max(1, nThreads * 2), 64, std::max(64, cfg.stage5TileRows));
    const int numTiles  = (H + tileH - 1) / tileH;
    const float actTh   = effectiveActiveThreshold(cfg);
    const float usmTh   = static_cast<float>(std::max(0.0, cfg.usmThreshold));
    const float usmAmt  = static_cast<float>(std::max(0.0, cfg.usmAmount));
    const float ovMarg  = static_cast<float>(std::max(0.0, cfg.usmOvershootMargin));

    cv::Mat morphKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));

    cv::parallel_for_(cv::Range(0, numTiles), [&](const cv::Range& range) {
        for (int t = range.start; t < range.end; ++t) {
            const int y0 = t * tileH;
            const int y1 = std::min(H, y0 + tileH);

            if (!isFullFovConfig(cfg)) {
                double stripMax = 0.0;
                cv::minMaxLoc(stitchedFloat.rowRange(y0, y1), nullptr, &stripMax);
                if (stripMax <= actTh) {
                    stitchedFloat.rowRange(y0, y1).copyTo(outFloat.rowRange(y0, y1));
                    continue;
                }
            }

            const int py0 = std::max(0, y0 - pad);
            const int py1 = std::min(H, y1 + pad);
            cv::Mat tileIn = stitchedFloat.rowRange(py0, py1);

            cv::Mat denoised;
            cv::bilateralFilter(tileIn, denoised,
                                cfg.bilateralD,
                                cfg.bilateralSigmaColor,
                                cfg.bilateralSigmaSpace);

            cv::Mat blurred;
            cv::GaussianBlur(denoised, blurred, cv::Size(0, 0), cfg.focalSpotRadiusPx);

            cv::Mat localMin, localMax;
            cv::erode(denoised, localMin, morphKernel);
            cv::dilate(denoised, localMax, morphKernel);

            // [V2.6 性能优化] 单遍融合 USM + 软阈值 + 局部极值防过冲 + [0,255] 截断，零中间矩阵分配
            const int validStart = y0 - py0;
            const int validLen   = y1 - y0;
            for (int rr = 0; rr < validLen; ++rr) {
                const int sr = validStart + rr;
                const float* pDen = denoised.ptr<float>(sr);
                const float* pBlu = blurred.ptr<float>(sr);
                const float* pMin = localMin.ptr<float>(sr);
                const float* pMax = localMax.ptr<float>(sr);
                float* pOut       = outFloat.ptr<float>(y0 + rr);
                for (int c = 0; c < W; ++c) {
                    const float d   = pDen[c];
                    const float hf  = d - pBlu[c];
                    const float ahf = std::abs(hf);
                    float s = d;
                    if (ahf > usmTh) {
                        const float mag = ahf - usmTh;
                        s = d + usmAmt * (hf >= 0.0f ? mag : -mag);
                    }
                    const float lo = pMin[c] - ovMarg;
                    const float hi = pMax[c] + ovMarg;
                    if (s < lo) s = lo;
                    if (s > hi) s = hi;
                    pOut[c] = std::clamp(s, 0.0f, 255.0f);
                }
            }
        }
    });

    return outFloat;
}

// ============================================================================
// V2.6 质量门禁辅助：晶圆内部封闭死黑气泡 & 强反光饱和伪影检测（兼容满视野/16-bit/伪彩）
// ============================================================================
static void inspectQualityArtifacts(
    const cv::Mat& detectU8,
    const WaferPreprocessConfig& cfg,
    int& outBubbleAreaPx,
    int& outSaturatedAreaPx)
{
    outBubbleAreaPx = 0;
    outSaturatedAreaPx = 0;
    if (detectU8.empty() || detectU8.type() != CV_8UC1) return;

    const uchar darkTh = static_cast<uchar>(std::clamp(std::round(cfg.activeGrayThreshold), 0.0, 255.0));
    const uchar satTh  = static_cast<uchar>(std::clamp(std::round(cfg.saturatedAlertGray), 0.0, 255.0));

    cv::Mat labels, stats, centroids;

    // 1. 仅在黑底耦合水槽模式执行 1px 外环泛洪剥离外部水区与 Notch，检测晶圆内部封闭死黑气泡
    if (!isFullFovConfig(cfg)) {
        cv::Mat darkMask = (detectU8 <= darkTh);
        cv::Mat padded;
        cv::copyMakeBorder(darkMask, padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(255));
        cv::floodFill(padded, cv::Point(0, 0), cv::Scalar(128));
        cv::Mat enclosedDark = (padded(cv::Rect(1, 1, detectU8.cols, detectU8.rows)) == 255);

        int nBub = cv::connectedComponentsWithStats(enclosedDark, labels, stats, centroids, 8, CV_32S);
        for (int k = 1; k < nBub; ++k) {
            const int area = stats.at<int>(k, cv::CC_STAT_AREA);
            if (area >= 32) outBubbleAreaPx += area;
        }
    }

    // 2. 强反光饱和区面积统计
    cv::Mat satMask = (detectU8 >= satTh);
    int nSat = cv::connectedComponentsWithStats(satMask, labels, stats, centroids, 8, CV_32S);
    for (int k = 1; k < nSat; ++k) {
        const int area = stats.at<int>(k, cv::CC_STAT_AREA);
        if (area >= 32) outSaturatedAreaPx += area;
    }
}

static double computeValidChannelMean(const cv::Mat& chFloat, const WaferPreprocessConfig& cfg) {
    if (chFloat.empty()) return 0.0;
    const float lo = isFullFovConfig(cfg) ? static_cast<float>(cfg.minValidGray) : 30.0f;
    const float hi = isFullFovConfig(cfg) ? static_cast<float>(cfg.maxValidGray) : 210.0f;
    double sum = 0.0;
    int64_t cnt = 0;
    for (int r = 0; r < chFloat.rows; ++r) {
        const float* p = chFloat.ptr<float>(r);
        for (int c = 0; c < chFloat.cols; ++c) {
            if (p[c] >= lo && p[c] <= hi) {
                sum += static_cast<double>(p[c]);
                cnt++;
            }
        }
    }
    return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
}

// 辅助函数：将内部 [0, 255] CV_32FC1/C3 转换为最终 8-bit 或 16-bit 输出图
static cv::Mat convertFinalFloatToOutput(
    const cv::Mat& srcFloat,
    bool output16Bit,
    double input16BitMaxValue)
{
    cv::Mat out;
    if (output16Bit) {
        const double maxVal = std::max(255.0, input16BitMaxValue);
        const int dstType = (srcFloat.channels() == 3) ? CV_16UC3 : CV_16UC1;
        srcFloat.convertTo(out, dstType, maxVal / 255.0);
    } else {
        const int dstType = (srcFloat.channels() == 3) ? CV_8UC3 : CV_8UC1;
        srcFloat.convertTo(out, dstType);
    }
    return out;
}

// 辅助函数：2D 图全局辐射度均衡（求解闭环 log-gain 与 bias 最小二乘，消除 2x2 闭环亮度台阶）
static std::vector<cv::Mat> normalizeChannelsGraph2D(
    const std::vector<cv::Mat>& alignedFloats,
    const std::vector<cv::Point2d>& poses,
    const std::vector<PoseEdge2D>& edges,
    const WaferPreprocessConfig& cfg,
    std::vector<ChannelDiagInfo>* inOutDiags)
{
    const int N = static_cast<int>(alignedFloats.size());
    std::vector<cv::Mat> out(N);
    if (N == 0) return out;

    const int refIdx = std::clamp(cfg.refChannelIdx, 0, N - 1);
    const int M = N - 1;
    std::vector<int> nodeToVar(N, -1);
    int vIdx = 0;
    for (int i = 0; i < N; ++i) {
        if (i != refIdx) nodeToVar[i] = vIdx++;
    }

    struct RadEdge {
        int u, v;
        double g, b, w;
        cv::Point2d relOff;
    };
    std::vector<RadEdge> radEdges;
    for (const auto& e : edges) {
        double g = 1.0, b = 0.0, s0 = 0.0, s1 = 0.0;
        int validCnt = 0;
        cv::Point2d rel = poses[e.toIdx] - poses[e.fromIdx];
        if (fitSinglePairRadiometricFloat(alignedFloats[e.fromIdx], alignedFloats[e.toIdx], rel, cfg,
                                          g, b, s0, s1, &validCnt) && validCnt >= 32)
        {
            const double w = std::max(0.1, e.confidence) * std::sqrt(static_cast<double>(validCnt));
            radEdges.push_back({e.fromIdx, e.toIdx, g, b, w, rel});
        }
    }

    std::vector<double> gains(N, 1.0), biases(N, 0.0);
    if (M > 0 && !radEdges.empty()) {
        // Step 1: 求解 log-gain 闭环最小二乘 (L_to - L_from = log(g_e))
        cv::Mat Ag = cv::Mat::zeros(M, M, CV_64FC1);
        cv::Mat bg = cv::Mat::zeros(M, 1, CV_64FC1);
        for (const auto& re : radEdges) {
            const double lg = std::log(std::clamp(re.g, cfg.minGain, cfg.maxGain));
            const int u = nodeToVar[re.u], v = nodeToVar[re.v];
            if (u >= 0) { Ag.at<double>(u, u) += re.w; bg.at<double>(u, 0) -= re.w * lg; }
            if (v >= 0) { Ag.at<double>(v, v) += re.w; bg.at<double>(v, 0) += re.w * lg; }
            if (u >= 0 && v >= 0) { Ag.at<double>(u, v) -= re.w; Ag.at<double>(v, u) -= re.w; }
        }
        // 弱正则确保孤立节点保持 gain=1
        for (int k = 0; k < M; ++k) Ag.at<double>(k, k) += 1e-6;
        cv::Mat solLg;
        if (cv::solve(Ag, bg, solLg, cv::DECOMP_CHOLESKY) || cv::solve(Ag, bg, solLg, cv::DECOMP_SVD)) {
            for (int i = 0; i < N; ++i) {
                if (i != refIdx) {
                    gains[i] = std::clamp(std::exp(solLg.at<double>(nodeToVar[i], 0)), cfg.minGain, cfg.maxGain);
                }
            }
        }

        // Step 2: 固定全局增益后，直接在重叠区统计中位偏置差 delta_b = median(g_u * I_u - g_v * I_v) 并闭环平差
        cv::Mat Ab = cv::Mat::zeros(M, M, CV_64FC1);
        cv::Mat bb = cv::Mat::zeros(M, 1, CV_64FC1);
        const float minG = static_cast<float>(cfg.minValidGray);
        const float maxG = static_cast<float>(cfg.maxValidGray);
        for (const auto& re : radEdges) {
            const int ox = static_cast<int>(std::round(re.relOff.x));
            const int oy = static_cast<int>(std::round(re.relOff.y));
            const cv::Rect rU(0, 0, alignedFloats[re.u].cols, alignedFloats[re.u].rows);
            const cv::Rect rV(ox, oy, alignedFloats[re.v].cols, alignedFloats[re.v].rows);
            const cv::Rect ov = rU & rV;
            if (ov.area() <= 0) continue;
            const int step = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(ov.area()) / 15000.0)));
            std::vector<double> diffs;
            diffs.reserve(16000);
            for (int r = 0; r < ov.height; r += step) {
                const float* pU = alignedFloats[re.u].ptr<float>(ov.y + r) + ov.x;
                const float* pV = alignedFloats[re.v].ptr<float>(ov.y - oy + r) + (ov.x - ox);
                for (int c = 0; c < ov.width; c += step) {
                    if (pU[c] >= minG && pU[c] <= maxG && pV[c] >= minG && pV[c] <= maxG) {
                        diffs.push_back(gains[re.u] * pU[c] - gains[re.v] * pV[c]);
                    }
                }
            }
            if (diffs.size() < 32) continue;
            const double db = computeMedian(diffs);
            const int u = nodeToVar[re.u], v = nodeToVar[re.v];
            if (u >= 0) { Ab.at<double>(u, u) += re.w; bb.at<double>(u, 0) -= re.w * db; }
            if (v >= 0) { Ab.at<double>(v, v) += re.w; bb.at<double>(v, 0) += re.w * db; }
            if (u >= 0 && v >= 0) { Ab.at<double>(u, v) -= re.w; Ab.at<double>(v, u) -= re.w; }
        }
        for (int k = 0; k < M; ++k) Ab.at<double>(k, k) += 1e-6;
        cv::Mat solB;
        if (cv::solve(Ab, bb, solB, cv::DECOMP_CHOLESKY) || cv::solve(Ab, bb, solB, cv::DECOMP_SVD)) {
            for (int i = 0; i < N; ++i) {
                if (i != refIdx) {
                    biases[i] = std::clamp(solB.at<double>(nodeToVar[i], 0), -120.0, 120.0);
                }
            }
        }
    }

    const float actTh = effectiveActiveThreshold(cfg);
    for (int i = 0; i < N; ++i) {
        out[i] = applyLinearAndShadingActiveOnly(alignedFloats[i], gains[i], biases[i], 0.0, 0.0, actTh);
        if (inOutDiags && static_cast<int>(inOutDiags->size()) == N) {
            (*inOutDiags)[i].normGain = gains[i];
            (*inOutDiags)[i].normBias = biases[i];
            (*inOutDiags)[i].shadingIntercept = 0.0;
            (*inOutDiags)[i].shadingSlope = 0.0;
            (*inOutDiags)[i].usedFallbackNorm = radEdges.empty();
        }
    }
    return out;
}

// 辅助函数：对一对通道在指定方向（上下 or 左右）执行 Stage 1.5 + Stage 2 精确配准，输出 PoseEdge2D
static bool registerEdgePair2D(
    int fromIdx,
    int toIdx,
    bool horizontal,
    const cv::Mat& fromGray,
    const cv::Mat& toGray,
    const cv::Mat* fromColor3,
    const cv::Mat* toColor3,
    const WaferPreprocessConfig& cfg,
    bool useBlindInit,
    double initOverlapHint,
    double initLateralHint,
    PoseEdge2D& outEdge,
    ChannelDiagInfo* outDiag = nullptr)
{
    // 注意：绝不可先浅拷贝 uG = fromGray 再 transpose(fromGray, uG)，否则方阵会原地转置污染输入缓冲！
    cv::Mat uG, lG;
    cv::Mat uC, lC;
    const cv::Mat* pUC = nullptr;
    const cv::Mat* pLC = nullptr;
    if (horizontal) {
        cv::transpose(fromGray, uG);
        cv::transpose(toGray,   lG);
        if (fromColor3 && !fromColor3->empty() && toColor3 && !toColor3->empty()) {
            cv::transpose(*fromColor3, uC);
            cv::transpose(*toColor3,   lC);
            pUC = &uC; pLC = &lC;
        }
    } else {
        uG = fromGray;
        lG = toGray;
        if (fromColor3 && !fromColor3->empty() && toColor3 && !toColor3->empty()) {
            pUC = fromColor3; pLC = toColor3;
        }
    }

    int ovUse = (initOverlapHint >= 16.0) ? static_cast<int>(std::round(initOverlapHint)) : cfg.nominalOverlapY;
    double latUse = initLateralHint;
    double coarseScore = 0.0;
    bool usedAuto = false;

    if (useBlindInit || ovUse < 16) {
        CoarseOverlapEstimate coarse = estimateCoarseOverlapFFTCore(uG, lG, pUC, pLC, cfg);
        if (!coarse.valid) return false;
        ovUse = static_cast<int>(std::round(coarse.overlapPx));
        latUse = coarse.lateralDx;
        coarseScore = coarse.znccScore;
        usedAuto = true;
    }

    WaferPreprocessConfig localCfg = cfg;
    if (usedAuto) {
        localCfg.searchMarginX = std::max(cfg.searchMarginX, 12);
        localCfg.searchMarginY = std::min(std::max(cfg.searchMarginY, 12), std::max(4, (ovUse - 8) / 2));
    }

    ChannelDiagInfo tmpDiag;
    cv::Point2d off = calcChannelOverlapOffsetCore(
        uG, lG, pUC, pLC, localCfg, cv::Point2d(latUse, 0.0), &tmpDiag, ovUse, cv::Point2d(latUse, 0.0));

    double finalLat = off.x;
    double finalStep = static_cast<double>(uG.rows - ovUse) + off.y;
    double conf = tmpDiag.matchConfidence;
    double wt = std::max(0.2, conf * std::max(1, tmpDiag.validSubBlocks));

    if (tmpDiag.usedFallbackOffset) {
        if (usedAuto && coarseScore >= 0.40) {
            finalLat = latUse;
            finalStep = static_cast<double>(uG.rows - ovUse);
            conf = coarseScore;
            wt = coarseScore;
        } else {
            return false;
        }
    }

    outEdge.fromIdx = fromIdx;
    outEdge.toIdx = toIdx;
    outEdge.horizontal = horizontal;
    outEdge.confidence = conf;
    outEdge.weight = wt;
    if (horizontal) {
        outEdge.dx = finalStep;
        outEdge.dy = finalLat;
    } else {
        outEdge.dx = finalLat;
        outEdge.dy = finalStep;
    }
    if (outDiag) {
        *outDiag = tmpDiag;
        outDiag->discoveredOverlapPx = static_cast<double>(ovUse) - off.y;
        outDiag->usedAutoOverlap = usedAuto;
        outDiag->overlapOffset = horizontal ? cv::Point2d(off.y, off.x) : off;
    }
    return true;
}

// ============================================================================
// 全链路总控入口（V2.6 通用增强：全视野/多拓扑1xN·Nx1·2x2·自动乱序/盲搜/16-bit/伪彩RGB/不等尺寸）
// ============================================================================
WaferPreprocessResult processSingleWaferImage(
    const cv::Mat& rawImg,
    const WaferPreprocessConfig& cfg,
    const LogCallback& logCb)
{
    return processWaferChannels({rawImg}, cfg, logCb);
}

WaferPreprocessResult processWaferChannels(
    const std::vector<cv::Mat>& rawChannels,
    const WaferPreprocessConfig& cfg,
    const LogCallback& logCb)
{
    WaferPreprocessResult result;
    const int64 tStart = cv::getTickCount();

    try {
        // 入口配置合法性安检门 (1004)
        std::string cfgErr;
        if (!cfg.validateConfig(&cfgErr)) {
            result.status  = PreprocessStatus::ERR_INVALID_CONFIG;
            result.message = cfgErr;
            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            emitLog(logCb, LogLevel::ERR, result.message);
            return result;
        }

        const int N = static_cast<int>(rawChannels.size());
        if (N == 0) {
            result.status  = PreprocessStatus::ERR_EMPTY_INPUT;
            result.message = "输入通道列表为空";
            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            emitLog(logCb, LogLevel::ERR, result.message);
            return result;
        }

        // 0. 输入校验、位深/伪彩检测与内部归一化转换 (1002)
        bool any16Bit = false;
        bool allColorCapable = true;
        bool anyChroma = false;
        for (int i = 0; i < N; ++i) {
            if (rawChannels[i].empty() || rawChannels[i].rows < 16 || rawChannels[i].cols < 16) {
                result.status  = PreprocessStatus::ERR_INVALID_TYPE_OR_SIZE;
                result.message = "通道 " + std::to_string(i) + " 输入为空或尺寸小于 16x16";
                result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                emitLog(logCb, LogLevel::ERR, result.message);
                return result;
            }
            if (rawChannels[i].depth() == CV_16U) any16Bit = true;
            if (rawChannels[i].channels() < 3) allColorCapable = false;
            else if (!anyChroma && detectHasChroma(rawChannels[i])) anyChroma = true;
        }

        const bool preserveColor = allColorCapable && (
            cfg.colorMode == ColorProcessMode::PRESERVE_PSEUDOCOLOR ||
            cfg.colorMode == ColorProcessMode::PRESERVE_TRUE_COLOR ||
            (cfg.colorMode == ColorProcessMode::AUTO_DETECT && anyChroma));
        const bool isPseudoColorLut = preserveColor && (cfg.colorMode != ColorProcessMode::PRESERVE_TRUE_COLOR);
        const bool output16Bit = any16Bit && cfg.preserve16BitOutput;
        result.outputBitDepth = output16Bit ? 16 : 8;
        result.outputChannels = preserveColor ? 3 : 1;

        std::vector<cv::Mat> rawFloats(N);
        std::vector<cv::Mat> rawColorFloats(N);
        for (int i = 0; i < N; ++i) {
            std::string err;
            if (preserveColor) {
                if (!convertInputToFloatColor3(rawChannels[i], rawColorFloats[i], cfg.input16BitMaxValue)) {
                    result.status  = PreprocessStatus::ERR_INVALID_TYPE_OR_SIZE;
                    result.message = "通道 " + std::to_string(i) + " 彩色图像格式不支持";
                    result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                    emitLog(logCb, LogLevel::ERR, result.message);
                    return result;
                }
                rawFloats[i] = computePseudoColorGuidanceFloat(rawColorFloats[i]);
            } else {
                if (!convertInputToFloatGray(rawChannels[i], rawFloats[i], &err, cfg.input16BitMaxValue)) {
                    result.status  = PreprocessStatus::ERR_INVALID_TYPE_OR_SIZE;
                    result.message = "通道 " + std::to_string(i) + " 输入不合法: " + err;
                    result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                    emitLog(logCb, LogLevel::ERR, result.message);
                    return result;
                }
            }
        }

        result.channelDiags.resize(N);
        result.resolvedOrder.resize(N);
        for (int i = 0; i < N; ++i) {
            result.channelDiags[i].channelIdx = i;
            result.resolvedOrder[i] = i;
        }
        result.resolvedTopology = cfg.topology;

        // [物理熔断 2001] 空扫 / 全白饱和 / 死通道拦截
        const float actTh = effectiveActiveThreshold(cfg);
        if (cfg.enablePhysicalFuses) {
            for (int i = 0; i < N; ++i) {
                cv::Scalar mCh, sCh;
                cv::meanStdDev(rawFloats[i], mCh, sCh);
                const int activeCnt = cv::countNonZero(rawFloats[i] > actTh);
                const double activeFrac = static_cast<double>(activeCnt) /
                                          std::max(1.0, static_cast<double>(rawFloats[i].total()));
                const bool isBlank = (mCh[0] < cfg.blankMeanThreshold) ||
                                     (!isFullFovConfig(cfg) && activeFrac < 0.005) ||
                                     (mCh[0] < 12.0 && sCh[0] < 1.5);
                const bool isSat   = (mCh[0] > 250.0 && sCh[0] < 2.0);
                if (isBlank || isSat) {
                    result.status = PreprocessStatus::ERR_EMPTY_OR_SATURATED;
                    std::ostringstream oss;
                    oss << "[物理熔断 2001] Ch" << i << (isBlank ? " 检出全黑空扫/死通道" : " 检出全白饱和死通道")
                        << " (mean=" << std::fixed << std::setprecision(2) << mCh[0]
                        << ", std=" << sCh[0] << ", active=" << (activeFrac * 100.0) << "%)，拒绝硬拼!";
                    result.message = oss.str();
                    result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                    emitLog(logCb, LogLevel::ERR, result.message);
                    return result;
                }
            }
        }

        // Stage 1: 通道级并发消除往复弓字形奇偶行/列锯齿（始终沿真实物理快扫轴 backlashScanAxis 执行）
        std::vector<cv::Mat> alignedFloats(N);
        std::vector<cv::Mat> alignedColorFloats(N);
        cv::parallel_for_(cv::Range(0, N), [&](const cv::Range& r) {
            for (int i = r.start; i < r.end; ++i) {
                auto& diag = result.channelDiags[i];
                alignedFloats[i] = alignBidirectionalScanlinesCore(
                    rawFloats[i],
                    preserveColor ? &rawColorFloats[i] : nullptr,
                    preserveColor ? &alignedColorFloats[i] : nullptr,
                    cfg,
                    &diag.backlashShiftX, &diag.backlashResponse,
                    &diag.backlashSkipped, &diag.backlashGuardrailTripped,
                    &diag.backlashValidBlocks, &diag.backlashOverflowDetected);
            }
        });

        bool anyFallback = false;
        int overflowCh = -1;
        for (int i = 0; i < N; ++i) {
            const auto& d = result.channelDiags[i];
            if (d.backlashGuardrailTripped) anyFallback = true;
            if (d.backlashOverflowDetected && overflowCh < 0) overflowCh = i;
            std::ostringstream oss;
            oss << "[Stage 1] Ch" << i << " 奇偶行校正量=" << std::fixed << std::setprecision(3)
                << d.backlashShiftX << " px (响应=" << d.backlashResponse
                << ", 有效块=" << d.backlashValidBlocks
                << (d.backlashOverflowDetected ? ", [物理熔断2002: 超出机械回程上限!])"
                    : (d.backlashGuardrailTripped ? ", [护栏触发: 响应不足/无纹理!])"
                    : (d.backlashSkipped ? ", 健康零偏移短路)" : ", 已校正)")));
            emitLog(logCb, (d.backlashGuardrailTripped || d.backlashOverflowDetected) ? LogLevel::WARN : LogLevel::INFO, oss.str());
        }

        // [物理熔断 2002] 奇偶行回程错位超出机械物理上限 -> 拒绝硬拼!
        if (cfg.enablePhysicalFuses && overflowCh >= 0) {
            result.status = PreprocessStatus::ERR_ROW_ALIGN_OVERFLOW;
            std::ostringstream oss;
            oss << "[物理熔断 2002] Ch" << overflowCh << " 实测奇偶行错位="
                << std::fixed << std::setprecision(2) << result.channelDiags[overflowCh].backlashShiftX
                << " px 超出机械上限 ±" << (cfg.maxBacklashPx + cfg.backlashOverflowTolerancePx) << " px，拒绝硬拼!";
            result.message = oss.str();
            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            emitLog(logCb, LogLevel::ERR, result.message);
            return result;
        }

        // --- 单通道快捷路径 ---
        if (N == 1) {
            ChannelNoiseEstimate est0 = estimateChannelNoiseAndSnrFloat(alignedFloats[0], cfg);
            result.channelDiags[0].signalMedianGray       = est0.signalMedian;
            result.channelDiags[0].noiseSigmaFineBefore   = est0.noiseSigmaFine;
            result.channelDiags[0].noiseSigmaCoarseBefore = est0.noiseSigmaCoarse;
            result.channelDiags[0].coarsenessBefore       = est0.coarsenessRatio;
            result.channelDiags[0].noiseSigmaBefore       = est0.noiseSigma;
            result.channelDiags[0].noiseSigmaAfter        = est0.noiseSigma;
            result.channelDiags[0].snrDbBefore            = est0.snrDb;
            result.channelDiags[0].snrDbAfter             = est0.snrDb;
            result.channelDiags[0].postChannelMean        = computeValidChannelMean(alignedFloats[0], cfg);
            result.targetNoiseSigma = est0.noiseSigma;
            if (cfg.enablePhysicalFuses && !isPseudoColorLut && est0.valid && est0.snrDb < cfg.minChannelSnrFuseDb) {
                result.status = PreprocessStatus::ERR_CHANNEL_SNR_CRITICAL;
                result.message = "[物理熔断 2004] 单通道信噪比跌破红线 (SNR=" + std::to_string(est0.snrDb) + " dB)";
                result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                emitLog(logCb, LogLevel::ERR, result.message);
                return result;
            }
            if (est0.valid) {
                std::ostringstream snrOss;
                snrOss << "[Stage 3.5] Ch0 有效噪声 sigma=" << std::fixed << std::setprecision(2)
                       << est0.noiseSigma << " (细=" << est0.noiseSigmaFine
                       << ", 粗2x=" << est0.noiseSigmaCoarse
                       << ", 粗细比=" << est0.coarsenessRatio
                       << "), SNR=" << std::setprecision(1) << est0.snrDb << " dB";
                emitLog(logCb, LogLevel::INFO, snrOss.str());
            }
            cv::Mat finalFloat = preserveColor
                ? (isPseudoColorLut ? alignedColorFloats[0].clone() : sharpenUltrasonicImageFloat(alignedColorFloats[0], cfg))
                : sharpenUltrasonicImageFloat(alignedFloats[0], cfg);
            result.detectImg   = convertFinalFloatToOutput(finalFloat, output16Bit, cfg.input16BitMaxValue);
            result.displayImg  = result.detectImg.clone();
            result.coverageMap = cv::Mat(result.detectImg.size(), CV_8UC1, cv::Scalar(1));
            if (cfg.enableQualityWarning) {
                cv::Mat auditU8;
                (preserveColor ? alignedFloats[0] : finalFloat).convertTo(auditU8, CV_8UC1);
                inspectQualityArtifacts(auditU8, cfg, result.bubbleAreaPx, result.saturatedAreaPx);
                result.qualityWarning = (result.bubbleAreaPx >= cfg.bubbleAlertAreaPx) ||
                                        (result.saturatedAreaPx >= cfg.saturatedAlertAreaPx);
            }
            if (result.qualityWarning) {
                result.status  = PreprocessStatus::WARN_NEED_REVIEW;
                result.message = "单通道处理完成，但检出内部气泡或强反光饱和伪影 (3001 WARN_NEED_REVIEW)";
            } else if (anyFallback) {
                result.status  = PreprocessStatus::WARN_FALLBACK_USED;
                result.message = "单通道预处理完成（Stage 1 奇偶行对齐触发护栏降级）";
            } else {
                result.status  = PreprocessStatus::OK;
                result.message = "单通道超声晶圆预处理完成";
            }
            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            return result;
        }

        // ====================================================================
        // 分支 A：2x2 田字格 / 任意乱序自动拓扑发现（2D 全局位姿图平差 + 2D 闭环辐射均衡 + 2D 拼接）
        // ====================================================================
        if (cfg.topology == ChannelTopology::GRID_2X2 || cfg.topology == ChannelTopology::AUTO_TOPOLOGY) {
            std::vector<PoseEdge2D> acceptedEdges;

            if (cfg.topology == ChannelTopology::GRID_2X2) {
                if (N != 4) {
                    result.status = PreprocessStatus::ERR_INVALID_TYPE_OR_SIZE;
                    result.message = "GRID_2X2 拓扑要求输入恰好 4 路图像 ([0,1; 2,3])";
                    result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                    emitLog(logCb, LogLevel::ERR, result.message);
                    return result;
                }
                struct GridSpec { int u, v; bool horiz; };
                const GridSpec specs[4] = {
                    {0, 1, true},  // top-left -> top-right
                    {2, 3, true},  // bot-left -> bot-right
                    {0, 2, false}, // top-left -> bot-left
                    {1, 3, false}  // top-right -> bot-right
                };
                std::vector<PoseEdge2D> cand(4);
                std::vector<bool> okEdge(4, false);
                const bool blind = cfg.autoEstimateOverlap || cfg.nominalOverlapY <= 0;
                cv::parallel_for_(cv::Range(0, 4), [&](const cv::Range& r) {
                    for (int k = r.start; k < r.end; ++k) {
                        const auto& sp = specs[k];
                        okEdge[k] = registerEdgePair2D(
                            sp.u, sp.v, sp.horiz,
                            alignedFloats[sp.u], alignedFloats[sp.v],
                            preserveColor ? &alignedColorFloats[sp.u] : nullptr,
                            preserveColor ? &alignedColorFloats[sp.v] : nullptr,
                            cfg, blind, -1.0, 0.0, cand[k], nullptr);
                    }
                });
                for (int k = 0; k < 4; ++k) {
                    if (okEdge[k]) acceptedEdges.push_back(cand[k]);
                }
                result.resolvedTopology = ChannelTopology::GRID_2X2;
            } else {
                // AUTO_TOPOLOGY: 并发对全部有序对 (i, j) x {下, 右} 做 Stage 1.5 Padfield 掩膜 FFT 盲搜
                struct AutoCand {
                    int u, v;
                    bool horiz;
                    CoarseOverlapEstimate est;
                    double score;
                };
                std::vector<std::tuple<int, int, bool>> tasks;
                tasks.reserve(static_cast<size_t>(N) * (N - 1) * 2);
                for (int i = 0; i < N; ++i) {
                    for (int j = 0; j < N; ++j) {
                        if (i == j) continue;
                        tasks.emplace_back(i, j, false);
                        tasks.emplace_back(i, j, true);
                    }
                }
                std::vector<AutoCand> rawCands(tasks.size());
                // 预计算转置图避免重复转置
                std::vector<cv::Mat> alignedT(N), alignedColorT(N);
                for (int i = 0; i < N; ++i) {
                    cv::transpose(alignedFloats[i], alignedT[i]);
                    if (preserveColor) cv::transpose(alignedColorFloats[i], alignedColorT[i]);
                }
                cv::parallel_for_(cv::Range(0, static_cast<int>(tasks.size())), [&](const cv::Range& r) {
                    for (int t = r.start; t < r.end; ++t) {
                        auto [u, v, horiz] = tasks[t];
                        CoarseOverlapEstimate ce = horiz
                            ? estimateCoarseOverlapFFTCore(alignedT[u], alignedT[v],
                                preserveColor ? &alignedColorT[u] : nullptr,
                                preserveColor ? &alignedColorT[v] : nullptr, cfg)
                            : estimateCoarseOverlapFFTCore(alignedFloats[u], alignedFloats[v],
                                preserveColor ? &alignedColorFloats[u] : nullptr,
                                preserveColor ? &alignedColorFloats[v] : nullptr, cfg);
                        double sc = ce.valid ? (ce.znccScore * (0.55 + std::min(0.45, ce.peakMargin * 3.0))) : -1.0;
                        rawCands[t] = {u, v, horiz, ce, sc};
                    }
                });

                std::vector<AutoCand> validCands;
                for (const auto& c : rawCands) {
                    if (c.est.valid && c.est.znccScore >= 0.35 && c.est.peakMargin >= 0.03) {
                        validCands.push_back(c);
                    }
                }
                std::sort(validCands.begin(), validCands.end(),
                          [](const AutoCand& a, const AutoCand& b) { return a.score > b.score; });

                // 最大生成树 (Union-Find) + 位姿空间不重叠自检，防止错误自重合边
                std::vector<int> parent(N);
                std::iota(parent.begin(), parent.end(), 0);
                auto findRoot = [&](int x) {
                    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
                    return x;
                };

                std::vector<AutoCand> treeCands;
                std::vector<cv::Point2d> treePos(N, cv::Point2d(0.0, 0.0));
                std::vector<bool> hasPos(N, false);

                auto impliedRel = [&](const AutoCand& c) -> cv::Point2d {
                    if (c.horiz) return cv::Point2d(alignedFloats[c.u].cols - c.est.overlapPx, c.est.lateralDx);
                    return cv::Point2d(c.est.lateralDx, alignedFloats[c.u].rows - c.est.overlapPx);
                };

                for (const auto& c : validCands) {
                    int ru = findRoot(c.u), rv = findRoot(c.v);
                    if (ru == rv) continue;
                    // 若尝试合并两个组件，先检查合成后任意两节点是否发生严重自重叠（>70%面积碰撞）
                    std::vector<cv::Point2d> candPos = treePos;
                    const cv::Point2d rel = impliedRel(c);
                    const cv::Point2d shift = (treePos[c.u] + rel) - treePos[c.v];
                    bool collision = false;
                    for (int a = 0; a < N && !collision; ++a) {
                        if (findRoot(a) != ru) continue;
                        const cv::Rect2d ra(treePos[a].x, treePos[a].y, alignedFloats[a].cols, alignedFloats[a].rows);
                        for (int b = 0; b < N; ++b) {
                            if (findRoot(b) != rv) continue;
                            const cv::Point2d pb = treePos[b] + shift;
                            const cv::Rect2d rb(pb.x, pb.y, alignedFloats[b].cols, alignedFloats[b].rows);
                            const cv::Rect2d inter = ra & rb;
                            const double minArea = std::min(ra.area(), rb.area());
                            if (inter.area() > 0.65 * minArea) { collision = true; break; }
                        }
                    }
                    if (collision) continue;

                    for (int b = 0; b < N; ++b) {
                        if (findRoot(b) == rv) treePos[b] += shift;
                    }
                    parent[rv] = ru;
                    treeCands.push_back(c);
                    if (static_cast<int>(treeCands.size()) == N - 1) break;
                }

                // 补充满足空间一致性的闭环边（如 2x2 的第 4 条缝）
                std::vector<AutoCand> selectedCands = treeCands;
                if (static_cast<int>(treeCands.size()) == N - 1) {
                    for (const auto& c : validCands) {
                        bool dup = false;
                        for (const auto& s : selectedCands) {
                            if ((s.u == c.u && s.v == c.v) || (s.u == c.v && s.v == c.u)) { dup = true; break; }
                        }
                        if (dup) continue;
                        const cv::Point2d pred = treePos[c.v] - treePos[c.u];
                        const cv::Point2d meas = impliedRel(c);
                        const double tol = std::max(24.0, 0.08 * std::min(alignedFloats[c.u].cols, alignedFloats[c.u].rows));
                        if (std::hypot(pred.x - meas.x, pred.y - meas.y) <= tol) {
                            selectedCands.push_back(c);
                        }
                    }
                }

                // 对所有选中拓扑边执行 Stage 2 全分辨率亚像素精修
                std::vector<PoseEdge2D> refined(selectedCands.size());
                std::vector<bool> okRef(selectedCands.size(), false);
                cv::parallel_for_(cv::Range(0, static_cast<int>(selectedCands.size())), [&](const cv::Range& r) {
                    for (int k = r.start; k < r.end; ++k) {
                        const auto& sc = selectedCands[k];
                        okRef[k] = registerEdgePair2D(
                            sc.u, sc.v, sc.horiz,
                            alignedFloats[sc.u], alignedFloats[sc.v],
                            preserveColor ? &alignedColorFloats[sc.u] : nullptr,
                            preserveColor ? &alignedColorFloats[sc.v] : nullptr,
                            cfg, false, sc.est.overlapPx, sc.est.lateralDx, refined[k], nullptr);
                        if (!okRef[k]) {
                            // 兜底保留已通过校验的 Padfield FFT 粗配准边
                            const cv::Point2d rel = impliedRel(sc);
                            refined[k] = {sc.u, sc.v, rel.x, rel.y, sc.est.znccScore, sc.est.znccScore, sc.horiz};
                            okRef[k] = true;
                        }
                    }
                });
                bool anyH = false, anyV = false;
                for (size_t k = 0; k < refined.size(); ++k) {
                    if (okRef[k]) {
                        acceptedEdges.push_back(refined[k]);
                        if (refined[k].horizontal) anyH = true; else anyV = true;
                    }
                }
                if (anyH && anyV) result.resolvedTopology = ChannelTopology::GRID_2X2;
                else if (anyH)    result.resolvedTopology = ChannelTopology::HORIZONTAL_NX1;
                else              result.resolvedTopology = ChannelTopology::VERTICAL_1XN;
            }

            // 检查图连通性与物理熔断 2003
            std::vector<cv::Point2d> globalPoses;
            double loopErrPx = 0.0;
            const int anchor = std::clamp(cfg.refChannelIdx, 0, N - 1);
            if (static_cast<int>(acceptedEdges.size()) < N - 1 ||
                !solveGlobalPoses2D(N, anchor, acceptedEdges, globalPoses, &loopErrPx))
            {
                result.status = PreprocessStatus::ERR_STITCH_LOW_CONFIDENCE;
                result.message = "[物理熔断 2003] 2D 拓扑配准边不足或图不连通，无法完成全局平差!";
                result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                emitLog(logCb, LogLevel::ERR, result.message);
                return result;
            }
            result.loopClosureErrorPx = loopErrPx;

            // 记录行主序空间顺序
            std::vector<int> order(N);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const double tolY = 0.35 * std::min(alignedFloats[a].rows, alignedFloats[b].rows);
                if (std::abs(globalPoses[a].y - globalPoses[b].y) > tolY) return globalPoses[a].y < globalPoses[b].y;
                return globalPoses[a].x < globalPoses[b].x;
            });
            result.resolvedOrder = order;

            std::ostringstream gOss;
            gOss << "[Stage 2-2D] 拓扑=" << static_cast<int>(result.resolvedTopology)
                 << ", 有效边=" << acceptedEdges.size()
                 << ", 闭环平差最大残差=" << std::fixed << std::setprecision(3) << loopErrPx << " px";
            emitLog(logCb, LogLevel::INFO, gOss.str());

            // 2D 全局辐射度均衡 + Stage 3.5 SNR 均衡
            std::vector<cv::Mat> normFloats = isPseudoColorLut
                ? alignedFloats
                : normalizeChannelsGraph2D(alignedFloats, globalPoses, acceptedEdges, cfg, &result.channelDiags);
            std::vector<cv::Mat> eqFloats = isPseudoColorLut
                ? normFloats
                : equalizeChannelNoiseFloat(normFloats, cfg, &result.channelDiags, &result.targetNoiseSigma);

            std::vector<cv::Mat> stitchInputs = eqFloats;
            if (preserveColor) {
                if (isPseudoColorLut) {
                    stitchInputs = alignedColorFloats;
                } else {
                    stitchInputs.resize(N);
                    for (int i = 0; i < N; ++i) {
                        stitchInputs[i] = applyLinearAndShadingActiveOnly(
                            alignedColorFloats[i], result.channelDiags[i].normGain,
                            result.channelDiags[i].normBias, 0.0, 0.0, actTh);
                    }
                }
            }

            for (int i = 0; i < N; ++i) {
                result.channelDiags[i].postChannelMean = computeValidChannelMean(eqFloats[i], cfg);
                if (cfg.enablePhysicalFuses && !isPseudoColorLut &&
                    result.channelDiags[i].noiseSigmaBefore > 0.1 &&
                    result.channelDiags[i].snrDbBefore < cfg.minChannelSnrFuseDb)
                {
                    result.status = PreprocessStatus::ERR_CHANNEL_SNR_CRITICAL;
                    result.message = "[物理熔断 2004] Ch" + std::to_string(i) + " 信噪比跌破红线";
                    result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                    emitLog(logCb, LogLevel::ERR, result.message);
                    return result;
                }
            }

            cv::Mat detectStitchedFloat, displayStitchedFloat;
            std::string stitchErr;
            if (!stitchChannels2DGeneric(stitchInputs, globalPoses, cfg,
                                         detectStitchedFloat, displayStitchedFloat, result.coverageMap, &stitchErr))
            {
                result.status = PreprocessStatus::ERR_INTERNAL;
                result.message = stitchErr;
                result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                emitLog(logCb, LogLevel::ERR, result.message);
                return result;
            }
            for (int i = 0; i < N; ++i) result.channelDiags[i].globalPose = globalPoses[i];

            cv::Mat detectFinalFloat = isPseudoColorLut ? detectStitchedFloat
                                                        : sharpenUltrasonicImageFloat(detectStitchedFloat, cfg);
            cv::Mat displayFinalFloat = (cfg.generateDisplayImg && !isPseudoColorLut && cfg.enableSharpen)
                                      ? sharpenUltrasonicImageFloat(displayStitchedFloat, cfg)
                                      : (cfg.generateDisplayImg ? displayStitchedFloat : detectFinalFloat);

            result.detectImg  = convertFinalFloatToOutput(detectFinalFloat, output16Bit, cfg.input16BitMaxValue);
            result.displayImg = convertFinalFloatToOutput(displayFinalFloat, output16Bit, cfg.input16BitMaxValue);

            if (cfg.enableQualityWarning) {
                cv::Mat auditU8;
                cv::Mat auditSrc = preserveColor ? computePseudoColorGuidanceFloat(detectFinalFloat) : detectFinalFloat;
                auditSrc.convertTo(auditU8, CV_8UC1);
                inspectQualityArtifacts(auditU8, cfg, result.bubbleAreaPx, result.saturatedAreaPx);
                result.qualityWarning = (result.bubbleAreaPx >= cfg.bubbleAlertAreaPx) ||
                                        (result.saturatedAreaPx >= cfg.saturatedAlertAreaPx);
            }

            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            result.status = result.qualityWarning ? PreprocessStatus::WARN_NEED_REVIEW
                          : (anyFallback ? PreprocessStatus::WARN_FALLBACK_USED : PreprocessStatus::OK);
            result.message = "2D 多通道预处理与全局闭环拼接完成";
            return result;
        }

        // ====================================================================
        // 分支 B：1xN 纵向排布（默认） & Nx1 横向排布（零重复代码转置复用全部高精阶段）
        // ====================================================================
        const bool isHorizontal = (cfg.topology == ChannelTopology::HORIZONTAL_NX1);
        std::vector<cv::Mat> workFloats(N), workColorFloats(N);
        if (isHorizontal) {
            for (int i = 0; i < N; ++i) {
                cv::transpose(alignedFloats[i], workFloats[i]);
                if (preserveColor) cv::transpose(alignedColorFloats[i], workColorFloats[i]);
            }
        } else {
            workFloats = alignedFloats;
            workColorFloats = alignedColorFloats;
        }

        // Stage 1.5 (可选盲搜) + Stage 2: 并发多尺度多子块重叠区亚像素配准
        const bool runBlindOverlap = cfg.autoEstimateOverlap || (cfg.nominalOverlapY <= 0);
        std::vector<int> effectiveOvs(N - 1, cfg.nominalOverlapY);
        std::vector<cv::Point2d> initGuesses(N - 1, cv::Point2d(0.0, 0.0));
        std::vector<cv::Point2d> relativeOffsets(N - 1);

        cv::parallel_for_(cv::Range(0, N - 1), [&](const cv::Range& r) {
            for (int i = r.start; i < r.end; ++i) {
                const cv::Point2d fallback = (i < static_cast<int>(cfg.fallbackOffsets.size()))
                                           ? cfg.fallbackOffsets[i]
                                           : cv::Point2d(0.0, 0.0);
                int ovUse = cfg.nominalOverlapY;
                cv::Point2d guess(0.0, 0.0);
                bool usedAuto = false;
                CoarseOverlapEstimate coarse;

                if (runBlindOverlap) {
                    coarse = estimateCoarseOverlapFFTCore(
                        workFloats[i], workFloats[i + 1],
                        preserveColor ? &workColorFloats[i] : nullptr,
                        preserveColor ? &workColorFloats[i + 1] : nullptr,
                        cfg);
                    if (coarse.valid) {
                        ovUse = static_cast<int>(std::round(coarse.overlapPx));
                        guess.x = coarse.lateralDx;
                        usedAuto = true;
                    }
                }
                effectiveOvs[i] = ovUse;
                initGuesses[i]  = guess;

                WaferPreprocessConfig s2Cfg = cfg;
                if (usedAuto) {
                    s2Cfg.searchMarginX = std::max(cfg.searchMarginX, 12);
                    s2Cfg.searchMarginY = std::min(std::max(cfg.searchMarginY, 12), std::max(4, (ovUse - 8) / 2));
                }

                cv::Point2d rawOff = calcChannelOverlapOffsetCore(
                    workFloats[i], workFloats[i + 1],
                    preserveColor ? &workColorFloats[i] : nullptr,
                    preserveColor ? &workColorFloats[i + 1] : nullptr,
                    s2Cfg, fallback, &result.channelDiags[i + 1], ovUse, guess);

                if (usedAuto && result.channelDiags[i + 1].usedFallbackOffset && coarse.znccScore >= 0.40) {
                    // 盲搜高置信度兜底，避免低纹理区被细尺度拒绝
                    rawOff = cv::Point2d(coarse.lateralDx, 0.0);
                    result.channelDiags[i + 1].usedFallbackOffset = false;
                    result.channelDiags[i + 1].matchConfidence = coarse.znccScore;
                    result.channelDiags[i + 1].matchPeakMargin = coarse.peakMargin;
                    result.channelDiags[i + 1].usedCoarseMatch = true;
                }

                // 统一折算到 cfg.nominalOverlapY 坐标系：H_up - nominalOverlapY + relOff.y == H_up - ovUse + rawOff.y
                const double yShift = static_cast<double>(cfg.nominalOverlapY - ovUse);
                relativeOffsets[i] = cv::Point2d(rawOff.x, rawOff.y + yShift);
                result.channelDiags[i + 1].overlapOffset = relativeOffsets[i];
                result.channelDiags[i + 1].discoveredOverlapPx = static_cast<double>(ovUse) - rawOff.y;
                result.channelDiags[i + 1].usedAutoOverlap = usedAuto;
            }
        });

        // Stage 2.5: 探头微倾斜刚体旋转纠偏（同步作用于彩色通道）
        bool anyRotated = false;
        std::vector<cv::Mat> deTiltedFloats = deTiltChannelsFloat(
            workFloats, cfg, &result.channelDiags, &anyRotated);
        std::vector<cv::Mat> deTiltedColorFloats = workColorFloats;

        if (anyRotated) {
            const int borderMode = isFullFovConfig(cfg) ? cv::BORDER_REPLICATE : cv::BORDER_CONSTANT;
            const int colorInterp = isPseudoColorLut ? cv::INTER_LINEAR : cv::INTER_CUBIC;
            for (int i = 0; i < N; ++i) {
                const double ang = result.channelDiags[i].appliedDeTiltDeg;
                if (std::abs(ang) > 1e-4) {
                    if (preserveColor) {
                        const int H = workColorFloats[i].rows, W = workColorFloats[i].cols;
                        cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(0.5f * W, 0.5f * H), -ang, 1.0);
                        cv::warpAffine(workColorFloats[i], deTiltedColorFloats[i], M, cv::Size(W, H),
                                       colorInterp, borderMode, cv::Scalar::all(0.0));
                        clampFloatInPlace(deTiltedColorFloats[i], 0.0f, 255.0f);
                    }
                    std::ostringstream toss;
                    toss << "[Stage 2.5] Ch" << i << " 施加刚体去倾斜旋转="
                         << std::fixed << std::setprecision(3) << ang << " deg";
                    emitLog(logCb, LogLevel::INFO, toss.str());
                }
            }
            cv::parallel_for_(cv::Range(0, N - 1), [&](const cv::Range& r) {
                for (int i = r.start; i < r.end; ++i) {
                    if (std::abs(result.channelDiags[i].appliedDeTiltDeg) > 1e-4 ||
                        std::abs(result.channelDiags[i + 1].appliedDeTiltDeg) > 1e-4)
                    {
                        const int ovUse = effectiveOvs[i];
                        const double yShift = static_cast<double>(cfg.nominalOverlapY - ovUse);
                        const cv::Point2d preRotSafe(relativeOffsets[i].x, relativeOffsets[i].y - yShift);
                        cv::Point2d rawOff = calcChannelOverlapOffsetCore(
                            deTiltedFloats[i], deTiltedFloats[i + 1],
                            preserveColor ? &deTiltedColorFloats[i] : nullptr,
                            preserveColor ? &deTiltedColorFloats[i + 1] : nullptr,
                            cfg, preRotSafe, &result.channelDiags[i + 1], ovUse, initGuesses[i]);
                        relativeOffsets[i] = cv::Point2d(rawOff.x, rawOff.y + yShift);
                        result.channelDiags[i + 1].overlapOffset = relativeOffsets[i];
                    }
                }
            });
        }

        int stitchFallbackCnt = 0;
        for (int i = 0; i < N - 1; ++i) {
            const auto& d = result.channelDiags[i + 1];
            if (d.usedFallbackOffset) { anyFallback = true; stitchFallbackCnt++; }
            std::ostringstream oss;
            oss << "[Stage 2] Ch" << i << "-Ch" << (i + 1)
                << " 偏移=(" << std::fixed << std::setprecision(2)
                << d.overlapOffset.x << ", " << d.overlapOffset.y
                << "), 置信度=" << d.matchConfidence
                << ", 次峰差=" << d.matchPeakMargin
                << ", 有效子块=" << d.validSubBlocks
                << ", 残余倾角=" << std::setprecision(3) << d.estimatedTiltDeg << " deg"
                << (d.usedAutoOverlap ? (" [盲搜ov=" + std::to_string(static_cast<int>(std::round(d.discoveredOverlapPx))) + "px]") : "")
                << (d.usedCoarseMatch ? " [2x粗尺度]" : "")
                << (d.usedFallbackOffset ? " [回退静态标定]" : "");
            emitLog(logCb, d.usedFallbackOffset ? LogLevel::WARN : LogLevel::INFO, oss.str());
        }

        // [物理熔断 2003] 所有相邻通道对重叠配准全部失锁 -> 拒绝硬拼!
        if (cfg.enablePhysicalFuses && stitchFallbackCnt == (N - 1)) {
            result.status = PreprocessStatus::ERR_STITCH_LOW_CONFIDENCE;
            result.message = "[物理熔断 2003] 全部 " + std::to_string(N - 1) + " 组相邻通道重叠配准均失锁，拒绝硬拼!";
            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            emitLog(logCb, LogLevel::ERR, result.message);
            return result;
        }

        // Stage 3: 多通道亚像素 + 真实方差比 Huber-Deming 线性归一化 + 1D 水距斜坡补偿
        std::vector<cv::Mat> normFloats = isPseudoColorLut
            ? deTiltedFloats
            : normalizeChannelGrayscaleFloat(deTiltedFloats, relativeOffsets, cfg, &result.channelDiags);

        if (!isPseudoColorLut) {
            for (int i = 0; i < N; ++i) {
                const auto& d = result.channelDiags[i];
                if (d.usedFallbackNorm) anyFallback = true;
                std::ostringstream oss;
                oss << "[Stage 3] Ch" << i << " 线性归一化: gain=" << std::fixed << std::setprecision(3)
                    << d.normGain << ", bias=" << std::setprecision(2) << d.normBias;
                if (std::abs(d.shadingSlope) > 1e-4 || std::abs(d.shadingIntercept) > 1e-4) {
                    oss << ", 水距斜坡(s0=" << std::setprecision(3) << d.shadingIntercept
                        << ", s1=" << d.shadingSlope << ")";
                }
                if (d.usedFallbackNorm) oss << " [回退静态平场]";
                emitLog(logCb, d.usedFallbackNorm ? LogLevel::WARN : LogLevel::INFO, oss.str());
            }
        }

        // Stage 3.5: 双尺度分通道 SNR 估计与粗细散斑自适应保边噪声均衡
        std::vector<cv::Mat> eqFloats = isPseudoColorLut
            ? normFloats
            : equalizeChannelNoiseFloat(normFloats, cfg, &result.channelDiags, &result.targetNoiseSigma);

        for (int i = 0; i < N; ++i) {
            result.channelDiags[i].postChannelMean = computeValidChannelMean(eqFloats[i], cfg);
            const auto& d = result.channelDiags[i];
            if (!isPseudoColorLut) {
                std::ostringstream oss;
                oss << "[Stage 3.5] Ch" << i << " 噪声 sigma: " << std::fixed << std::setprecision(2)
                    << d.noiseSigmaBefore << " (细=" << d.noiseSigmaFineBefore
                    << ", 粗2x=" << d.noiseSigmaCoarseBefore
                    << ", 比=" << d.coarsenessBefore << ") -> " << d.noiseSigmaAfter
                    << " (目标=" << result.targetNoiseSigma << "), SNR: "
                    << std::setprecision(1) << d.snrDbBefore << " -> " << d.snrDbAfter << " dB";
                if (d.noiseEqApplied) {
                    oss << " [已均衡 passes=" << d.noiseEqPasses
                        << ", alpha=" << std::setprecision(2) << d.noiseEqBlendAlpha
                        << (d.coarsenessBefore > cfg.snrCoarsenessThreshold ? ", 粗散斑大核" : "") << "]";
                } else {
                    oss << " [保持原样]";
                }
                emitLog(logCb, LogLevel::INFO, oss.str());

                // [物理熔断 2004] 单通道原始 SNR 跌破底线
                if (cfg.enablePhysicalFuses && d.noiseSigmaBefore > 0.1 && d.snrDbBefore < cfg.minChannelSnrFuseDb) {
                    result.status = PreprocessStatus::ERR_CHANNEL_SNR_CRITICAL;
                    std::ostringstream foss;
                    foss << "[物理熔断 2004] Ch" << i << " 信噪比 SNR=" << std::fixed << std::setprecision(1)
                         << d.snrDbBefore << " dB 低于底线 " << cfg.minChannelSnrFuseDb << " dB，拒绝放行!";
                    result.message = foss.str();
                    result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
                    emitLog(logCb, LogLevel::ERR, result.message);
                    return result;
                }
            }
        }

        // 准备 Stage 4 拼接输入（灰度 或 伪彩/真彩 3 通道）
        std::vector<cv::Mat> stitchInputs = eqFloats;
        if (preserveColor) {
            if (isPseudoColorLut) {
                stitchInputs = deTiltedColorFloats;
            } else {
                stitchInputs.resize(N);
                for (int i = 0; i < N; ++i) {
                    const auto& d = result.channelDiags[i];
                    stitchInputs[i] = applyLinearAndShadingActiveOnly(
                        deTiltedColorFloats[i], d.normGain, d.normBias,
                        d.shadingIntercept, d.shadingSlope, actTh);
                }
            }
        }

        // Stage 4: 局部 ROI 亚像素拼接（支持 HARD_SEAM / PEAK_MAX / MIN_ERROR_SEAM）
        cv::Mat detectStitchedFloat, displayStitchedFloat;
        std::vector<cv::Point2d> globalPoses;
        std::string stitchErr;
        if (!stitchChannelsLocalROIGeneric(
                stitchInputs, relativeOffsets, cfg,
                detectStitchedFloat, displayStitchedFloat, result.coverageMap, &globalPoses, &stitchErr))
        {
            result.status  = PreprocessStatus::ERR_INTERNAL;
            result.message = stitchErr;
            result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
            emitLog(logCb, LogLevel::ERR, result.message);
            return result;
        }

        // 若为 4x1 横向排布，将拼接结果与诊断位姿转置回原始图像坐标系
        if (isHorizontal) {
            cv::Mat detT, dispT, covT;
            cv::transpose(detectStitchedFloat, detT);   detectStitchedFloat = detT;
            cv::transpose(displayStitchedFloat, dispT); displayStitchedFloat = dispT;
            cv::transpose(result.coverageMap, covT);    result.coverageMap = covT;
            for (int i = 0; i < N; ++i) {
                result.channelDiags[i].globalPose = cv::Point2d(globalPoses[i].y, globalPoses[i].x);
                if (i > 0) {
                    auto& off = result.channelDiags[i].overlapOffset;
                    off = cv::Point2d(off.y, off.x);
                }
            }
        } else {
            for (int i = 0; i < N; ++i) {
                result.channelDiags[i].globalPose = globalPoses[i];
            }
        }

        // Stage 5: 保边去噪与软阈值防过冲 USM 边缘锐化（接缝窄带增量补算优化）
        cv::Mat detectFinalFloat = isPseudoColorLut
            ? detectStitchedFloat
            : sharpenUltrasonicImageFloat(detectStitchedFloat, cfg);
        result.detectImg = convertFinalFloatToOutput(detectFinalFloat, output16Bit, cfg.input16BitMaxValue);

        if (cfg.generateDisplayImg && !isPseudoColorLut && cfg.enableSharpen) {
            if (preserveColor) {
                cv::Mat displayFinalFloat = sharpenUltrasonicImageFloat(displayStitchedFloat, cfg);
                result.displayImg = convertFinalFloatToOutput(displayFinalFloat, output16Bit, cfg.input16BitMaxValue);
            } else {
                cv::Mat displayFinalFloat = detectFinalFloat.clone();
                const int H = detectStitchedFloat.rows;
                const int W = detectStitchedFloat.cols;
                const int gaussPad = static_cast<int>(std::ceil(3.0 * std::max(0.5, cfg.focalSpotRadiusPx)));
                const int bilatPad = std::max(1, cfg.bilateralD / 2);
                const int haloPad  = std::max(gaussPad, bilatPad) + 2;

                std::vector<std::pair<int, int>> bands;
                int rStart = -1;
                for (int r = 0; r < H; ++r) {
                    const float* pD = detectStitchedFloat.ptr<float>(r);
                    const float* pS = displayStitchedFloat.ptr<float>(r);
                    bool rowDiff = false;
                    for (int c = 0; c < W; ++c) {
                        if (std::abs(pD[c] - pS[c]) > 1e-4f) { rowDiff = true; break; }
                    }
                    if (rowDiff) {
                        if (rStart < 0) rStart = r;
                    } else if (rStart >= 0) {
                        int b0 = std::max(0, rStart - haloPad);
                        int b1 = std::min(H, r + haloPad);
                        if (!bands.empty() && b0 <= bands.back().second + 2 * haloPad) {
                            bands.back().second = std::max(bands.back().second, b1);
                        } else {
                            bands.emplace_back(b0, b1);
                        }
                        rStart = -1;
                    }
                }
                if (rStart >= 0) {
                    int b0 = std::max(0, rStart - haloPad);
                    int b1 = H;
                    if (!bands.empty() && b0 <= bands.back().second + 2 * haloPad) {
                        bands.back().second = std::max(bands.back().second, b1);
                    } else {
                        bands.emplace_back(b0, b1);
                    }
                }

                for (const auto& [b0, b1] : bands) {
                    int p0 = std::max(0, b0 - haloPad);
                    int p1 = std::min(H, b1 + haloPad);
                    cv::Mat subSharp = sharpenUltrasonicImageFloat(displayStitchedFloat.rowRange(p0, p1), cfg);
                    subSharp.rowRange(b0 - p0, b1 - p0).copyTo(displayFinalFloat.rowRange(b0, b1));
                }
                result.displayImg = convertFinalFloatToOutput(displayFinalFloat, output16Bit, cfg.input16BitMaxValue);
            }
        } else if (cfg.generateDisplayImg) {
            result.displayImg = convertFinalFloatToOutput(displayStitchedFloat, output16Bit, cfg.input16BitMaxValue);
        } else {
            result.displayImg = result.detectImg.clone();
        }

        // [质量门禁 3001] 晶圆内部封闭死黑气泡 / 强反光饱和伪影检测
        if (cfg.enableQualityWarning) {
            cv::Mat auditU8;
            if (!preserveColor && !output16Bit) {
                auditU8 = result.detectImg;
            } else {
                cv::Mat auditSrc = preserveColor ? computePseudoColorGuidanceFloat(detectFinalFloat) : detectFinalFloat;
                auditSrc.convertTo(auditU8, CV_8UC1);
            }
            inspectQualityArtifacts(auditU8, cfg, result.bubbleAreaPx, result.saturatedAreaPx);
            result.qualityWarning = (result.bubbleAreaPx >= cfg.bubbleAlertAreaPx) ||
                                    (result.saturatedAreaPx >= cfg.saturatedAlertAreaPx);
            if (result.qualityWarning) {
                std::ostringstream qoss;
                qoss << "[质量告警 3001 WARN_NEED_REVIEW] 检出晶圆内部耦合气泡面积=" << result.bubbleAreaPx
                     << " px (阈值=" << cfg.bubbleAlertAreaPx << "), 强反光饱和面积=" << result.saturatedAreaPx
                     << " px (阈值=" << cfg.saturatedAlertAreaPx << ")，建议人工复判!";
                emitLog(logCb, LogLevel::WARN, qoss.str());
            }
        }

        result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
        if (result.qualityWarning) {
            result.status  = PreprocessStatus::WARN_NEED_REVIEW;
            result.message = "预处理完成，但检出晶圆内部气泡或强反光饱和伪影（3001 建议人工复判）";
        } else if (anyFallback) {
            result.status  = PreprocessStatus::WARN_FALLBACK_USED;
            result.message = "预处理完成（部分通道触发了护栏降级或静态回退 3002）";
        } else {
            result.status  = PreprocessStatus::OK;
            result.message = "预处理全链路成功完成";
        }

        std::ostringstream doneMsg;
        doneMsg << "[Pipeline 完成] 状态=" << result.statusCode() << " (" << statusName(result.status)
                << "), 通道数=" << N
                << ", 输出尺寸=" << result.detectImg.cols << "x" << result.detectImg.rows
                << " (" << result.outputBitDepth << "-bit, " << result.outputChannels << "ch)"
                << ", 总耗时=" << std::fixed << std::setprecision(1) << result.totalTimeMs << " ms";
        emitLog(logCb, LogLevel::INFO, doneMsg.str());
        return result;
    } catch (const std::exception& e) {
        result.status      = PreprocessStatus::ERR_INTERNAL;
        result.message     = std::string("流水线运行异常: ") + e.what();
        result.totalTimeMs = (cv::getTickCount() - tStart) * 1000.0 / cv::getTickFrequency();
        emitLog(logCb, LogLevel::ERR, result.message);
        return result;
    }
}

// ============================================================================
// 全链路调参验收工具（含边界校验、噪声/梯度/过冲统计、残差图与剖面 CSV）
// ============================================================================
QualityAuditReport evaluateSharpeningQuality(
    const cv::Mat& beforeU8,
    const cv::Mat& afterU8,
    const cv::Rect& goodAreaROI,
    int profileRowY,
    const std::string& savePrefix,
    const LogCallback& logCb)
{
    QualityAuditReport rep;
    if (beforeU8.empty() || afterU8.empty() || beforeU8.size() != afterU8.size()) {
        emitLog(logCb, LogLevel::ERR, "[调参验收] 输入图像为空或尺寸不匹配");
        return rep;
    }

    const cv::Rect imgBounds(0, 0, beforeU8.cols, beforeU8.rows);
    const cv::Rect safeROI = goodAreaROI & imgBounds;
    if (safeROI.area() > 0) {
        cv::Scalar mB, sB, mA, sA;
        cv::meanStdDev(beforeU8(safeROI), mB, sB);
        cv::meanStdDev(afterU8(safeROI),  mA, sA);
        rep.bgStdBefore = sB[0];
        rep.bgStdAfter  = sA[0];
        rep.noisePass   = (rep.bgStdAfter <= rep.bgStdBefore * 1.02);
    }

    const int safeY = std::clamp(profileRowY, 0, beforeU8.rows - 1);
    const int bandY0 = std::max(0, safeY - 5);
    const int bandY1 = std::min(beforeU8.rows, safeY + 6);
    cv::Mat gxB, gxA;
    cv::Sobel(beforeU8.rowRange(bandY0, bandY1), gxB, CV_32F, 1, 0, 3);
    cv::Sobel(afterU8.rowRange(bandY0, bandY1),  gxA, CV_32F, 1, 0, 3);
    cv::Mat absGxB = cv::abs(gxB);
    cv::Mat absGxA = cv::abs(gxA);
    double maxGradB = 0.0;
    cv::minMaxLoc(absGxB, nullptr, &maxGradB);
    cv::Mat edgeMask = (absGxB >= std::max(30.0, 0.35 * maxGradB));
    if (cv::countNonZero(edgeMask) > 0) {
        rep.edgeGradBefore = cv::mean(absGxB, edgeMask)[0];
        rep.edgeGradAfter  = cv::mean(absGxA, edgeMask)[0];
    } else {
        rep.edgeGradBefore = cv::mean(absGxB)[0];
        rep.edgeGradAfter  = cv::mean(absGxA)[0];
    }
    if (rep.edgeGradBefore > 1e-5) {
        rep.gradGainPct = (rep.edgeGradAfter - rep.edgeGradBefore) / rep.edgeGradBefore * 100.0;
    }

    cv::Mat diff, diffAmp, heatmap;
    cv::absdiff(afterU8, beforeU8, diff);
    diff.convertTo(diffAmp, CV_8UC1, 5.0);
    cv::applyColorMap(diffAmp, heatmap, cv::COLORMAP_JET);
    if (!savePrefix.empty()) {
        cv::imwrite(savePrefix + "_residual_heatmap.png", heatmap);
    }

    cv::Mat kernel3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::Mat lo2D, hi2D;
    cv::erode(beforeU8.rowRange(std::max(0, safeY - 1), std::min(beforeU8.rows, safeY + 2)), lo2D, kernel3);
    cv::dilate(beforeU8.rowRange(std::max(0, safeY - 1), std::min(beforeU8.rows, safeY + 2)), hi2D, kernel3);
    const int localRowIdx = safeY - std::max(0, safeY - 1);

    double maxOv = 0.0;
    std::ofstream ofs;
    if (!savePrefix.empty()) {
        ofs.open(savePrefix + "_profile.csv");
        if (ofs.is_open()) {
            ofs << "x,gray_before,gray_after\n";
        }
    }
    for (int x = 0; x < beforeU8.cols; ++x) {
        const int gb = beforeU8.at<uchar>(safeY, x);
        const int ga = afterU8.at<uchar>(safeY, x);
        if (ofs.is_open()) {
            ofs << x << "," << gb << "," << ga << "\n";
        }
        const int lo = static_cast<int>(lo2D.at<uchar>(localRowIdx, x));
        const int hi = static_cast<int>(hi2D.at<uchar>(localRowIdx, x));
        if (ga > hi) maxOv = std::max(maxOv, static_cast<double>(ga - hi));
        if (ga < lo) maxOv = std::max(maxOv, static_cast<double>(lo - ga));
    }
    rep.maxOvershoot = maxOv;

    std::ostringstream oss;
    oss << "[调参验收] 良品区噪声 sigma: 原图=" << std::fixed << std::setprecision(2)
        << rep.bgStdBefore << " -> 处理后=" << rep.bgStdAfter
        << (rep.noisePass ? " [PASS]" : " [WARN: 噪声放大]")
        << " | 边缘梯度增益=" << std::setprecision(1) << rep.gradGainPct << "%"
        << " | 最大局部过冲=" << rep.maxOvershoot << " gray";
    emitLog(logCb, rep.noisePass ? LogLevel::INFO : LogLevel::WARN, oss.str());
    return rep;
}

} // namespace wafer_sam
