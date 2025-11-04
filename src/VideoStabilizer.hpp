#pragma once

#include <Eigen/Core>
#include <string>

struct StabilizerOptions {
    double cropRatio = 0.9;
    double w0 = 1.0, w1 = 1.0, w2 = 10000.0, w3 = 100.0;
};

class VideoStabilizer {
public:
    // 读取视频，估计逐帧单应，构建 QP 并输出稳定化后的视频
    static bool stabilize(const std::string& inPath, const std::string& outPath, const StabilizerOptions& opt);
};


