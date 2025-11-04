#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <vector>

// 复现 Python stabilize_video 的优化：
// 变量按帧堆叠 p,e1,e2,e3 以及 L1 对应的 te1,te2,te3。
// 目标：w0 * 0.5*||p||_2^2 + w1 * 1^T te1 + w2 * 1^T te2 + w3 * 1^T te3
// 约束：
// - 几何/边界/畸变/面积/边长 线性不等式
// - e1/e2/e3 与 p 的差分等式（通过 <= 和 >= 实现）
// - |e*|<=te* 的 L1 线性化

struct HomographyQPWeights {
    double w0 = 1.0; // L2(p)
    double w1 = 1.0; // L1(e1)
    double w2 = 1.0; // L1(e2)
    double w3 = 1.0; // L1(e3)
};

struct HomographyQPCrop {
    double cropRatio = 0.9; // 与 Python 一致
};

class HomographyQP {
public:
    // 输入：Fmat (no_frames x 3 x 3)，frame_shape [w,h]
    HomographyQP(const Eigen::MatrixXd& Fmat_flattened, int noFrames, int width, int height,
                 const HomographyQPWeights& weights, const HomographyQPCrop& crop);

    // 求解，返回 Bmat (no_frames x 3 x 3)
    Eigen::MatrixXd solve();

private:
    int noFrames_;
    int width_;
    int height_;
    HomographyQPWeights weights_;
    HomographyQPCrop crop_;

    // Fmat_ 以 (noFrames x 9) 展开存储
    Eigen::MatrixXd Fmat9_;

    // 内部辅助：构造 fmat(log 空间) (noFrames x 9)
    Eigen::MatrixXd computeLogF() const;
};


