#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <vector>

// 混合范数平滑器：
// 目标：0.5*||x - y||_2^2 + lambda1*||D1 x||_1 + lambda2*||D2 x||_1
// 使用 OSQP-Eigen 将 L1 转换为线性约束的 QP 进行求解。

class MixedNormSmoother {
public:
    struct Options {
        double lambda1 = 0.0; // 一阶差分 L1 权重（TV）
        double lambda2 = 0.0; // 二阶差分 L1 权重（曲率）
        bool useFirstOrder = true;  // 是否包含 D1 项
        bool useSecondOrder = true; // 是否包含 D2 项
        int maxIterations = 4000;
        double rho = 0.1; // OSQP rho
        double epsAbs = 1e-4;
        double epsRel = 1e-4;
        bool verbose = false;
        bool warmStart = true;
    };

    explicit MixedNormSmoother(const Options& options);

    // 对列向量 y（N×1）进行平滑，返回 x（N×1）
    Eigen::VectorXd smooth1D(const Eigen::VectorXd& y) const;

    // 对矩阵 Y（N×K）按列独立平滑，返回 X（N×K）
    Eigen::MatrixXd smoothMultiChannel(const Eigen::MatrixXd& Y) const;

private:
    Options options_;

    static Eigen::SparseMatrix<double> buildFirstOrderDiffMatrix(int N);
    static Eigen::SparseMatrix<double> buildSecondOrderDiffMatrix(int N);
};


