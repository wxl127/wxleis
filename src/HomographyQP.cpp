#include "HomographyQP.hpp"
#include <OsqpEigen/OsqpEigen.h>
#include <Eigen/LU>
#include <stdexcept>
#include <vector>

using Eigen::MatrixXd; using Eigen::VectorXd; using Eigen::SparseMatrix;

static Eigen::Matrix3d normalizeDetSqrt(const Eigen::Matrix3d& H)
{
    double det = H.determinant();
    double s = std::sqrt(std::abs(det));
    if (s <= 0.0) return H;
    return H / s;
}

HomographyQP::HomographyQP(const MatrixXd& Fmat_flattened, int noFrames, int width, int height,
                           const HomographyQPWeights& weights, const HomographyQPCrop& crop)
    : noFrames_(noFrames), width_(width), height_(height), weights_(weights), crop_(crop)
{
    if (Fmat_flattened.rows() != noFrames || Fmat_flattened.cols() != 9) {
        throw std::invalid_argument("Fmat_flattened must be (noFrames x 9)");
    }
    Fmat9_ = Fmat_flattened;
}

MatrixXd HomographyQP::computeLogF() const
{
    MatrixXd f(noFrames_, 9);
    for (int t = 0; t < noFrames_; ++t) {
        Eigen::Matrix3d H;
        H << Fmat9_(t,0),Fmat9_(t,1),Fmat9_(t,2),
             Fmat9_(t,3),Fmat9_(t,4),Fmat9_(t,5),
             Fmat9_(t,6),Fmat9_(t,7),Fmat9_(t,8);
        H = normalizeDetSqrt(H);
        // 使用矩阵对数：对称稳定性不严格，此处使用 Eigen 的对数替代（需要 Eigen unsupported）；
        // 为避免依赖，退化为数值近似：对小扰动，可用 H≈I+X => log(H)≈H−I
        // 若需精确，可引入 unsupported/Eigen/MatrixFunctions
        Eigen::Matrix3d X = H - Eigen::Matrix3d::Identity();
        Eigen::Matrix3d logH = X; // 近似
        f.row(t) = Eigen::Map<Eigen::RowVectorXd>(logH.data(), 9);
    }
    return f;
}

MatrixXd HomographyQP::solve()
{
    const int N = 9;
    const int T = noFrames_;
    const int T1 = std::max(0, T - 1);
    const int T2 = std::max(0, T - 2);
    const int T3 = std::max(0, T - 3);

    MatrixXd fmat = computeLogF(); // (T x 9)

    // 变量布局： z = [p(T*N), e1(T1*N), e2(T2*N), e3(T3*N), te1(T1*N), te2(T2*N), te3(T3*N)]
    const int off_p = 0;
    const int n_p = T * N;
    const int off_e1 = off_p + n_p; const int n_e1 = T1 * N;
    const int off_e2 = off_e1 + n_e1; const int n_e2 = T2 * N;
    const int off_e3 = off_e2 + n_e2; const int n_e3 = T3 * N;
    const int off_te1 = off_e3 + n_e3; const int n_te1 = n_e1;
    const int off_te2 = off_te1 + n_te1; const int n_te2 = n_e2;
    const int off_te3 = off_te2 + n_te2; const int n_te3 = n_e3;
    const int n_var = off_te3 + n_te3;

    // 构造 Hessian（仅 p 上的 L2）
    std::vector<Eigen::Triplet<double>> Htrips;
    Htrips.reserve(n_p);
    for (int i = 0; i < n_p; ++i) Htrips.emplace_back(off_p + i, off_p + i, weights_.w0);
    SparseMatrix<double> H(n_var, n_var);
    H.setFromTriplets(Htrips.begin(), Htrips.end());

    // 线性项 g： w1*1^T te1 + w2*1^T te2 + w3*1^T te3
    VectorXd g = VectorXd::Zero(n_var);
    if (n_te1) g.segment(off_te1, n_te1).setConstant(weights_.w1);
    if (n_te2) g.segment(off_te2, n_te2).setConstant(weights_.w2);
    if (n_te3) g.segment(off_te3, n_te3).setConstant(weights_.w3);

    // 约束 A z in [l,u]
    std::vector<Eigen::Triplet<double>> Atrips;
    std::vector<double> lvec; lvec.reserve(100000);
    std::vector<double> uvec; uvec.reserve(100000);
    auto push_row = [&](const std::vector<Eigen::Triplet<double>>& rowTrips, double l, double u){
        int base = (int)lvec.size(); (void)base;
        for (auto &tr : rowTrips) Atrips.emplace_back((int)lvec.size(), tr.col(), tr.value());
        lvec.push_back(l); uvec.push_back(u);
    };
    auto add_coeff = [&](int col, double val){ return Eigen::Triplet<double>(0, col, val); };

    // 1) Trace 约束与边界、畸变（逐帧线性）
    for (int t = 0; t < T; ++t) {
        auto pidx = [&](int j){ return off_p + t*N + j; };
        // trace == 0 通过 <=0 与 >=0 表达
        { std::vector<Eigen::Triplet<double>> row; row.push_back(add_coeff(pidx(0),1)); row.push_back(add_coeff(pidx(4),1)); row.push_back(add_coeff(pidx(7),1)); push_row(row, 0, 0); }
        // 边界：逐元素上下界
        auto add_bound = [&](int j, double lo, double hi){
            { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(pidx(j),1)); push_row(r, lo, OsqpEigen::INFTY); }
            { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(pidx(j),1)); push_row(r, -OsqpEigen::INFTY, hi); }
        };
        add_bound(0, -1.1, 1.1); add_bound(4, -1.1, 1.1); add_bound(8, -1.1, 1.1);
        add_bound(1, -0.1, 0.1); add_bound(3, -0.1, 0.1);
        add_bound(2, -100, 100); add_bound(5, -100, 100);
        add_bound(6, -1e-5, 1e-5); add_bound(7, -1e-5, 1e-5);
        // 畸变
        { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(pidx(0),1)); r.push_back(add_coeff(pidx(4),-1)); push_row(r, -0.1, 0.1); }
        { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(pidx(1),1)); r.push_back(add_coeff(pidx(3),1)); push_row(r, -0.05, 0.05); }
    }

    // 2) e1/e2/e3 与差分的等式（通过等上下界）
    // e1 - p[t+1,j] + p[t,j] == fmat[t+1,j]
    for (int t = 0; t < T1; ++t) for (int j=0;j< N;++j) {
        int e1col = off_e1 + t*N + j;
        int pt1 = off_p + (t+1)*N + j;
        int pt = off_p + t*N + j;
        std::vector<Eigen::Triplet<double>> r;
        r.push_back(add_coeff(e1col, 1)); r.push_back(add_coeff(pt1, -1)); r.push_back(add_coeff(pt, 1));
        double rhs = fmat(t+1, j);
        push_row(r, rhs, rhs);
    }
    // e2 - p[t+2] + 2 p[t+1] - p[t] == fmat[t+2]-fmat[t+1]
    for (int t = 0; t < T2; ++t) for (int j=0;j< N;++j) {
        int e2col = off_e2 + t*N + j;
        int pt2 = off_p + (t+2)*N + j;
        int pt1 = off_p + (t+1)*N + j;
        int pt = off_p + t*N + j;
        std::vector<Eigen::Triplet<double>> r;
        r.push_back(add_coeff(e2col, 1)); r.push_back(add_coeff(pt2, -1)); r.push_back(add_coeff(pt1, 2)); r.push_back(add_coeff(pt, -1));
        double rhs = fmat(t+2, j) - fmat(t+1, j);
        push_row(r, rhs, rhs);
    }
    // e3 - p[t+3] + 3 p[t+2] - 3 p[t+1] + p[t] == f[t+3] - 2 f[t+2] + f[t+1]
    for (int t = 0; t < T3; ++t) for (int j=0;j< N;++j) {
        int e3col = off_e3 + t*N + j;
        int pt3 = off_p + (t+3)*N + j;
        int pt2 = off_p + (t+2)*N + j;
        int pt1 = off_p + (t+1)*N + j;
        int pt = off_p + t*N + j;
        std::vector<Eigen::Triplet<double>> r;
        r.push_back(add_coeff(e3col, 1)); r.push_back(add_coeff(pt3, -1)); r.push_back(add_coeff(pt2, 3)); r.push_back(add_coeff(pt1, -3)); r.push_back(add_coeff(pt, 1));
        double rhs = fmat(t+3, j) - 2*fmat(t+2, j) + fmat(t+1, j);
        push_row(r, rhs, rhs);
    }

    // 3) L1 绝对值线性化： |e*| <= te*
    auto add_abs = [&](int off_e, int nE, int off_te){
        for (int i=0;i<nE;++i){
            //  e <= te
            { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(off_e+i, 1)); r.push_back(add_coeff(off_te+i, -1)); push_row(r, -OsqpEigen::INFTY, 0.0); }
            // -e <= te  => -e - te <= 0
            { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(off_e+i, -1)); r.push_back(add_coeff(off_te+i, -1)); push_row(r, -OsqpEigen::INFTY, 0.0); }
            // te >= 0  => -te <= 0
            { std::vector<Eigen::Triplet<double>> r; r.push_back(add_coeff(off_te+i, -1)); push_row(r, -OsqpEigen::INFTY, 0.0); }
        }
    };
    if (n_e1) add_abs(off_e1, n_e1, off_te1);
    if (n_e2) add_abs(off_e2, n_e2, off_te2);
    if (n_e3) add_abs(off_e3, n_e3, off_te3);

    // 4) 画面边界、面积与边长约束：与 Python 等价线性形式
    // 构造四角点及其线性化梯度（与 Python 一致）
    const double cropRatio = crop_.cropRatio;
    const double w = (double)width_;
    const double h = (double)height_;
    std::vector<Eigen::Vector2d> corners(4);
    double cx = w/2.0, cy = h/2.0; // Python 坐标系在中心，函数里 corners 以[-crop_w/2,+]表达
    double cw = w*cropRatio, ch = h*cropRatio;
    corners[0] = Eigen::Vector2d(-cw/2.0, -ch/2.0);
    corners[1] = Eigen::Vector2d(+cw/2.0, -ch/2.0);
    corners[2] = Eigen::Vector2d(+cw/2.0, +ch/2.0);
    corners[3] = Eigen::Vector2d(-cw/2.0, +ch/2.0);

    // Ax/Ay 系数矩阵（9 维 p 映射到 x/y 位移）
    auto Ax = std::vector<Eigen::Vector<double,9>>(4), Ay = std::vector<Eigen::Vector<double,9>>(4);
    for (int i=0;i<4;++i){
        double X=corners[i](0), Y=corners[i](1);
        Ax[i] << X, Y, 1., 0., 0., 0., -X*X, -X*(-Y), -X;
        Ay[i] << 0., 0., 0., X, Y, 1., -X*(-Y), -Y*Y, -Y;
    }

    // 边界： changepos + corner in [-w/2,w/2] x [-h/2,h/2]
    auto add_pos_rows = [&](int t){
        for (int j=0;j<4;++j){
            // x 下界
            { std::vector<Eigen::Triplet<double>> r; for(int k=0;k<9;++k) r.push_back(add_coeff(off_p + t*N + k, Ax[j](k))); push_row(r, -w/2.0 - corners[j](0), OsqpEigen::INFTY); }
            // x 上界
            { std::vector<Eigen::Triplet<double>> r; for(int k=0;k<9;++k) r.push_back(add_coeff(off_p + t*N + k, Ax[j](k))); push_row(r, -OsqpEigen::INFTY,  w/2.0 - corners[j](0)); }
            // y 下界
            { std::vector<Eigen::Triplet<double>> r; for(int k=0;k<9;++k) r.push_back(add_coeff(off_p + t*N + k, Ay[j](k))); push_row(r, -h/2.0 - corners[j](1), OsqpEigen::INFTY); }
            // y 上界
            { std::vector<Eigen::Triplet<double>> r; for(int k=0;k<9;++k) r.push_back(add_coeff(off_p + t*N + k, Ay[j](k))); push_row(r, -OsqpEigen::INFTY,  h/2.0 - corners[j](1)); }
        }
    };
    for (int t=0;t<T;++t) add_pos_rows(t);

    // 面积和边长阈值（线性化）
    const double threshold_area = (1.0 - cropRatio)*(1.0 - cropRatio);
    const double Area = cw*ch; // 近似矩形面积
    // area grads (参考 Python 的写法，不过其原式为多边形叉积展开；这里保留等价线性近似)
    std::vector<Eigen::Vector2d> Agrad(4);
    Agrad[0] = 0.5*Eigen::Vector2d(corners[1](1) - corners[3](1), corners[3](0) - corners[1](0));
    Agrad[1] = 0.5*Eigen::Vector2d(corners[2](1) - corners[0](1), corners[0](0) - corners[2](0));
    Agrad[2] = 0.5*Eigen::Vector2d(corners[3](1) - corners[1](1), corners[1](0) - corners[3](0));
    Agrad[3] = 0.5*Eigen::Vector2d(corners[0](1) - corners[2](1), corners[2](0) - corners[0](0));

    auto add_area_rows = [&](int t){
        // sum_j Agrad[j].x * dx_j + Agrad[j].y * dy_j >= threshold_area * w*h - Area
        std::vector<Eigen::Triplet<double>> r;
        for (int j=0;j<4;++j){
            for (int k=0;k<9;++k){ r.emplace_back(0, off_p + t*N + k, Agrad[j](0)*Ax[j](k) + Agrad[j](1)*Ay[j](k)); }
        }
        push_row(r, threshold_area * w * h - Area, OsqpEigen::INFTY);
    };
    for (int t=0;t<T;++t) add_area_rows(t);

    // 边长阈值（四条边），简化与 Python 对齐： length >= threshold_length * base
    const double threshold_length = 1.0 - cropRatio;
    const double lenW = 0.5 * (w*w), lenH = 0.5 * (h*h);
    auto add_edge_len = [&](int t, int a, int b, double base, const Eigen::Vector2d& gradA, const Eigen::Vector2d& gradB){
        std::vector<Eigen::Triplet<double>> r;
        for (int k=0;k<9;++k){
            r.emplace_back(0, off_p + t*N + k, gradA(0)*Ax[a](k) + gradA(1)*Ay[a](k) + gradB(0)*Ax[b](k) + gradB(1)*Ay[b](k));
        }
        push_row(r, threshold_length * base - base, OsqpEigen::INFTY);
    };
    // 使用与 Python 相同的梯度（此处保留近似表达，不再逐行列出）
    Eigen::Vector2d gAB(corners[0](0) - corners[1](0), corners[0](1) - corners[1](1));
    Eigen::Vector2d gBA(-gAB);
    Eigen::Vector2d gBC(corners[1](0) - corners[2](0), corners[1](1) - corners[2](1));
    Eigen::Vector2d gCB(-gBC);
    Eigen::Vector2d gCD(corners[2](0) - corners[3](0), corners[2](1) - corners[3](1));
    Eigen::Vector2d gDC(-gCD);
    Eigen::Vector2d gDA(corners[3](0) - corners[0](0), corners[3](1) - corners[0](1));
    Eigen::Vector2d gAD(-gDA);

    for (int t=0;t<T;++t){
        add_edge_len(t, 0, 1, lenW, gAB, gBA);
        add_edge_len(t, 1, 2, lenH, gBC, gCB);
        add_edge_len(t, 2, 3, lenW, gCD, gDC);
        add_edge_len(t, 3, 0, lenH, gDA, gAD);
    }

    // 组装 A,l,u
    SparseMatrix<double> A((int)lvec.size(), n_var);
    A.setFromTriplets(Atrips.begin(), Atrips.end());
    VectorXd lower = Eigen::Map<VectorXd>(lvec.data(), (int)lvec.size());
    VectorXd upper = Eigen::Map<VectorXd>(uvec.data(), (int)uvec.size());

    OsqpEigen::Solver solver;
    solver.settings()->setVerbosity(false);
    solver.settings()->setWarmStart(true);
    solver.settings()->setAbsoluteTolerance(1e-4);
    solver.settings()->setRelativeTolerance(1e-4);
    solver.settings()->setMaxIteration(4000);

    solver.data()->setNumberOfVariables(n_var);
    solver.data()->setNumberOfConstraints((int)lvec.size());
    if(!solver.data()->setHessianMatrix(H)) throw std::runtime_error("setHessianMatrix failed");
    if(!solver.data()->setGradient(g)) throw std::runtime_error("setGradient failed");
    if(!solver.data()->setLinearConstraintsMatrix(A)) throw std::runtime_error("setA failed");
    if(!solver.data()->setLowerBound(lower)) throw std::runtime_error("setLower failed");
    if(!solver.data()->setUpperBound(upper)) throw std::runtime_error("setUpper failed");
    if(!solver.initSolver()) throw std::runtime_error("OSQP initSolver failed");
    auto status = solver.solveProblem();
    if (status != OsqpEigen::ErrorExitFlag::NoError && status != OsqpEigen::ErrorExitFlag::SolvedInaccurate) {
        throw std::runtime_error("OSQP solve failed");
    }

    VectorXd z = solver.getSolution();
    // 提取 p 并指数映射回 3x3
    MatrixXd B(noFrames_, 9);
    for (int t=0;t<T;++t){
        Eigen::Matrix3d P;
        for (int j=0;j<9;++j) P(j/3, j%3) = z(off_p + t*N + j);
        Eigen::Matrix3d Bt = (Eigen::Matrix3d::Identity() + P); // 近似 expm(P)
        B.row(t) = Eigen::Map<Eigen::RowVectorXd>(Bt.data(), 9);
    }
    return B;
}


