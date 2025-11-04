#include "MixedNormSmoother.hpp"

#include <OsqpEigen/OsqpEigen.h>
#include <cassert>

using Eigen::MatrixXd;
using Eigen::SparseMatrix;
using Eigen::VectorXd;

MixedNormSmoother::MixedNormSmoother(const Options& options)
    : options_(options) {}

SparseMatrix<double> MixedNormSmoother::buildFirstOrderDiffMatrix(int N) {
    // (N-1) x N, rows: i=0..N-2, [i,i] = -1, [i,i+1] = 1
    assert(N >= 2);
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(2 * (N - 1));
    for (int i = 0; i < N - 1; ++i) {
        trips.emplace_back(i, i, -1.0);
        trips.emplace_back(i, i + 1, 1.0);
    }
    SparseMatrix<double> D1(N - 1, N);
    D1.setFromTriplets(trips.begin(), trips.end());
    return D1;
}

SparseMatrix<double> MixedNormSmoother::buildSecondOrderDiffMatrix(int N) {
    // (N-2) x N, rows: i=0..N-3, [i,i] = 1, [i,i+1] = -2, [i,i+2] = 1
    assert(N >= 3);
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(3 * (N - 2));
    for (int i = 0; i < N - 2; ++i) {
        trips.emplace_back(i, i, 1.0);
        trips.emplace_back(i, i + 1, -2.0);
        trips.emplace_back(i, i + 2, 1.0);
    }
    SparseMatrix<double> D2(N - 2, N);
    D2.setFromTriplets(trips.begin(), trips.end());
    return D2;
}

VectorXd MixedNormSmoother::smooth1D(const VectorXd& y) const {
    const int N = static_cast<int>(y.size());
    if (N == 0) return VectorXd();
    if (N == 1) return y;

    const bool useD1 = options_.useFirstOrder && options_.lambda1 > 0.0 && N >= 2;
    const bool useD2 = options_.useSecondOrder && options_.lambda2 > 0.0 && N >= 3;

    // Variables: x (N), u (|D1|), v (|D2|)
    const int n_u = useD1 ? (N - 1) : 0;
    const int n_v = useD2 ? (N - 2) : 0;
    const int n_var = N + n_u + n_v;

    // Constraints:
    // -u <= D1 x <= u  => 2*(N-1)
    // -v <= D2 x <= v  => 2*(N-2)
    // u >= 0, v >= 0   => lower bounds 0 on u,v (via bounds on identity rows)
    // 我们将非负约束作为上下界而非额外行：选择把 u,v 行作为变量上/下界？
    // OSQP 使用变量上下界较繁，我们采用线性约束 I*u >= 0, I*v >= 0
    const int m_pair = 2 * n_u + 2 * n_v; // for D1/D2 box
    const int m_pos = n_u + n_v;          // for u>=0,v>=0
    const int n_con = m_pair + m_pos;

    // Build Hessian H
    // 0.5*||x - y||^2 = 0.5*x^T I x - y^T x + const
    std::vector<Eigen::Triplet<double>> Htrips;
    Htrips.reserve(N);
    for (int i = 0; i < N; ++i) Htrips.emplace_back(i, i, 1.0);
    SparseMatrix<double> H(n_var, n_var);
    H.setFromTriplets(Htrips.begin(), Htrips.end());

    // Gradient g: [-y; lambda1*1; lambda2*1]
    VectorXd g = VectorXd::Zero(n_var);
    g.head(N) = -y;
    if (useD1) g.segment(N, n_u).setConstant(options_.lambda1);
    if (useD2) g.tail(n_v).setConstant(options_.lambda2);

    // Build A, l, u
    std::vector<Eigen::Triplet<double>> Atrips;
    Atrips.reserve( (useD1?2*(N-1):0) * 2 + (useD2?2*(N-2):0) * 2 + (n_u + n_v) );

    auto addBlock = [&](int row, int col, double val){ Atrips.emplace_back(row, col, val); };

    int row = 0;
    // D1 box: -u <= D1 x <= u => two constraints stacked
    SparseMatrix<double> D1;
    if (useD1) {
        D1 = buildFirstOrderDiffMatrix(N);
        // 1)  D1 x - I u <= 0  => upper bound 0; lower -inf
        for (int k=0; k<D1.outerSize(); ++k) {
            for (SparseMatrix<double>::InnerIterator it(D1,k); it; ++it) {
                addBlock(row + it.row(), it.col(), it.value()); // x block
            }
        }
        for (int i = 0; i < n_u; ++i) addBlock(row + i, N + i, -1.0); // -u
        row += n_u;

        // 2) -D1 x - I u <= 0
        for (int k=0; k<D1.outerSize(); ++k) {
            for (SparseMatrix<double>::InnerIterator it(D1,k); it; ++it) {
                addBlock(row + it.row(), it.col(), -it.value());
            }
        }
        for (int i = 0; i < n_u; ++i) addBlock(row + i, N + i, -1.0);
        row += n_u;
    }

    // D2 box
    SparseMatrix<double> D2;
    if (useD2) {
        D2 = buildSecondOrderDiffMatrix(N);
        // 1)  D2 x - I v <= 0
        for (int k=0; k<D2.outerSize(); ++k) {
            for (SparseMatrix<double>::InnerIterator it(D2,k); it; ++it) {
                addBlock(row + it.row(), it.col(), it.value());
            }
        }
        for (int i = 0; i < n_v; ++i) addBlock(row + i, N + n_u + i, -1.0);
        row += n_v;

        // 2) -D2 x - I v <= 0
        for (int k=0; k<D2.outerSize(); ++k) {
            for (SparseMatrix<double>::InnerIterator it(D2,k); it; ++it) {
                addBlock(row + it.row(), it.col(), -it.value());
            }
        }
        for (int i = 0; i < n_v; ++i) addBlock(row + i, N + n_u + i, -1.0);
        row += n_v;
    }

    // u >= 0, v >= 0  => -I u <= 0 and -I v <= 0
    if (useD1) {
        for (int i = 0; i < n_u; ++i) addBlock(row + i, N + i, -1.0);
        row += n_u;
    }
    if (useD2) {
        for (int i = 0; i < n_v; ++i) addBlock(row + i, N + n_u + i, -1.0);
        row += n_v;
    }

    SparseMatrix<double> A(n_con, n_var);
    A.setFromTriplets(Atrips.begin(), Atrips.end());

    VectorXd lower = VectorXd::Constant(n_con, -OsqpEigen::INFTY);
    VectorXd upper = VectorXd::Zero(n_con);

    OsqpEigen::Solver solver;
    solver.settings()->setVerbosity(options_.verbose);
    solver.settings()->setWarmStart(options_.warmStart);
    solver.settings()->setMaxIteration(options_.maxIterations);
    solver.settings()->setAbsoluteTolerance(options_.epsAbs);
    solver.settings()->setRelativeTolerance(options_.epsRel);
    solver.settings()->setRho(options_.rho);

    solver.data()->setNumberOfVariables(n_var);
    solver.data()->setNumberOfConstraints(n_con);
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

    VectorXd sol = solver.getSolution();
    return sol.head(N);
}

MatrixXd MixedNormSmoother::smoothMultiChannel(const MatrixXd& Y) const {
    if (Y.size() == 0) return MatrixXd();
    MatrixXd X(Y.rows(), Y.cols());
    for (int k = 0; k < Y.cols(); ++k) {
        X.col(k) = smooth1D(Y.col(k));
    }
    return X;
}


