#include "MixedNormSmoother.hpp"
#include "VideoStabilizer.hpp"

#include <Eigen/Core>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Args {
    std::string input;
    std::string output;
    double lambda1 = 0.0;
    double lambda2 = 0.0;
    int order = 2; // 1: 仅一阶; 2: 仅二阶; 其他: 两者都用（只要对应 lambda>0）
    bool verbose = false;
};

static void printUsage() {
    std::cout << "Usage: mixed_norm_smoother_cli --input in.csv --output out.csv [--lambda1 2.0] [--lambda2 5.0] [--order 2] [--verbose]\n";
    std::cout << "   or: video_stabilize_cli --in video.avi --out out.avi [--crop 0.9] [--w0 1] [--w1 1] [--w2 10000] [--w3 100]\n";
}

static bool parseArgs(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        auto need = [&](int more){ return (i + more) < argc; };
        if (key == "--input" && need(1)) a.input = argv[++i];
        else if (key == "--output" && need(1)) a.output = argv[++i];
        else if (key == "--lambda1" && need(1)) a.lambda1 = std::stod(argv[++i]);
        else if (key == "--lambda2" && need(1)) a.lambda2 = std::stod(argv[++i]);
        else if (key == "--order" && need(1)) a.order = std::stoi(argv[++i]);
        else if (key == "--verbose") a.verbose = true;
        else if (key == "-h" || key == "--help") { printUsage(); return false; }
        else { std::cerr << "Unknown arg: " << key << "\n"; printUsage(); return false; }
    }
    if (a.input.empty() || a.output.empty()) { printUsage(); return false; }
    return true;
}

static bool readCsv(const std::string& path, Eigen::MatrixXd& M) {
    std::ifstream fin(path);
    if (!fin.is_open()) return false;
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> vals;
        while (std::getline(ss, cell, ',')) {
            if (!cell.empty()) vals.push_back(std::stod(cell));
        }
        if (!vals.empty()) rows.push_back(std::move(vals));
    }
    if (rows.empty()) return false;
    size_t cols = 0;
    for (auto& r : rows) cols = std::max(cols, r.size());
    M.resize(static_cast<int>(rows.size()), static_cast<int>(cols));
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        for (int j = 0; j < static_cast<int>(cols); ++j) {
            double v = (j < static_cast<int>(rows[i].size())) ? rows[i][j] : 0.0;
            M(i, j) = v;
        }
    }
    return true;
}

static bool writeCsv(const std::string& path, const Eigen::MatrixXd& M) {
    std::ofstream fout(path);
    if (!fout.is_open()) return false;
    for (int i = 0; i < M.rows(); ++i) {
        for (int j = 0; j < M.cols(); ++j) {
            fout << M(i, j);
            if (j + 1 < M.cols()) fout << ",";
        }
        fout << "\n";
    }
    return true;
}

int main(int argc, char** argv) {
    // 两种模式：
    // 1) 若检测到视频扩展名，则走视频稳像
    // 2) 否则默认 CSV 平滑器
    if (argc >= 3 && std::string(argv[1]) == "video_stabilize_cli") {
        std::string inVideo, outVideo; StabilizerOptions so;
        for (int i=2;i<argc;++i){
            std::string k = argv[i];
            auto need=[&](int m){return i+m<argc;};
            if (k=="--in"&&need(1)) inVideo=argv[++i];
            else if (k=="--out"&&need(1)) outVideo=argv[++i];
            else if (k=="--crop"&&need(1)) so.cropRatio=std::stod(argv[++i]);
            else if (k=="--w0"&&need(1)) so.w0=std::stod(argv[++i]);
            else if (k=="--w1"&&need(1)) so.w1=std::stod(argv[++i]);
            else if (k=="--w2"&&need(1)) so.w2=std::stod(argv[++i]);
            else if (k=="--w3"&&need(1)) so.w3=std::stod(argv[++i]);
        }
        if (inVideo.empty()||outVideo.empty()) { printUsage(); return 1; }
        bool ok = VideoStabilizer::stabilize(inVideo, outVideo, so);
        return ok?0:1;
    } else {
        Args args;
        if (!parseArgs(argc, argv, args)) return 1;
        Eigen::MatrixXd Y;
        if (!readCsv(args.input, Y)) { std::cerr << "Failed to read input CSV: " << args.input << "\n"; return 2; }
        MixedNormSmoother::Options opt; opt.lambda1=args.lambda1; opt.lambda2=args.lambda2; opt.verbose=args.verbose;
        if (args.order == 1) { opt.useFirstOrder = true; opt.useSecondOrder = false; }
        else if (args.order == 2) { opt.useFirstOrder = false; opt.useSecondOrder = true; }
        else { opt.useFirstOrder = true; opt.useSecondOrder = true; }
        MixedNormSmoother smoother(opt);
        Eigen::MatrixXd X = smoother.smoothMultiChannel(Y);
        if (!writeCsv(args.output, X)) { std::cerr << "Failed to write output CSV: " << args.output << "\n"; return 3; }
        if (args.verbose) { std::cout << "Smoothed " << X.rows() << "x" << X.cols() << " to " << args.output << "\n"; }
        return 0;
    }
}


