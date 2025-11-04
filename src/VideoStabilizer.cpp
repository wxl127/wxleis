#include "VideoStabilizer.hpp"
#include "HomographyQP.hpp"

#include <opencv2/opencv.hpp>
#include <vector>

using Eigen::MatrixXd; using Eigen::VectorXd;

static MatrixXd estimateHomographies(cv::VideoCapture& cap)
{
    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    cv::Mat prev;
    if (!cap.read(prev)) return MatrixXd();
    cv::cvtColor(prev, prev, cv::COLOR_BGR2GRAY);
    const int total = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
    std::vector<Eigen::Matrix3d> Hs; Hs.reserve(total);
    Hs.push_back(Eigen::Matrix3d::Identity());
    int processed = 1;
    while (processed < total) {
        std::vector<cv::Point2f> src;
        cv::goodFeaturesToTrack(prev, src, 200, 0.01, 10, cv::Mat(), 3);
        cv::Mat frame; if (!cap.read(frame) || frame.empty()) break;
        cv::Mat gray; cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> dst; std::vector<unsigned char> status; std::vector<float> err;
        if (!src.empty()) {
            cv::calcOpticalFlowPyrLK(prev, gray, src, dst, status, err);
            std::vector<cv::Point2f> src_f, dst_f;
            for (size_t i=0;i<src.size();++i) if (status[i]) { src_f.push_back(src[i]); dst_f.push_back(dst[i]); }
            if (src_f.size() >= 4) {
                cv::Mat H = cv::findHomography(dst_f, src_f, cv::RANSAC, 1.0);
                if (!H.empty()) {
                    Eigen::Matrix3d He;
                    for (int r=0;r<3;++r) for (int c=0;c<3;++c) He(r,c) = H.at<double>(r,c);
                    Hs.push_back(He);
                    prev = gray; processed++;
                    continue;
                }
            }
        }
        break;
    }
    int T = (int)Hs.size();
    MatrixXd F(T,9);
    for (int t=0;t<T;++t) F.row(t) = Eigen::Map<Eigen::RowVectorXd>(Hs[t].data(), 9);
    return F;
}

static bool writeStabilized(cv::VideoCapture& cap, const MatrixXd& B, const std::string& outPath)
{
    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    int w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    cv::VideoWriter writer(outPath, cv::VideoWriter::fourcc('X','V','I','D'), fps, cv::Size(w,h));
    if (!writer.isOpened()) return false;
    for (int t=0; t<B.rows(); ++t) {
        cv::Mat frame; if (!cap.read(frame) || frame.empty()) break;
        Eigen::Matrix3d Be; for(int r=0;r<3;++r) for(int c=0;c<3;++c) Be(r,c)=B(t,r*3+c);
        Eigen::Matrix3d Tinv = Be.inverse();
        cv::Mat H(3,3,CV_64F); for(int r=0;r<3;++r) for(int c=0;c<3;++c) H.at<double>(r,c)=Tinv(r,c);
        cv::Mat warped; cv::warpPerspective(frame, warped, H, frame.size(), cv::INTER_CUBIC);
        writer.write(warped);
    }
    writer.release();
    return true;
}

bool VideoStabilizer::stabilize(const std::string& inPath, const std::string& outPath, const StabilizerOptions& opt)
{
    cv::VideoCapture cap(inPath);
    if (!cap.isOpened()) return false;
    int w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

    MatrixXd F = estimateHomographies(cap);
    if (F.rows() == 0) return false;

    HomographyQPWeights wts{opt.w0,opt.w1,opt.w2,opt.w3};
    HomographyQPCrop cr{opt.cropRatio};
    HomographyQP qp(F, F.rows(), w, h, wts, cr);
    MatrixXd B = qp.solve();
    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
    return writeStabilized(cap, B, outPath);
}


