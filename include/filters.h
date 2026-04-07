#ifndef FILTERS_H
#define FILTERS_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

struct FilterResult {
    cv::Mat image;
    double cpu_time;
    double gpu_time;
    double gpu_optimized_time;
};

void boxBlurCPU(const cv::Mat& input, cv::Mat& output, int kernelSize);
void gaussianBlurCPU(const cv::Mat& input, cv::Mat& output);
void sobelCPU(const cv::Mat& input, cv::Mat& output);
void laplacianOfGaussianCPU(const cv::Mat& input, cv::Mat& output);

void boxBlurGPU(const unsigned char* input, unsigned char* output, int width, int height, int channels, int kernelSize);
void gaussianBlurGPU(const unsigned char* input, unsigned char* output, int width, int height, int channels);
void sobelGPU(const unsigned char* input, unsigned char* output, int width, int height, int channels);
void laplacianOfGaussianGPU(const unsigned char* input, unsigned char* output, int width, int height, int channels);

void boxBlurGPUOptimized(const unsigned char* input, unsigned char* output, int width, int height, int channels, int kernelSize);
void gaussianBlurGPUOptimized(const unsigned char* input, unsigned char* output, int width, int height, int channels);
void sobelGPUOptimized(const unsigned char* input, unsigned char* output, int width, int height, int channels);
void laplacianOfGaussianGPUOptimized(const unsigned char* input, unsigned char* output, int width, int height, int channels);

FilterResult applyFilter(const cv::Mat& input, const std::string& filterName);
void checkCudaError(cudaError_t error, const char* file, int line);

#define CUDA_CHECK(err) checkCudaError(err, __FILE__, __LINE__)

#endif
