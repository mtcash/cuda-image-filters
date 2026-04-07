#include "filters.h"
#include "timing.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>

FilterResult applyFilter(const cv::Mat& input, const std::string& filterName) {
    FilterResult result;
    cv::Mat cpuOutput, gpuOutput, gpuOptOutput;
    
    CPUTimer cpuTimer;
    GPUTimer gpuTimer;
    GPUTimer gpuOptTimer;
    
    size_t imageSize = input.rows * input.cols * input.channels();
    std::vector<unsigned char> inputData(imageSize);
    std::vector<unsigned char> gpuOutputData(imageSize);
    std::vector<unsigned char> gpuOptOutputData(imageSize);
    
    memcpy(inputData.data(), input.data, imageSize);
    
    if (filterName == "boxblur") {
        cpuTimer.startTimer();
        boxBlurCPU(input, cpuOutput, 5);
        cpuTimer.stopTimer();
        result.cpu_time = cpuTimer.getElapsedTime();
        
        gpuTimer.startTimer();
        boxBlurGPU(inputData.data(), gpuOutputData.data(), input.cols, input.rows, input.channels(), 5);
        gpuTimer.stopTimer();
        result.gpu_time = gpuTimer.getElapsedTime();
        
        gpuOptTimer.startTimer();
        boxBlurGPUOptimized(inputData.data(), gpuOptOutputData.data(), input.cols, input.rows, input.channels(), 5);
        gpuOptTimer.stopTimer();
        result.gpu_optimized_time = gpuOptTimer.getElapsedTime();
        
    } else if (filterName == "gaussian") {
        cpuTimer.startTimer();
        gaussianBlurCPU(input, cpuOutput);
        cpuTimer.stopTimer();
        result.cpu_time = cpuTimer.getElapsedTime();
        
        gpuTimer.startTimer();
        gaussianBlurGPU(inputData.data(), gpuOutputData.data(), input.cols, input.rows, input.channels());
        gpuTimer.stopTimer();
        result.gpu_time = gpuTimer.getElapsedTime();
        
        gpuOptTimer.startTimer();
        gaussianBlurGPUOptimized(inputData.data(), gpuOptOutputData.data(), input.cols, input.rows, input.channels());
        gpuOptTimer.stopTimer();
        result.gpu_optimized_time = gpuOptTimer.getElapsedTime();
        
    } else if (filterName == "sobel") {
        cpuTimer.startTimer();
        sobelCPU(input, cpuOutput);
        cpuTimer.stopTimer();
        result.cpu_time = cpuTimer.getElapsedTime();
        
        gpuTimer.startTimer();
        sobelGPU(inputData.data(), gpuOutputData.data(), input.cols, input.rows, input.channels());
        gpuTimer.stopTimer();
        result.gpu_time = gpuTimer.getElapsedTime();
        
        gpuOptTimer.startTimer();
        sobelGPUOptimized(inputData.data(), gpuOptOutputData.data(), input.cols, input.rows, input.channels());
        gpuOptTimer.stopTimer();
        result.gpu_optimized_time = gpuOptTimer.getElapsedTime();
        
    } else if (filterName == "laplacian_gaussian") {
        cpuTimer.startTimer();
        laplacianOfGaussianCPU(input, cpuOutput);
        cpuTimer.stopTimer();
        result.cpu_time = cpuTimer.getElapsedTime();
        
        gpuTimer.startTimer();
        laplacianOfGaussianGPU(inputData.data(), gpuOutputData.data(), input.cols, input.rows, input.channels());
        gpuTimer.stopTimer();
        result.gpu_time = gpuTimer.getElapsedTime();
        
        gpuOptTimer.startTimer();
        laplacianOfGaussianGPUOptimized(inputData.data(), gpuOptOutputData.data(), input.cols, input.rows, input.channels());
        gpuOptTimer.stopTimer();
        result.gpu_optimized_time = gpuOptTimer.getElapsedTime();
    }
    
    result.image = cpuOutput;
    return result;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input_image> <filter_name>" << std::endl;
        std::cerr << "Filters: boxblur, gaussian, sobel, laplacian_gaussian" << std::endl;
        return 1;
    }
    
    std::string inputPath = argv[1];
    std::string filterName = argv[2];
    
    cv::Mat input = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (input.empty()) {
        std::cerr << "Error: Could not load image " << inputPath << std::endl;
        return 1;
    }
    
    std::cout << "Processing image: " << inputPath << std::endl;
    std::cout << "Image size: " << input.cols << "x" << input.rows << std::endl;
    std::cout << "Filter: " << filterName << std::endl;
    std::cout << std::endl;
    
    FilterResult result = applyFilter(input, filterName);
    
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Performance Results:" << std::endl;
    std::cout << "-------------------" << std::endl;
    std::cout << "CPU Time:              " << result.cpu_time << " ms" << std::endl;
    std::cout << "GPU Time:              " << result.gpu_time << " ms" << std::endl;
    std::cout << "GPU Optimized Time:    " << result.gpu_optimized_time << " ms" << std::endl;
    std::cout << std::endl;
    std::cout << "Speedup (GPU vs CPU):           " << result.cpu_time / result.gpu_time << "x" << std::endl;
    std::cout << "Speedup (GPU Opt vs CPU):       " << result.cpu_time / result.gpu_optimized_time << "x" << std::endl;
    std::cout << "Speedup (GPU Opt vs GPU):       " << result.gpu_time / result.gpu_optimized_time << "x" << std::endl;
    
    std::string outputPath = "results/" + filterName + "_output.jpg";
    cv::imwrite(outputPath, result.image);
    std::cout << std::endl << "Output saved to: " << outputPath << std::endl;
    
    return 0;
}
