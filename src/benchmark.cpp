#include "filters.h"
#include "timing.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <string>

struct BenchmarkResult {
    std::string filter;
    std::string imageSize;
    double cpuTime;
    double gpuTime;
    double gpuOptTime;
    double speedupGPU;
    double speedupGPUOpt;
};

void runBenchmark(const std::string& imagePath, std::vector<BenchmarkResult>& results) {
    cv::Mat input = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (input.empty()) {
        std::cerr << "Error loading: " << imagePath << std::endl;
        return;
    }
    
    std::string imageSize = std::to_string(input.cols) + "x" + std::to_string(input.rows);
    std::vector<std::string> filters = {"boxblur", "gaussian", "sobel", "laplacian_gaussian"};
    
    for (const auto& filter : filters) {
        std::cout << "Testing " << filter << " on " << imageSize << "..." << std::endl;
        
        FilterResult result = applyFilter(input, filter);
        
        BenchmarkResult br;
        br.filter = filter;
        br.imageSize = imageSize;
        br.cpuTime = result.cpu_time;
        br.gpuTime = result.gpu_time;
        br.gpuOptTime = result.gpu_optimized_time;
        br.speedupGPU = result.cpu_time / result.gpu_time;
        br.speedupGPUOpt = result.cpu_time / result.gpu_optimized_time;
        
        results.push_back(br);
        
        std::string outputPath = "results/" + filter + "_" + imageSize + ".jpg";
        cv::imwrite(outputPath, result.image);
    }
}

void generateReport(const std::vector<BenchmarkResult>& results) {
    std::ofstream csv("benchmarks/results.csv");
    csv << "Filter,Image Size,CPU Time (ms),GPU Time (ms),GPU Opt Time (ms),Speedup GPU,Speedup GPU Opt\n";
    
    for (const auto& r : results) {
        csv << r.filter << "," << r.imageSize << "," 
            << r.cpuTime << "," << r.gpuTime << "," << r.gpuOptTime << ","
            << r.speedupGPU << "," << r.speedupGPUOpt << "\n";
    }
    csv.close();
    
    std::cout << "\n========================================\n";
    std::cout << "         BENCHMARK RESULTS\n";
    std::cout << "========================================\n\n";
    
    std::cout << std::left << std::setw(20) << "Filter" 
              << std::setw(15) << "Image Size"
              << std::setw(12) << "CPU (ms)"
              << std::setw(12) << "GPU (ms)"
              << std::setw(15) << "GPU Opt (ms)"
              << std::setw(12) << "Speedup GPU"
              << std::setw(15) << "Speedup Opt\n";
    std::cout << std::string(100, '-') << "\n";
    
    for (const auto& r : results) {
        std::cout << std::fixed << std::setprecision(2);
        std::cout << std::left << std::setw(20) << r.filter
                  << std::setw(15) << r.imageSize
                  << std::setw(12) << r.cpuTime
                  << std::setw(12) << r.gpuTime
                  << std::setw(15) << r.gpuOptTime
                  << std::setw(12) << r.speedupGPU
                  << std::setw(15) << r.speedupGPUOpt << "\n";
    }
    
    std::cout << "\nResults saved to benchmarks/results.csv\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image1> [image2] [image3] ...\n";
        return 1;
    }
    
    std::vector<BenchmarkResult> results;
    
    for (int i = 1; i < argc; i++) {
        std::cout << "\n=== Processing: " << argv[i] << " ===\n";
        runBenchmark(argv[i], results);
    }
    
    generateReport(results);
    
    return 0;
}
