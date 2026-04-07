#include "timing.h"

void CPUTimer::startTimer() {
    start = std::chrono::high_resolution_clock::now();
}

void CPUTimer::stopTimer() {
    end = std::chrono::high_resolution_clock::now();
}

double CPUTimer::getElapsedTime() {
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    return duration.count() / 1000.0;
}

GPUTimer::GPUTimer() {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
}

GPUTimer::~GPUTimer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void GPUTimer::startTimer() {
    cudaEventRecord(start, 0);
}

void GPUTimer::stopTimer() {
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
}

double GPUTimer::getElapsedTime() {
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    return milliseconds;
}
