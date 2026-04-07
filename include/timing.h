#ifndef TIMING_H
#define TIMING_H

#include <chrono>
#include <cuda_runtime.h>

class CPUTimer {
private:
    std::chrono::high_resolution_clock::time_point start;
    std::chrono::high_resolution_clock::time_point end;
    
public:
    void startTimer();
    void stopTimer();
    double getElapsedTime();
};

class GPUTimer {
private:
    cudaEvent_t start;
    cudaEvent_t stop;
    
public:
    GPUTimer();
    ~GPUTimer();
    void startTimer();
    void stopTimer();
    double getElapsedTime();
};

#endif
