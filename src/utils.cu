#include "filters.h"
#include <iostream>
#include <cstdlib>

void checkCudaError(cudaError_t error, const char* file, int line) {
    if (error != cudaSuccess) {
        std::cerr << "CUDA Error at " << file << ":" << line << " - " 
                  << cudaGetErrorString(error) << std::endl;
        exit(EXIT_FAILURE);
    }
}
