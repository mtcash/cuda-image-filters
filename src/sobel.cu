#include "filters.h"
#include <cuda_runtime.h>
#include <cmath>

void sobelCPU(const cv::Mat& input, cv::Mat& output) {
    output = cv::Mat(input.rows, input.cols, CV_8UC3);
    
    int sobelX[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
    
    int sobelY[3][3] = {
        {-1, -2, -1},
        {0, 0, 0},
        {1, 2, 1}
    };
    
    for (int y = 1; y < input.rows - 1; y++) {
        for (int x = 1; x < input.cols - 1; x++) {
            for (int c = 0; c < input.channels(); c++) {
                int gx = 0;
                int gy = 0;
                
                for (int ky = -1; ky <= 1; ky++) {
                    for (int kx = -1; kx <= 1; kx++) {
                        int pixel = input.at<cv::Vec3b>(y + ky, x + kx)[c];
                        gx += pixel * sobelX[ky + 1][kx + 1];
                        gy += pixel * sobelY[ky + 1][kx + 1];
                    }
                }
                
                int magnitude = static_cast<int>(sqrt(gx * gx + gy * gy));
                output.at<cv::Vec3b>(y, x)[c] = magnitude > 255 ? 255 : magnitude;
            }
        }
    }
}

__constant__ int d_sobelX[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
__constant__ int d_sobelY[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};

__global__ void sobelKernel(const unsigned char* input, unsigned char* output, 
                            int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height || x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        if (x < width && y < height) {
            for (int c = 0; c < channels; c++) {
                output[(y * width + x) * channels + c] = 0;
            }
        }
        return;
    }
    
    for (int c = 0; c < channels; c++) {
        int gx = 0;
        int gy = 0;
        
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                int pixel = input[((y + ky) * width + (x + kx)) * channels + c];
                int idx = (ky + 1) * 3 + (kx + 1);
                gx += pixel * d_sobelX[idx];
                gy += pixel * d_sobelY[idx];
            }
        }
        
        int magnitude = static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy)));
        output[(y * width + x) * channels + c] = magnitude > 255 ? 255 : magnitude;
    }
}

void sobelGPU(const unsigned char* input, unsigned char* output, 
              int width, int height, int channels) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    sobelKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, channels);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

__global__ void sobelKernelOptimized(const unsigned char* input, unsigned char* output, 
                                     int width, int height, int channels) {
    extern __shared__ unsigned char sharedMem[];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int sharedWidth = blockDim.x + 2;
    
    for (int c = 0; c < channels; c++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int sy = ty + dy + 1;
                int sx = tx + dx + 1;
                int gy = y + dy;
                int gx = x + dx;
                
                if (gy >= 0 && gy < height && gx >= 0 && gx < width) {
                    sharedMem[(sy * sharedWidth + sx) * channels + c] = 
                        input[(gy * width + gx) * channels + c];
                } else {
                    sharedMem[(sy * sharedWidth + sx) * channels + c] = 0;
                }
            }
        }
    }
    
    __syncthreads();
    
    if (x >= width || y >= height || x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        if (x < width && y < height) {
            for (int c = 0; c < channels; c++) {
                output[(y * width + x) * channels + c] = 0;
            }
        }
        return;
    }
    
    for (int c = 0; c < channels; c++) {
        int gx = 0;
        int gy = 0;
        
        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                int sy = ty + ky;
                int sx = tx + kx;
                int pixel = sharedMem[(sy * sharedWidth + sx) * channels + c];
                gx += pixel * d_sobelX[ky * 3 + kx];
                gy += pixel * d_sobelY[ky * 3 + kx];
            }
        }
        
        int magnitude = static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy)));
        output[(y * width + x) * channels + c] = magnitude > 255 ? 255 : magnitude;
    }
}

void sobelGPUOptimized(const unsigned char* input, unsigned char* output, 
                       int width, int height, int channels) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    int sharedWidth = blockSize.x + 2;
    int sharedHeight = blockSize.y + 2;
    size_t sharedMemSize = sharedWidth * sharedHeight * channels * sizeof(unsigned char);
    
    sobelKernelOptimized<<<gridSize, blockSize, sharedMemSize>>>(
        d_input, d_output, width, height, channels);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}
