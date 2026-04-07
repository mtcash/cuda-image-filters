#include "filters.h"
#include <cuda_runtime.h>
#include <cmath>

void gaussianBlurCPU(const cv::Mat& input, cv::Mat& output) {
    output = cv::Mat(input.rows, input.cols, input.type());
    
    float kernel[5][5] = {
        {1, 4, 7, 4, 1},
        {4, 16, 26, 16, 4},
        {7, 26, 41, 26, 7},
        {4, 16, 26, 16, 4},
        {1, 4, 7, 4, 1}
    };
    float kernelSum = 273.0f;
    
    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            for (int c = 0; c < input.channels(); c++) {
                float sum = 0;
                
                for (int ky = -2; ky <= 2; ky++) {
                    for (int kx = -2; kx <= 2; kx++) {
                        int ny = y + ky;
                        int nx = x + kx;
                        
                        if (ny >= 0 && ny < input.rows && nx >= 0 && nx < input.cols) {
                            sum += input.at<cv::Vec3b>(ny, nx)[c] * kernel[ky + 2][kx + 2];
                        }
                    }
                }
                
                output.at<cv::Vec3b>(y, x)[c] = static_cast<unsigned char>(sum / kernelSum);
            }
        }
    }
}

__constant__ float d_gaussianKernel[25] = {
    1, 4, 7, 4, 1,
    4, 16, 26, 16, 4,
    7, 26, 41, 26, 7,
    4, 16, 26, 16, 4,
    1, 4, 7, 4, 1
};

__global__ void gaussianBlurKernel(const unsigned char* input, unsigned char* output, 
                                   int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    float kernelSum = 273.0f;
    
    for (int c = 0; c < channels; c++) {
        float sum = 0;
        
        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {
                int ny = y + ky;
                int nx = x + kx;
                
                if (ny >= 0 && ny < height && nx >= 0 && nx < width) {
                    int kernelIdx = (ky + 2) * 5 + (kx + 2);
                    sum += input[(ny * width + nx) * channels + c] * d_gaussianKernel[kernelIdx];
                }
            }
        }
        
        output[(y * width + x) * channels + c] = static_cast<unsigned char>(sum / kernelSum);
    }
}

void gaussianBlurGPU(const unsigned char* input, unsigned char* output, 
                     int width, int height, int channels) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    gaussianBlurKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, channels);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

__global__ void gaussianBlurKernelOptimized(const unsigned char* input, unsigned char* output, 
                                            int width, int height, int channels) {
    extern __shared__ unsigned char sharedMem[];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int sharedWidth = blockDim.x + 4;
    
    for (int c = 0; c < channels; c++) {
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                int sy = ty + dy + 2;
                int sx = tx + dx + 2;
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
    
    if (x >= width || y >= height) return;
    
    float kernelSum = 273.0f;
    
    for (int c = 0; c < channels; c++) {
        float sum = 0;
        
        for (int ky = 0; ky < 5; ky++) {
            for (int kx = 0; kx < 5; kx++) {
                int sy = ty + ky;
                int sx = tx + kx;
                sum += sharedMem[(sy * sharedWidth + sx) * channels + c] * d_gaussianKernel[ky * 5 + kx];
            }
        }
        
        output[(y * width + x) * channels + c] = static_cast<unsigned char>(sum / kernelSum);
    }
}

void gaussianBlurGPUOptimized(const unsigned char* input, unsigned char* output, 
                              int width, int height, int channels) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    int sharedWidth = blockSize.x + 4;
    int sharedHeight = blockSize.y + 4;
    size_t sharedMemSize = sharedWidth * sharedHeight * channels * sizeof(unsigned char);
    
    gaussianBlurKernelOptimized<<<gridSize, blockSize, sharedMemSize>>>(
        d_input, d_output, width, height, channels);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}
