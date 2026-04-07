#include "filters.h"
#include <cuda_runtime.h>

void boxBlurCPU(const cv::Mat& input, cv::Mat& output, int kernelSize) {
    output = cv::Mat(input.rows, input.cols, input.type());
    int offset = kernelSize / 2;
    
    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            for (int c = 0; c < input.channels(); c++) {
                int sum = 0;
                int count = 0;
                
                for (int ky = -offset; ky <= offset; ky++) {
                    for (int kx = -offset; kx <= offset; kx++) {
                        int ny = y + ky;
                        int nx = x + kx;
                        
                        if (ny >= 0 && ny < input.rows && nx >= 0 && nx < input.cols) {
                            sum += input.at<cv::Vec3b>(ny, nx)[c];
                            count++;
                        }
                    }
                }
                
                output.at<cv::Vec3b>(y, x)[c] = sum / count;
            }
        }
    }
}

__global__ void boxBlurKernel(const unsigned char* input, unsigned char* output, 
                              int width, int height, int channels, int kernelSize) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int offset = kernelSize / 2;
    
    for (int c = 0; c < channels; c++) {
        int sum = 0;
        int count = 0;
        
        for (int ky = -offset; ky <= offset; ky++) {
            for (int kx = -offset; kx <= offset; kx++) {
                int ny = y + ky;
                int nx = x + kx;
                
                if (ny >= 0 && ny < height && nx >= 0 && nx < width) {
                    sum += input[(ny * width + nx) * channels + c];
                    count++;
                }
            }
        }
        
        output[(y * width + x) * channels + c] = sum / count;
    }
}

void boxBlurGPU(const unsigned char* input, unsigned char* output, 
                int width, int height, int channels, int kernelSize) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    boxBlurKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, channels, kernelSize);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

__global__ void boxBlurKernelOptimized(const unsigned char* input, unsigned char* output, 
                                       int width, int height, int channels, int kernelSize) {
    extern __shared__ unsigned char sharedMem[];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int offset = kernelSize / 2;
    
    int sharedWidth = blockDim.x + 2 * offset;
    
    for (int c = 0; c < channels; c++) {
        for (int dy = -offset; dy <= offset; dy++) {
            for (int dx = -offset; dx <= offset; dx++) {
                int sy = ty + dy + offset;
                int sx = tx + dx + offset;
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
    
    for (int c = 0; c < channels; c++) {
        int sum = 0;
        int count = 0;
        
        for (int ky = 0; ky < kernelSize; ky++) {
            for (int kx = 0; kx < kernelSize; kx++) {
                int sy = ty + ky;
                int sx = tx + kx;
                sum += sharedMem[(sy * sharedWidth + sx) * channels + c];
                count++;
            }
        }
        
        output[(y * width + x) * channels + c] = sum / count;
    }
}

void boxBlurGPUOptimized(const unsigned char* input, unsigned char* output, 
                         int width, int height, int channels, int kernelSize) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    int offset = kernelSize / 2;
    int sharedWidth = blockSize.x + 2 * offset;
    int sharedHeight = blockSize.y + 2 * offset;
    size_t sharedMemSize = sharedWidth * sharedHeight * channels * sizeof(unsigned char);
    
    boxBlurKernelOptimized<<<gridSize, blockSize, sharedMemSize>>>(
        d_input, d_output, width, height, channels, kernelSize);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}
