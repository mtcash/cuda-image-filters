#include "filters.h"
#include <cuda_runtime.h>

void laplacianOfGaussianCPU(const cv::Mat& input, cv::Mat& output) {
    output = cv::Mat(input.rows, input.cols, CV_8UC3);
    
    int logKernel[5][5] = {
        {0, 0, -1, 0, 0},
        {0, -1, -2, -1, 0},
        {-1, -2, 16, -2, -1},
        {0, -1, -2, -1, 0},
        {0, 0, -1, 0, 0}
    };
    
    for (int y = 2; y < input.rows - 2; y++) {
        for (int x = 2; x < input.cols - 2; x++) {
            for (int c = 0; c < input.channels(); c++) {
                int sum = 0;
                
                for (int ky = -2; ky <= 2; ky++) {
                    for (int kx = -2; kx <= 2; kx++) {
                        int pixel = input.at<cv::Vec3b>(y + ky, x + kx)[c];
                        sum += pixel * logKernel[ky + 2][kx + 2];
                    }
                }
                
                int result = sum < 0 ? 0 : (sum > 255 ? 255 : sum);
                output.at<cv::Vec3b>(y, x)[c] = result;
            }
        }
    }
}

__constant__ int d_logKernel[25] = {
    0, 0, -1, 0, 0,
    0, -1, -2, -1, 0,
    -1, -2, 16, -2, -1,
    0, -1, -2, -1, 0,
    0, 0, -1, 0, 0
};

__global__ void laplacianOfGaussianKernel(const unsigned char* input, unsigned char* output, 
                                          int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height || x < 2 || y < 2 || x >= width - 2 || y >= height - 2) {
        if (x < width && y < height) {
            for (int c = 0; c < channels; c++) {
                output[(y * width + x) * channels + c] = 0;
            }
        }
        return;
    }
    
    for (int c = 0; c < channels; c++) {
        int sum = 0;
        
        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {
                int pixel = input[((y + ky) * width + (x + kx)) * channels + c];
                int idx = (ky + 2) * 5 + (kx + 2);
                sum += pixel * d_logKernel[idx];
            }
        }
        
        int result = sum < 0 ? 0 : (sum > 255 ? 255 : sum);
        output[(y * width + x) * channels + c] = result;
    }
}

void laplacianOfGaussianGPU(const unsigned char* input, unsigned char* output, 
                            int width, int height, int channels) {
    unsigned char *d_input, *d_output;
    size_t imageSize = width * height * channels * sizeof(unsigned char);
    
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    laplacianOfGaussianKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, channels);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

__global__ void laplacianOfGaussianKernelOptimized(const unsigned char* input, unsigned char* output, 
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
    
    if (x >= width || y >= height || x < 2 || y < 2 || x >= width - 2 || y >= height - 2) {
        if (x < width && y < height) {
            for (int c = 0; c < channels; c++) {
                output[(y * width + x) * channels + c] = 0;
            }
        }
        return;
    }
    
    for (int c = 0; c < channels; c++) {
        int sum = 0;
        
        for (int ky = 0; ky < 5; ky++) {
            for (int kx = 0; kx < 5; kx++) {
                int sy = ty + ky;
                int sx = tx + kx;
                int pixel = sharedMem[(sy * sharedWidth + sx) * channels + c];
                sum += pixel * d_logKernel[ky * 5 + kx];
            }
        }
        
        int result = sum < 0 ? 0 : (sum > 255 ? 255 : sum);
        output[(y * width + x) * channels + c] = result;
    }
}

void laplacianOfGaussianGPUOptimized(const unsigned char* input, unsigned char* output, 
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
    
    laplacianOfGaussianKernelOptimized<<<gridSize, blockSize, sharedMemSize>>>(
        d_input, d_output, width, height, channels);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}
