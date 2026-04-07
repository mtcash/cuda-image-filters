NVCC = nvcc
CXX = g++

CUDA_FLAGS = -arch=sm_86
CXX_FLAGS = -std=c++11 -O3

OPENCV_FLAGS = $(shell pkg-config --cflags --libs opencv4)

INCLUDE_DIR = include
SRC_DIR = src

SOURCES = $(SRC_DIR)/boxblur.cu $(SRC_DIR)/gaussian.cu $(SRC_DIR)/sobel.cu $(SRC_DIR)/laplacian_gaussian.cu $(SRC_DIR)/utils.cu $(SRC_DIR)/timing.cpp

all: filter_app benchmark

filter_app: $(SOURCES) $(SRC_DIR)/main.cpp
	$(NVCC) $(CUDA_FLAGS) -I$(INCLUDE_DIR) $(SOURCES) $(SRC_DIR)/main.cpp -o filter_app $(OPENCV_FLAGS)

benchmark: $(SOURCES) $(SRC_DIR)/benchmark.cpp
	$(NVCC) $(CUDA_FLAGS) -I$(INCLUDE_DIR) $(SOURCES) $(SRC_DIR)/benchmark.cpp -o benchmark $(OPENCV_FLAGS)

clean:
	rm -f filter_app benchmark
	rm -f results/*.jpg
	rm -f benchmarks/*.csv

test: filter_app
	./filter_app images/test.jpg boxblur
	./filter_app images/test.jpg gaussian
	./filter_app images/test.jpg sobel
	./filter_app images/test.jpg laplacian_gaussian

benchmark_run: benchmark
	./benchmark images/*.jpg

.PHONY: all clean test benchmark_run
