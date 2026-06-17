#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <iostream>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <vector>

#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) {
            system("pause");
            exit(code);
        }
    }
}

const int BLOCK_SIZE = 16;
const unsigned int FULL_MASK = 0xffffffff;

__global__ void matrixMulNaive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

__global__ void matrixMulShared(const float* A, const float* B, float* C, int n) {
    __shared__ float s_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_B[BLOCK_SIZE][BLOCK_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * BLOCK_SIZE + ty;
    int col = blockIdx.x * BLOCK_SIZE + tx;

    float sum = 0.0f;

    for (int t = 0; t < (n + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
        if (row < n && (t * BLOCK_SIZE + tx) < n) {
            s_A[ty][tx] = A[row * n + t * BLOCK_SIZE + tx];
        }
        else {
            s_A[ty][tx] = 0.0f;
        }

        if (col < n && (t * BLOCK_SIZE + ty) < n) {
            s_B[ty][tx] = B[(t * BLOCK_SIZE + ty) * n + col];
        }
        else {
            s_B[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += s_A[ty][k] * s_B[k][tx];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

__global__ void matrixMulWarp(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) return;

    float sum = 0.0f;

    for (int k_outer = 0; k_outer < n; k_outer += 32) {
        int laneId = threadIdx.x % 32;
        float a_val = 0.0f;

        if ((k_outer + laneId) < n) {
            a_val = A[row * n + k_outer + laneId];
        }

        for (int k_inner = 0; k_inner < 32; ++k_inner) {
            float broadcast_a = __shfl_sync(FULL_MASK, a_val, k_inner);

            if ((k_outer + k_inner) < n) {
                float b_val = B[(k_outer + k_inner) * n + col];
                sum += broadcast_a * b_val;
            }
        }
    }

    C[row * n + col] = sum;
}

void matrixMulCPU(const float* A, const float* B, float* C, int n) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += A[row * n + k] * B[k * n + col];
            }
            C[row * n + col] = sum;
        }
    }
}

struct BenchmarkResult {
    int size;
    double cpuTime;
    float naiveTime;
    float sharedTime;
    float warpTime;
    bool valid;
};

BenchmarkResult runBenchmark(int N) {
    size_t size = N * N * sizeof(float);

    float* h_A = (float*)malloc(size);
    float* h_B = (float*)malloc(size);
    float* h_C_naive = (float*)malloc(size);
    float* h_C_shared = (float*)malloc(size);
    float* h_C_warp = (float*)malloc(size);
    float* h_C_cpu = (float*)malloc(size);

    for (int i = 0; i < N * N; ++i) {
        h_A[i] = (float)rand() / RAND_MAX;
        h_B[i] = (float)rand() / RAND_MAX;
    }

    float* d_A, * d_B, * d_C_naive, * d_C_shared, * d_C_warp;
    cudaCheckError(cudaMalloc((void**)&d_A, size));
    cudaCheckError(cudaMalloc((void**)&d_B, size));
    cudaCheckError(cudaMalloc((void**)&d_C_naive, size));
    cudaCheckError(cudaMalloc((void**)&d_C_shared, size));
    cudaCheckError(cudaMalloc((void**)&d_C_warp, size));

    cudaCheckError(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    dim3 threadsPerBlockWarp(32, 8);
    dim3 numBlocksWarp((N + 31) / 32, (N + 7) / 8);

    cudaEvent_t start, stop;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));

    cudaCheckError(cudaEventRecord(start));
    matrixMulNaive << <numBlocks, threadsPerBlock >> > (d_A, d_B, d_C_naive, N);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    float millisecondsNaive = 0;
    cudaCheckError(cudaEventElapsedTime(&millisecondsNaive, start, stop));
    cudaCheckError(cudaMemcpy(h_C_naive, d_C_naive, size, cudaMemcpyDeviceToHost));

    cudaCheckError(cudaEventRecord(start));
    matrixMulShared << <numBlocks, threadsPerBlock >> > (d_A, d_B, d_C_shared, N);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    float millisecondsShared = 0;
    cudaCheckError(cudaEventElapsedTime(&millisecondsShared, start, stop));
    cudaCheckError(cudaMemcpy(h_C_shared, d_C_shared, size, cudaMemcpyDeviceToHost));

    cudaCheckError(cudaEventRecord(start));
    matrixMulWarp << <numBlocksWarp, threadsPerBlockWarp >> > (d_A, d_B, d_C_warp, N);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    float millisecondsWarp = 0;
    cudaCheckError(cudaEventElapsedTime(&millisecondsWarp, start, stop));
    cudaCheckError(cudaMemcpy(h_C_warp, d_C_warp, size, cudaMemcpyDeviceToHost));

    clock_t cpu_start = clock();
    matrixMulCPU(h_A, h_B, h_C_cpu, N);
    clock_t cpu_stop = clock();
    double cpu_duration = double(cpu_stop - cpu_start) / CLOCKS_PER_SEC * 1000.0;

    bool correct = true;
    for (int i = 0; i < N * N; ++i) {
        if (std::abs(h_C_naive[i] - h_C_cpu[i]) > 1e-2f ||
            std::abs(h_C_shared[i] - h_C_cpu[i]) > 1e-2f ||
            std::abs(h_C_warp[i] - h_C_cpu[i]) > 1e-2f) {
            correct = false;
            break;
        }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C_naive);
    cudaFree(d_C_shared);
    cudaFree(d_C_warp);
    free(h_A);
    free(h_B);
    free(h_C_naive);
    free(h_C_shared);
    free(h_C_warp);
    free(h_C_cpu);

    return { N, cpu_duration, millisecondsNaive, millisecondsShared, millisecondsWarp, correct };
}

int main() {
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);

    if (deviceCount == 0) {
        std::cerr << "Device error: No CUDA devices found." << std::endl;
        system("pause");
        return -1;
    }
    else {
        cudaCheckError(cudaSetDevice(0));
    }

    srand(time(NULL));

    std::vector<int> sizes = { 512, 1024, 2048 };
    std::vector<BenchmarkResult> results;

    std::cout << "Starting benchmarks, please wait..." << std::endl << std::endl;

    for (int size : sizes) {
        BenchmarkResult res = runBenchmark(size);
        results.push_back(res);
    }

    std::cout << "==========================================================================" << std::endl;
    std::cout << "                          FINAL PERFORMANCE REPORT                        " << std::endl;
    std::cout << "==========================================================================" << std::endl;
    std::cout << std::left << std::setw(8) << "Size"
        << std::setw(15) << "CPU (ms)"
        << std::setw(16) << "GPU Naive(ms)"
        << std::setw(16) << "GPU Shared(ms)"
        << std::setw(16) << "GPU Warp(ms)"
        << std::setw(10) << "Valid" << std::endl;
    std::cout << "--------------------------------------------------------------------------" << std::endl;

    std::cout << std::fixed << std::setprecision(4);
    for (const auto& res : results) {
        std::cout << std::left << std::setw(8) << res.size
            << std::setw(15) << res.cpuTime
            << std::setw(16) << res.naiveTime
            << std::setw(16) << res.sharedTime
            << std::setw(16) << res.warpTime
            << std::setw(10) << (res.valid ? "PASSED" : "FAILED") << std::endl;
    }
    std::cout << "--------------------------------------------------------------------------" << std::endl;

    std::cout << "SPEEDUP COMPARISON:" << std::endl;
    for (const auto& res : results) {
        if (res.valid) {
            std::cout << "Matrix " << res.size << "x" << res.size << ":" << std::endl;
            std::cout << "  -> Warp Intrinsics vs Naive:  " << (res.naiveTime / res.warpTime) << "x faster" << std::endl;
            std::cout << "  -> Warp Intrinsics vs Shared: " << (res.sharedTime / res.warpTime) << "x faster (or ratio)" << std::endl;
            std::cout << "  -> Warp Intrinsics vs CPU:    " << (res.cpuTime / res.warpTime) << "x faster" << std::endl;
        }
    }
    std::cout << "==========================================================================" << std::endl;

    return 0;
}