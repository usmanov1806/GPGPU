#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <iostream>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <vector>
#include <cfloat>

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

__global__ void flashAttentionNaive(const float* Q, const float* K, const float* V, float* O, int seq_len, int d) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < seq_len && col < d) {
        float max_val = -FLT_MAX;
        float row_scores[2048];

        for (int k = 0; k < seq_len; ++k) {
            float score = 0.0f;
            for (int i = 0; i < d; ++i) {
                score += Q[row * d + i] * K[k * d + i];
            }
            score /= sqrtf((float)d);
            row_scores[k] = score;
            if (score > max_val) max_val = score;
        }

        float sum_exp = 0.0f;
        for (int k = 0; k < seq_len; ++k) {
            row_scores[k] = expf(row_scores[k] - max_val);
            sum_exp += row_scores[k];
        }

        float res = 0.0f;
        for (int k = 0; k < seq_len; ++k) {
            res += (row_scores[k] / sum_exp) * V[k * d + col];
        }

        O[row * d + col] = res;
    }
}

__global__ void flashAttentionOptimized(const float* Q, const float* K, const float* V, float* O, int seq_len, int d) {
    __shared__ float s_Q[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_K[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float s_V[BLOCK_SIZE][BLOCK_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * BLOCK_SIZE + ty;
    int col = blockIdx.x * BLOCK_SIZE + tx;

    float O_val = 0.0f;
    float row_m = -FLT_MAX;
    float row_l = 0.0f;

    for (int Bc = 0; Bc < (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE; ++Bc) {
        if (row < seq_len && (Bc * BLOCK_SIZE + tx) < d) {
            s_Q[ty][tx] = Q[row * d + Bc * BLOCK_SIZE + tx];
        }
        else {
            s_Q[ty][tx] = 0.0f;
        }

        if (col < d && (Bc * BLOCK_SIZE + ty) < seq_len) {
            s_K[ty][tx] = K[(Bc * BLOCK_SIZE + ty) * d + col];
            s_V[ty][tx] = V[(Bc * BLOCK_SIZE + ty) * d + col];
        }
        else {
            s_K[ty][tx] = 0.0f;
            s_V[ty][tx] = 0.0f;
        }

        __syncthreads();

        if (row < seq_len && col < d) {
            float S_ij = 0.0f;
            for (int k = 0; k < BLOCK_SIZE; ++k) {
                S_ij += s_Q[ty][k] * s_K[k][tx];
            }
            S_ij /= sqrtf((float)d);

            float old_m = row_m;
            if (S_ij > row_m) row_m = S_ij;

            float exp_S = expf(S_ij - row_m);
            float exp_old = expf(old_m - row_m);

            row_l = row_l * exp_old + exp_S;
            O_val = O_val * exp_old + exp_S * s_V[ty][tx];
        }

        __syncthreads();
    }

    if (row < seq_len && col < d) {
        O[row * d + col] = O_val / row_l;
    }
}

void flashAttentionCPU(const float* Q, const float* K, const float* V, float* O, int seq_len, int d) {
    for (int i = 0; i < seq_len; ++i) {
        std::vector<float> S(seq_len, 0.0f);
        float max_val = -FLT_MAX;

        for (int j = 0; j < seq_len; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < d; ++k) {
                sum += Q[i * d + k] * K[j * d + k];
            }
            S[j] = sum / sqrtf((float)d);
            if (S[j] > max_val) max_val = S[j];
        }

        float sum_exp = 0.0f;
        for (int j = 0; j < seq_len; ++j) {
            S[j] = expf(S[j] - max_val);
            sum_exp += S[j];
        }

        for (int j = 0; j < d; ++j) {
            float res = 0.0f;
            for (int k = 0; k < seq_len; ++k) {
                res += (S[k] / sum_exp) * V[k * d + j];
            }
            O[i * d + j] = res;
        }
    }
}

struct BenchmarkResult {
    int size;
    double cpuTime;
    float naiveTime;
    float optTime;
    bool valid;
};

BenchmarkResult runBenchmark(int seq_len, int d) {
    size_t size_O = seq_len * d * sizeof(float);

    float* h_Q = (float*)malloc(size_O);
    float* h_K = (float*)malloc(size_O);
    float* h_V = (float*)malloc(size_O);
    float* h_O_naive = (float*)malloc(size_O);
    float* h_O_opt = (float*)malloc(size_O);
    float* h_O_cpu = (float*)malloc(size_O);

    for (int i = 0; i < seq_len * d; ++i) {
        h_Q[i] = (float)rand() / RAND_MAX;
        h_K[i] = (float)rand() / RAND_MAX;
        h_V[i] = (float)rand() / RAND_MAX;
    }

    float* d_Q, * d_K, * d_V, * d_O_naive, * d_O_opt;
    cudaCheckError(cudaMalloc((void**)&d_Q, size_O));
    cudaCheckError(cudaMalloc((void**)&d_K, size_O));
    cudaCheckError(cudaMalloc((void**)&d_V, size_O));
    cudaCheckError(cudaMalloc((void**)&d_O_naive, size_O));
    cudaCheckError(cudaMalloc((void**)&d_O_opt, size_O));

    cudaCheckError(cudaMemcpy(d_Q, h_Q, size_O, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_K, h_K, size_O, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_V, h_V, size_O, cudaMemcpyHostToDevice));

    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((d + BLOCK_SIZE - 1) / BLOCK_SIZE, (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE);

    cudaEvent_t start, stop;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));

    cudaCheckError(cudaEventRecord(start));
    flashAttentionNaive << <numBlocks, threadsPerBlock >> > (d_Q, d_K, d_V, d_O_naive, seq_len, d);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    float millisecondsNaive = 0;
    cudaCheckError(cudaEventElapsedTime(&millisecondsNaive, start, stop));
    cudaCheckError(cudaMemcpy(h_O_naive, d_O_naive, size_O, cudaMemcpyDeviceToHost));

    cudaCheckError(cudaEventRecord(start));
    flashAttentionOptimized << <numBlocks, threadsPerBlock >> > (d_Q, d_K, d_V, d_O_opt, seq_len, d);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    float millisecondsOpt = 0;
    cudaCheckError(cudaEventElapsedTime(&millisecondsOpt, start, stop));
    cudaCheckError(cudaMemcpy(h_O_opt, d_O_opt, size_O, cudaMemcpyDeviceToHost));

    clock_t cpu_start = clock();
    flashAttentionCPU(h_Q, h_K, h_V, h_O_cpu, seq_len, d);
    clock_t cpu_stop = clock();
    double cpu_duration = double(cpu_stop - cpu_start) / CLOCKS_PER_SEC * 1000.0;

    bool correct = true;
    for (int i = 0; i < seq_len * d; ++i) {
        if (std::abs(h_O_opt[i] - h_O_cpu[i]) > 1e-1f || std::abs(h_O_naive[i] - h_O_cpu[i]) > 1e-1f) {
            correct = false;
            break;
        }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O_naive);
    cudaFree(d_O_opt);
    free(h_Q);
    free(h_K);
    free(h_V);
    free(h_O_naive);
    free(h_O_opt);
    free(h_O_cpu);

    return { seq_len, cpu_duration, millisecondsNaive, millisecondsOpt, correct };
}

int main() {
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) return -1;
    cudaCheckError(cudaSetDevice(0));

    srand(time(NULL));

    std::vector<int> seq_lengths = { 512, 1024, 2048 };
    int d = 64;
    std::vector<BenchmarkResult> results;

    std::cout << "Starting Flash Attention benchmarks..." << std::endl << std::endl;

    for (int seq_len : seq_lengths) {
        BenchmarkResult res = runBenchmark(seq_len, d);
        results.push_back(res);
    }

    std::cout << "==========================================================================" << std::endl;
    std::cout << "                       FLASH ATTENTION BENCHMARK REPORT                   " << std::endl;
    std::cout << "==========================================================================" << std::endl;
    std::cout << std::left << std::setw(12) << "Seq Len"
        << std::setw(15) << "CPU (ms)"
        << std::setw(22) << "Attention Naive(ms)"
        << std::setw(18) << "Flash Opt(ms)"
        << std::setw(10) << "Valid" << std::endl;
    std::cout << "--------------------------------------------------------------------------" << std::endl;

    std::cout << std::fixed << std::setprecision(4);
    for (const auto& res : results) {
        std::cout << std::left << std::setw(12) << res.size
            << std::setw(15) << res.cpuTime
            << std::setw(22) << res.naiveTime
            << std::setw(18) << res.optTime
            << std::setw(10) << (res.valid ? "PASSED" : "FAILED") << std::endl;
    }
    std::cout << "--------------------------------------------------------------------------" << std::endl;

    std::cout << "SPEEDUP COMPARISON:" << std::endl;
    for (const auto& res : results) {
        if (res.valid) {
            std::cout << "Seq_Len " << res.size << " (d=64):" << std::endl;
            std::cout << "  -> Flash Opt vs Naive: " << (res.naiveTime / res.optTime) << "x faster" << std::endl;
            std::cout << "  -> Flash Opt vs CPU:   " << (res.cpuTime / res.optTime) << "x faster" << std::endl;
        }
    }
    std::cout << "==========================================================================" << std::endl;

    return 0;
}