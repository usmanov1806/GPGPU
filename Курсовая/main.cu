#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <iomanip>

#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

const int D = 64;
const int Bc = 32;
const int Br = 32;

void cpuAttention(const float* Q, const float* K, const float* V, float* O, int seq_len, int d) {
    double scale = 1.0 / std::sqrt(static_cast<double>(d));
    for (int i = 0; i < seq_len; ++i) {
        std::vector<double> scores(seq_len);
        double max_val = -DBL_MAX;

        for (int j = 0; j < seq_len; ++j) {
            double dot = 0.0;
            for (int k = 0; k < d; ++k) {
                dot += static_cast<double>(Q[i * d + k]) * static_cast<double>(K[j * d + k]);
            }
            scores[j] = dot * scale;
            if (scores[j] > max_val) max_val = scores[j];
        }

        double sum_exp = 0.0;
        for (int j = 0; j < seq_len; ++j) {
            scores[j] = std::exp(scores[j] - max_val);
            sum_exp += scores[j];
        }

        for (int j = 0; j < d; ++j) {
            double val = 0.0;
            for (int k = 0; k < seq_len; ++k) {
                val += (scores[k] / sum_exp) * static_cast<double>(V[k * d + j]);
            }
            O[i * d + j] = static_cast<float>(val);
        }
    }
}

__global__ void flashAttention2Kernel(const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int seq_len, int d) {

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    if (bx * Br + tx >= seq_len) return;

    // Выделяем общую shared memory динамически
    extern __shared__ float s_mem[];
    float* s_Q = s_mem;
    float* s_K = s_Q + Br * D;
    float* s_V = s_K + Bc * D;
    // s_S теперь в Shared Memory, размер Br * Bc. Никаких массивов на стеке!
    float* s_S = s_V + Bc * D;

    for (int j = 0; j < d; ++j) s_Q[tx * d + j] = Q[(bx * Br + tx) * d + j];

    float m_i = -1e20f;
    float l_i = 0.0f;
    float o_i[D] = { 0.0f };

    float scale = 1.0f / sqrtf((float)d);

    for (int j = 0; j < seq_len / Bc; ++j) {
        for (int k = 0; k < d; ++k) {
            if (tx < Bc) {
                s_K[tx * d + k] = K[(j * Bc + tx) * d + k];
                s_V[tx * d + k] = V[(j * Bc + tx) * d + k];
            }
        }
        __syncthreads();

        float m_ij = -1e20f;

        // Считаем оценки внимания внутри выделенного Shared-буфера s_S
        for (int r = 0; r < Br; r++) {
            float dot = 0;
            for (int k = 0; k < d; k++) {
                dot += s_Q[tx * d + k] * s_K[r * d + k];
            }
            float val = dot * scale;
            s_S[tx * Bc + r] = val;
            if (val > m_ij) m_ij = val;
        }

        float p_sum = 0;
        for (int r = 0; r < Br; r++) {
            float exp_val = expf(s_S[tx * Bc + r] - m_ij);
            s_S[tx * Bc + r] = exp_val;
            p_sum += exp_val;
        }

        float m_new = fmaxf(m_i, m_ij);
        float alpha = expf(m_i - m_new);
        float beta = expf(m_ij - m_new);

        for (int k = 0; k < d; ++k) {
            float v_accum = 0;
            for (int r = 0; r < Br; r++) {
                v_accum += s_S[tx * Bc + r] * s_V[r * d + k];
            }
            o_i[k] = o_i[k] * alpha + v_accum * beta;
        }

        l_i = l_i * alpha + p_sum * beta;
        m_i = m_new;
        __syncthreads();
    }

    for (int k = 0; k < d; ++k) O[(bx * Br + tx) * d + k] = o_i[k] / l_i;
}

void runBenchmark(int seq_len, float& out_time, float& out_error) {
    srand(42);
    size_t matrix_size_bytes = seq_len * D * sizeof(float);

    std::vector<float> h_Q(seq_len * D);
    std::vector<float> h_K(seq_len * D);
    std::vector<float> h_V(seq_len * D);
    std::vector<float> h_O_cpu(seq_len * D, 0.0f);
    std::vector<float> h_O_gpu(seq_len * D, 0.0f);

    for (int i = 0; i < seq_len * D; ++i) {
        h_Q[i] = (static_cast<float>(rand()) / RAND_MAX) - 0.5f;
        h_K[i] = (static_cast<float>(rand()) / RAND_MAX) - 0.5f;
        h_V[i] = (static_cast<float>(rand()) / RAND_MAX) - 0.5f;
    }

    cpuAttention(h_Q.data(), h_K.data(), h_V.data(), h_O_cpu.data(), seq_len, D);

    float* d_Q, * d_K, * d_V, * d_O;
    cudaCheckError(cudaMalloc(&d_O, matrix_size_bytes));
    cudaCheckError(cudaMalloc(&d_Q, matrix_size_bytes));
    cudaCheckError(cudaMalloc(&d_K, matrix_size_bytes));
    cudaCheckError(cudaMalloc(&d_V, matrix_size_bytes));

    cudaCheckError(cudaMemcpy(d_Q, h_Q.data(), matrix_size_bytes, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_K, h_K.data(), matrix_size_bytes, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_V, h_V.data(), matrix_size_bytes, cudaMemcpyHostToDevice));

    dim3 gridDim(seq_len / Br);
    dim3 blockDim(Br);

    // Выделяем память с учетом нового буфера s_S в shared memory
    size_t shared_mem_size = (Br * D + Bc * D + Bc * D + Br * Bc) * sizeof(float);

    cudaEvent_t start, stop;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));

    cudaCheckError(cudaEventRecord(start));

    flashAttention2Kernel << <gridDim, blockDim, shared_mem_size >> > (d_Q, d_K, d_V, d_O, seq_len, D);
    cudaCheckError(cudaPeekAtLastError());

    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));

    cudaCheckError(cudaEventElapsedTime(&out_time, start, stop));
    cudaCheckError(cudaMemcpy(h_O_gpu.data(), d_O, matrix_size_bytes, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < seq_len * D; ++i) {
        double diff = std::abs(static_cast<double>(h_O_cpu[i]) - static_cast<double>(h_O_gpu[i]));
        if (diff > max_err) max_err = diff;
    }
    out_error = static_cast<float>(max_err);

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}

int main() {
    int sizes[] = { 512, 1024, 2048 };

    std::cout << "====================================================" << std::endl;
    std::cout << "        FLASH ATTENTION 2.0 GPU BENCHMARK           " << std::endl;
    std::cout << "====================================================" << std::endl;
    std::cout << " SeqLen |   D  |  GPU Execution Time  |  Max Error  " << std::endl;
    std::cout << "----------------------------------------------------" << std::endl;

    for (int i = 0; i < 3; ++i) {
        float time = 0.0f;
        float error = 0.0f;

        runBenchmark(sizes[i], time, error);

        std::cout << " " << std::setw(6) << sizes[i] << " | "
            << std::setw(4) << D << " | "
            << std::setw(17) << std::fixed << std::setprecision(4) << time << " ms | "
            << std::setw(11) << std::scientific << std::setprecision(4) << error
            << std::endl;
    }

    std::cout << "====================================================" << std::endl;
    return 0;
}