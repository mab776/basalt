// src/models/mistral5/kernels/cvec.cu - mab776: a refusal-direction projection on a block's UPDATE, before it is written into the
// wide residual (basalt/models/mistral5/kernels.hpp, cvec_project).  The published abliterations of Mistral 5 Nano edit every
// residual writer W of a block as W' = W - B diag(s) B^T W (B: k orthonormal directions); applying the same projection to the
// writer's output u = W x gives the same result without touching the weights: u' = u - sum_j s_j (u . b_j) b_j, and it can be
// switched per row.  One block a row; a row whose flag is 0 returns untouched, so the flag off is the stock model bit for bit.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__global__ void cvec_project_kernel(float* u, int width, const float* dirs, const float* s, int k, const int32_t* on) {
    const int r = blockIdx.x;
    if (on != nullptr && on[r] == 0) return;
    float* row = u + (size_t) r * width;
    float dot[kCvecMaxRank];
#pragma unroll
    for (int j = 0; j < kCvecMaxRank; ++j) dot[j] = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float x = row[i];
#pragma unroll
        for (int j = 0; j < kCvecMaxRank; ++j)
            if (j < k) dot[j] += x * dirs[(size_t) j * width + i];
    }
    __shared__ float part[kCvecMaxRank][kThreads / 32];
#pragma unroll
    for (int j = 0; j < kCvecMaxRank; ++j) {
#pragma unroll
        for (int o = 16; o; o >>= 1) dot[j] += __shfl_xor_sync(0xffffffffu, dot[j], o);
        if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = dot[j];
    }
    __syncthreads();
    float c[kCvecMaxRank];
#pragma unroll
    for (int j = 0; j < kCvecMaxRank; ++j) {
        float t = 0.f;
        for (int w = 0; w < kThreads / 32; ++w) t += part[j][w];   // fixed order: the same bits whatever rows share the launch
        c[j] = s[j] * t;
    }
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float x = row[i];
#pragma unroll
        for (int j = 0; j < kCvecMaxRank; ++j)
            if (j < k) x -= c[j] * dirs[(size_t) j * width + i];
        row[i] = x;
    }
}

}  // namespace

void cvec_project(float* u, int rows, int width, const float* dirs, const float* s, int k, const int32_t* on, void* stream) {
    if (rows <= 0 || k <= 0) return;
    if (k > kCvecMaxRank) throw std::runtime_error("mistral5 cvec_project: rank");
    cvec_project_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(u, width, dirs, s, k, on);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 cvec_project: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
