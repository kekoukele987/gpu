// ============================================================================
// 1_sim.cpp —— 1.cpp 的 CPU 模拟版
// 用 cuda_stub.h 模拟 CUDA 编程模型，从而在没有 NVIDIA GPU 的机器上编译运行。
//
// 与原 1.cpp 唯一的差别：
//   * 增加 #include "cuda_stub.h"
//   * 把 vectorAdd<<<gridSize, blockSize>>>(...)
//     改成 cudaLaunch(vectorAdd, gridSize, blockSize, ...)
//     （<<<>>> 是 NVCC 专有语法，标准 C++ 无法解析，必须换成函数调用）
// 其余代码与原 1.cpp 完全一致。
// ============================================================================

#include <cstdio>
#include "cuda_stub.h"

// 核函数：在 GPU 上运行（模拟中为每个线程在 CPU 上独立执行一次）
__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
    // 计算当前线程全局索引
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int n = 1024;
    size_t bytes = n * sizeof(float);

    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);

    for (int i = 0; i < n; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // 启动 Kernel：每个块 256 线程
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    // 原 CUDA 写法：vectorAdd<<<gridSize, blockSize>>>(d_a, d_b, d_c, n);
    cudaLaunch(vectorAdd, gridSize, blockSize, d_a, d_b, d_c, n);

    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    printf("c[0] = %f\n", h_c[0]);

    // 额外验证：检查所有元素是否都等于 3.0（1.0 + 2.0）
    bool ok = true;
    for (int i = 0; i < n; i++) {
        if (h_c[i] != 3.0f) {
            ok = false;
            printf("Mismatch at %d: %f\n", i, h_c[i]);
            break;
        }
    }
    printf("verify: %s (n=%d, grid=%d, block=%d, total_threads=%d)\n",
           ok ? "PASS" : "FAIL", n, gridSize, blockSize, gridSize * blockSize);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    return 0;
}
