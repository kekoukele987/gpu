#include <cstdio>

// 核函数：在 GPU 上运行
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
    // 注意：nvcc 按 C++ 规则编译，float** 不能隐式转 void**，需加 (void**) 转换
    cudaMalloc((void**)&d_a, bytes);
    cudaMalloc((void**)&d_b, bytes);
    cudaMalloc((void**)&d_c, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // 启动 Kernel：每个块 256 线程
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    vectorAdd<<<gridSize, blockSize>>>(d_a, d_b, d_c, n);

    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    printf("c[0] = %f\n", h_c[0]);

    // 验证所有元素是否都等于 3.0（1.0 + 2.0）
    bool ok = true;
    for (int i = 0; i < n; i++) {
        if (h_c[i] != 3.0f) {
            ok = false;
            printf("Mismatch at %d: %f\n", i, h_c[i]);
            break;
        }
    }
    printf("verify: %s\n", ok ? "PASS" : "FAIL");

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    return 0;
}
