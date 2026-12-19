#pragma once
// ============================================================================
// cuda_stub.h —— 在 CPU 上模拟 CUDA 编程模型（纯教学用）
//
// 目的：在没有 NVIDIA GPU 的机器上，用普通 C++ 编译器（MSVC / clang / gcc）
//       编译并运行 CUDA 风格的代码，帮助理解：
//         * grid / block / thread 三级线程组织
//         * blockIdx / threadIdx / blockDim / gridDim 内置变量
//         * cudaMalloc / cudaMemcpy / cudaFree 内存管理 API
//         * kernel 启动语义（每个线程独立执行一次 kernel 函数）
//
// 局限：这是“模拟”，不是真实 GPU。没有真实显存、没有 warp/SM 调度、
//       没有 __shared__ 共享内存、__syncthreads() 为简化空操作。
//       它适合学习编程模型和调试逻辑，性能与语义不等价于真实 CUDA。
// ============================================================================

#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// 1) CUDA 关键字（CPU 模拟下全部展开为空）
// ---------------------------------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__

// __syncthreads()：真实 CUDA 中同步一个 block 内的所有线程；
// 本模拟采用“每线程独立运行”的简化模型，因此这里为空操作。
#define __syncthreads()

// ---------------------------------------------------------------------------
// 2) dim3 与内置线程索引变量
// ---------------------------------------------------------------------------
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
        : x(x_), y(y_), z(z_) {}
};

// 每个“线程”的上下文，由 kernel 启动器在调用 kernel 前设置。
struct CudaThreadCtx {
    dim3 blockIdx;
    dim3 threadIdx;
    dim3 blockDim;
    dim3 gridDim;
};

// thread_local：每个执行线程都拥有自己独立的一份上下文。
inline thread_local CudaThreadCtx __cuda_tctx;

// 暴露成 CUDA 的内置变量名 blockIdx / threadIdx / blockDim / gridDim。
// 注意必须是 thread_local 引用：这样每个线程的引用绑定到自己线程的上下文，
// kernel 里写 blockIdx.x 时读到的才是“当前线程”自己的索引。
inline thread_local dim3& blockIdx  = __cuda_tctx.blockIdx;
inline thread_local dim3& threadIdx = __cuda_tctx.threadIdx;
inline thread_local dim3& blockDim  = __cuda_tctx.blockDim;
inline thread_local dim3& gridDim   = __cuda_tctx.gridDim;

// ---------------------------------------------------------------------------
// 3) 内存管理 API
// ---------------------------------------------------------------------------
typedef int cudaError_t;
enum { cudaSuccess = 0 };

enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 0,
    cudaMemcpyDeviceToHost = 1,
    cudaMemcpyDeviceToDevice = 2,
};

// 模板版：接受任意指针的指针（如 float**）。
// 真实 CUDA 的 cudaMalloc 签名是 (void**, size_t)，教程里常写 cudaMalloc((void**)&d_a, n)
// 显式转换；这里模板版更宽松，让 cudaMalloc(&d_a, bytes) 无需转换即可编译，便于学习。
template <typename T>
cudaError_t cudaMalloc(T** devPtr, size_t size) {
    *devPtr = static_cast<T*>(std::malloc(size));
    return (*devPtr != nullptr) ? cudaSuccess : 1;
}

inline cudaError_t cudaFree(void* devPtr) {
    std::free(devPtr);
    return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind /*kind*/) {
    std::memcpy(dst, src, count);
    return cudaSuccess;
}

// ---------------------------------------------------------------------------
// 4) kernel 启动器
//
// 真实 CUDA 写法：  vectorAdd<<<gridSize, blockSize>>>(d_a, d_b, d_c, n);
// 本模拟等价写法：  cudaLaunch(vectorAdd, gridSize, blockSize, d_a, d_b, d_c, n);
//
// 语义：总共启动 gridSize * blockSize 个“线程”，每个线程拿到自己的
//       (blockIdx, threadIdx, blockDim, gridDim)，然后独立执行一次 kernel。
// ---------------------------------------------------------------------------
template <typename F, typename... Args>
void cudaLaunch(F kernel, int gridSize, int blockSize, Args... args) {
    const int totalThreads = gridSize * blockSize;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(totalThreads));

    for (int t = 0; t < totalThreads; ++t) {
        const int block  = t / blockSize;
        const int thread = t % blockSize;

        pool.emplace_back([kernel, gridSize, blockSize, block, thread, &args...]() {
            __cuda_tctx.blockIdx  = dim3(block);
            __cuda_tctx.threadIdx = dim3(thread);
            __cuda_tctx.blockDim  = dim3(blockSize);
            __cuda_tctx.gridDim   = dim3(gridSize);
            kernel(args...);
        });
    }

    for (auto& th : pool) th.join();
}
