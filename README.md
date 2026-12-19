# GPU / CUDA 学习项目

本项目用于学习 CUDA 编程模型，核心示例是**向量加法** `c[i] = a[i] + b[i]`（`a[i]=1.0`，`b[i]=2.0`，共 1024 个元素）。

## 文件说明

| 文件 | 说明 |
|------|------|
| `1.cpp` | 原始 CUDA 代码（向量加法） |
| `cuda_stub.h` | 在 CPU 上模拟 CUDA 的头文件（无需 NVIDIA GPU） |
| `1_sim.cpp` | 基于 `1.cpp` 的 CPU 模拟版（可用 MSVC 编译运行） |
| `vector_add.cu` | 修正后的 CUDA 源码（可在真实 GPU 上用 nvcc 编译） |
| `cuda_vector_add.ipynb` | Google Colab Notebook（在免费 NVIDIA GPU 上运行） |

## 运行方式

### 方式一：本地 CPU 模拟（无需 GPU）

使用 Visual Studio 的 MSVC 编译器：

```powershell
cmd /c ""C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" && cd /d d:\code\gpu && cl /nologo /EHsc /std:c++17 /utf-8 /O2 1_sim.cpp /Fe:1_sim.exe"
.\1_sim.exe
```

预期输出：

```
c[0] = 3.000000
verify: PASS
```

### 方式二：Google Colab 真实 GPU

1. 打开 <https://colab.research.google.com>
2. 上传 `cuda_vector_add.ipynb`
3. 菜单 **Runtime → Change runtime type → 选择 T4 GPU**
4. 依次运行所有单元格

## 学习要点

- CUDA 三级线程组织：grid → block → thread
- 全局索引计算：`i = blockIdx.x * blockDim.x + threadIdx.x`
- Host/Device 内存模型：`cudaMalloc` / `cudaMemcpy` / `cudaFree`
- 内核启动语法：`kernel<<<grid, block>>>(...)`
